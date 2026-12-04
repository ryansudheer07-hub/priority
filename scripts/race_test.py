"""Race-condition demo: many dispatchers at once, with the locks on and off.

Examples (run from the project folder)::

    python scripts/race_test.py                  # both modes, 60 threads, 3 units
    python scripts/race_test.py --mode locked --repeat 20

Every thread acts like one dispatcher's request: it reports an incident and
immediately tries to dispatch it. All threads are released together by a
barrier, so they collide. A short pause (``--delay-ms``) is put between
"choose an idle unit" and "mark it assigned", the window where the race lives.

* Locks ON (how the server always runs): each unit gets exactly one incident
  and every other incident waits safely in the queue.
* Locks OFF (demo only; the server refuses to run this way): several threads
  pick the same idle unit. The vehicle's own check refuses all but the first,
  and those incidents are lost: no unit has them and they are not queued.

Exit code 0 if the locked runs were always safe, 1 if not.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Let "python scripts/race_test.py" find the project packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.exceptions import NoUnitAvailableError, UnitAlreadyAssignedError  # noqa: E402
from core.incident import Incident, IncidentType  # noqa: E402
from core.manager import DispatchManager  # noqa: E402
from core.scheduling import PriorityPolicy  # noqa: E402
from core.strategies import SmartStrategy, TimedRoute  # noqa: E402
from core.vehicles import Ambulance  # noqa: E402

MIN_THREADS, MAX_THREADS = 2, 500
MAX_DELAY_MS = 100.0
MAX_REPEAT = 50
JOIN_TIMEOUT_S = 30.0
INCIDENT_NODE = 5
STATION_NODE = 1


@dataclass(frozen=True)
class _FixedRoute:
    """Every route takes one minute: the demo is about locking, not roads."""

    total_time_s: float = 60.0
    edges: tuple[Any, ...] = ()


def _router(src: int, dst: int, traffic: Any) -> TimedRoute:
    return _FixedRoute()


@dataclass(frozen=True)
class RaceResult:
    """What happened in one burst of threads."""

    use_locks: bool
    threads: int
    units: int
    assigned: int  # incidents a unit really took
    waiting: int  # incidents still safely queued
    double_booked: int  # threads that tried to take a unit someone else had just taken
    lost: int  # incidents neither assigned nor queued
    errors: int  # anything unexpected (should stay 0)
    elapsed_s: float

    @property
    def safe(self) -> bool:
        """True when nothing was double-booked, lost or broken."""
        return self.double_booked == 0 and self.lost == 0 and self.errors == 0


def run_race(use_locks: bool, threads: int, units: int, delay_s: float) -> RaceResult:
    """Release ``threads`` dispatchers at once against ``units`` idle ambulances."""
    manager = DispatchManager(PriorityPolicy(), SmartStrategy(), _router, use_locks=use_locks)
    for unit_id in range(1, units + 1):
        manager.add_unit(Ambulance(unit_id=unit_id, current_node=STATION_NODE, home_station_id=1))
    if delay_s > 0:
        manager.critical_section_hook = lambda: time.sleep(delay_s)

    barrier = threading.Barrier(threads)
    counts_lock = threading.Lock()  # every worker updates the counters below
    counts = {"assigned": 0, "double_booked": 0, "errors": 0}

    def count(key: str) -> None:
        with counts_lock:
            counts[key] += 1

    def worker(number: int) -> None:
        incident = Incident(
            id=number,
            type=IncidentType.MEDICAL,
            severity=3,
            node_id=INCIDENT_NODE,
            lat=12.9,
            lon=77.48,
            reported_at=0.0,
        )
        barrier.wait()
        try:
            manager.report(incident)
            if manager.dispatch_next() is not None:
                count("assigned")
        except NoUnitAvailableError:
            pass  # expected: the incident went back to the queue
        except UnitAlreadyAssignedError:
            count("double_booked")
        except Exception:  # noqa: BLE001 - counted and reported; the demo must finish
            count("errors")

    started = time.perf_counter()
    workers = [threading.Thread(target=worker, args=(n,)) for n in range(1, threads + 1)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join(timeout=JOIN_TIMEOUT_S)
        if thread.is_alive():
            raise RuntimeError("a worker thread hung (possible deadlock)")
    elapsed = time.perf_counter() - started

    waiting = manager.queue_length()
    lost = threads - counts["assigned"] - waiting - counts["errors"]
    return RaceResult(
        use_locks=use_locks,
        threads=threads,
        units=units,
        assigned=counts["assigned"],
        waiting=waiting,
        double_booked=counts["double_booked"],
        lost=lost,
        errors=counts["errors"],
        elapsed_s=elapsed,
    )


def format_report(results: list[RaceResult]) -> str:
    """Return one line per run plus a verdict per mode."""
    header = (
        f"{'mode':<10} {'threads':>7} {'units':>5} {'assigned':>8} {'waiting':>7} "
        f"{'double-booked':>13} {'lost':>5} {'errors':>6} {'time':>8}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        mode = "locks ON" if r.use_locks else "locks OFF"
        lines.append(
            f"{mode:<10} {r.threads:>7} {r.units:>5} {r.assigned:>8} {r.waiting:>7} "
            f"{r.double_booked:>13} {r.lost:>5} {r.errors:>6} {r.elapsed_s * 1000:>6.0f}ms"
        )
    lines.append("")
    for use_locks, name in ((True, "locks ON"), (False, "locks OFF")):
        runs = [r for r in results if r.use_locks is use_locks]
        if not runs:
            continue
        bad = [r for r in runs if not r.safe]
        if use_locks:
            verdict = (
                "safe in every run" if not bad else f"UNSAFE in {len(bad)} of {len(runs)} runs"
            )
        else:
            verdict = (
                f"race shown in {len(bad)} of {len(runs)} runs "
                f"({sum(r.lost for r in runs)} incidents lost)"
                if bad
                else "race not shown this time; try a larger --delay-ms"
            )
        lines.append(f"{name}: {verdict}")
    return "\n".join(lines)


def _bounded(kind: type[int] | type[float], low: float, high: float) -> Any:
    """Argparse type: a number between ``low`` and ``high``."""

    def parse(text: str) -> int | float:
        value = kind(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be between {low:g} and {high:g}")
        return value

    return parse


def main(argv: list[str] | None = None) -> int:
    """Run the demo and print the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("both", "locked", "unlocked"), default="both")
    parser.add_argument("--threads", type=_bounded(int, MIN_THREADS, MAX_THREADS), default=60)
    parser.add_argument("--units", type=_bounded(int, 1, MAX_THREADS), default=3)
    parser.add_argument(
        "--delay-ms",
        type=_bounded(float, 0.0, MAX_DELAY_MS),
        default=5.0,
        help="pause inside the critical section, to make the race easy to see",
    )
    parser.add_argument("--repeat", type=_bounded(int, 1, MAX_REPEAT), default=3)
    args = parser.parse_args(argv)
    if args.units >= args.threads:
        parser.error("--units must be smaller than --threads, or there is nothing to race for")

    modes = {"both": (True, False), "locked": (True,), "unlocked": (False,)}[args.mode]
    results = [
        run_race(
            use_locks=use_locks,
            threads=args.threads,
            units=args.units,
            delay_s=args.delay_ms / 1000.0,
        )
        for use_locks in modes
        for _ in range(args.repeat)
    ]
    print(format_report(results))
    return 0 if all(r.safe for r in results if r.use_locks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
