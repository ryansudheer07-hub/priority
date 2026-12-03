"""Run the simulation without a server and print response-time statistics.

Example (24 simulated hours, the default):

    python scripts/run_headless.py --strategy smart --policy priority_ageing --seed 42

Uses the cached Kengeri map (data/cache/graph.graphml). No database is used.
The same seed and settings always print exactly the same numbers, so two
strategies or policies can be compared fairly on identical incidents.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Let "python scripts/run_headless.py" find the project packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402 - must come after the sys.path line above

from core.manager import DispatchManager  # noqa: E402
from core.scheduling import (  # noqa: E402
    FCFSPolicy,
    PriorityAgeingPolicy,
    PriorityPolicy,
    SchedulingPolicy,
)
from core.strategies import DispatchStrategy, NaiveStrategy, SmartStrategy, TimedRoute  # noqa: E402
from sim.engine import ResponseStats, SimulationEngine, response_stats  # noqa: E402
from sim.fleet import build_fleet, place_stations  # noqa: E402
from sim.generator import IncidentGenerator  # noqa: E402
from sim.road_graph import RoadGraph  # noqa: E402
from sim.routing import astar  # noqa: E402
from sim.traffic import SECONDS_PER_HOUR, TrafficModel  # noqa: E402

STRATEGIES = ("naive", "smart")
POLICIES = ("fcfs", "priority", "priority_ageing")
DEFAULT_TICK_S = 5.0
# Ageing: a waiting incident gains one severity point per 10 minutes.
DEFAULT_AGEING_RATE = 1.0 / 600.0


@dataclass(frozen=True)
class RunSummary:
    """Result of one headless run."""

    seed: int
    strategy: str
    policy: str
    sim_hours: float
    reported: int
    dispatched: int
    still_waiting: int
    reroutes: int
    response_times: tuple[float, ...]
    stats: ResponseStats


def traffic_rng(seed: int) -> np.random.Generator:
    """Return the random stream for traffic jams.

    IncidentGenerator uses children 0 and 1 of the seed; traffic takes child
    2, so jams never copy the incident arrivals.
    """
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))


def run_simulation(
    graph: RoadGraph,
    seed: int,
    strategy: str,
    policy: str,
    sim_hours: float,
    tick_s: float = DEFAULT_TICK_S,
    ageing_rate: float = DEFAULT_AGEING_RATE,
) -> RunSummary:
    """Simulate ``sim_hours`` hours from midnight and return the statistics."""
    if not (math.isfinite(sim_hours) and sim_hours > 0):
        raise ValueError("sim_hours must be a positive number")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")

    traffic = TrafficModel(graph, traffic_rng(seed))

    def router(src: int, dst: int, current_traffic: Any) -> TimedRoute:
        return astar(graph, src, dst, current_traffic)

    chosen_strategy: DispatchStrategy = (
        SmartStrategy() if strategy == "smart" else NaiveStrategy(graph.position)
    )
    chosen_policy: SchedulingPolicy
    if policy == "fcfs":
        chosen_policy = FCFSPolicy()
    elif policy == "priority":
        chosen_policy = PriorityPolicy()
    else:
        chosen_policy = PriorityAgeingPolicy(lambda: traffic.now_s, ageing_rate)

    manager = DispatchManager(chosen_policy, chosen_strategy, router, traffic)
    units, station_nodes = build_fleet(place_stations(graph))
    for unit in units:
        manager.add_unit(unit)
    engine = SimulationEngine(
        graph, manager, traffic, IncidentGenerator(graph, seed), router, station_nodes
    )

    for _ in range(round(sim_hours * SECONDS_PER_HOUR / tick_s)):
        engine.tick(tick_s)

    snapshot = engine.snapshot()
    times = tuple(engine.response_times())
    return RunSummary(
        seed=seed,
        strategy=strategy,
        policy=policy,
        sim_hours=sim_hours,
        reported=snapshot.reported,
        dispatched=snapshot.dispatched,
        still_waiting=snapshot.queue_length,
        reroutes=snapshot.reroutes,
        response_times=times,
        stats=response_stats(times),
    )


def format_summary(summary: RunSummary) -> str:
    """Return the run statistics as readable text."""
    lines = [
        f"Headless run: seed {summary.seed}, strategy {summary.strategy}, "
        f"policy {summary.policy}, {summary.sim_hours:g} simulated hours",
        f"  incidents reported {summary.reported}, dispatched {summary.dispatched}, "
        f"still waiting {summary.still_waiting}, re-routes {summary.reroutes}",
    ]
    stats = summary.stats
    if stats.mean is None or stats.median is None or stats.p90 is None:
        lines.append("  no incident was reached yet")
    else:
        lines.append(
            f"  response time over {stats.count} arrivals: mean {stats.mean:.1f} s, "
            f"median {stats.median:.1f} s, p90 {stats.p90:.1f} s"
        )
    return "\n".join(lines)


def _positive_hours(text: str) -> float:
    """Argparse type: a positive number of hours."""
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be a positive number of hours")
    return value


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run, and print the statistics."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strategy", choices=STRATEGIES, default="smart")
    parser.add_argument("--policy", choices=POLICIES, default="priority_ageing")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sim-hours", type=_positive_hours, default=24.0)
    args = parser.parse_args(argv)

    from sim.loader import load_road_graph  # imported here: it pulls in osmnx

    summary = run_simulation(
        load_road_graph(), args.seed, args.strategy, args.policy, args.sim_hours
    )
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
