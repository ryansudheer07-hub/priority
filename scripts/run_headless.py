"""Run the simulation without a server and print response-time statistics.

Example (24 simulated hours, the default):

    python scripts/run_headless.py --strategy smart --policy priority_ageing --seed 42

Uses the cached Kengeri map (data/cache/graph.graphml). Every incident,
dispatch, arrival, completion and unit state is written to the database in
DATABASE_URL as one sim_run (run ``python -m db.migrate`` and
``python -m db.seed`` first). With ``--no-db`` nothing is stored.

The same seed and settings always print exactly the same numbers, with or
without the database, so two strategies or policies can be compared fairly on
identical incidents.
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

from core.manager import DispatchManager  # noqa: E402 - imports must follow the sys.path line
from core.scheduling import (  # noqa: E402
    FCFSPolicy,
    PriorityAgeingPolicy,
    PriorityPolicy,
    SchedulingPolicy,
)
from core.strategies import DispatchStrategy, NaiveStrategy, SmartStrategy, TimedRoute  # noqa: E402
from core.vehicles import Vehicle  # noqa: E402
from db.repository import Repository, RunRecorder, RunStore  # noqa: E402
from sim.engine import ResponseStats, SimulationEngine, response_stats  # noqa: E402
from sim.fleet import build_fleet, fleet_from_records, place_stations  # noqa: E402
from sim.generator import IncidentGenerator  # noqa: E402
from sim.road_graph import RoadGraph  # noqa: E402
from sim.routing import astar  # noqa: E402
from sim.traffic import SECONDS_PER_HOUR, TrafficModel, traffic_rng  # noqa: E402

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
    run_id: int | None = None  # the sim_run row, when the run was stored


def run_simulation(
    graph: RoadGraph,
    seed: int,
    strategy: str,
    policy: str,
    sim_hours: float,
    tick_s: float = DEFAULT_TICK_S,
    ageing_rate: float = DEFAULT_AGEING_RATE,
    repository: Repository | None = None,
) -> RunSummary:
    """Simulate ``sim_hours`` hours from midnight and return the statistics.

    With a ``repository`` the run is stored: the units come from the database
    (so their ids match the stored rows) and every event is written as it happens.
    """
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

    run_id: int | None = None
    if repository is None:
        units, station_nodes = build_fleet(place_stations(graph))
        manager = DispatchManager(chosen_policy, chosen_strategy, router, traffic)
        generator = IncidentGenerator(graph, seed)
    else:
        units, station_nodes = _stored_fleet(repository)
        run_id = repository.create_run(seed, strategy.upper(), policy.upper(), sim_hours)
        for unit in units:  # every run starts with all units idle at their stations
            repository.set_unit_status(unit.unit_id, unit.status, unit.current_node)
        manager = DispatchManager(
            chosen_policy, chosen_strategy, router, traffic, store=RunStore(repository, run_id)
        )
        generator = IncidentGenerator(graph, seed, next_id=repository.next_incident_id)
    for unit in units:
        manager.add_unit(unit)
    engine = SimulationEngine(
        graph,
        manager,
        traffic,
        generator,
        router,
        station_nodes,
        recorder=None if repository is None else RunRecorder(repository),
    )

    for _ in range(round(sim_hours * SECONDS_PER_HOUR / tick_s)):
        engine.tick(tick_s)
    if repository is not None and run_id is not None:
        repository.finish_run(run_id)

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
        run_id=run_id,
    )


def _stored_fleet(repository: Repository) -> tuple[list[Vehicle], dict[int, int]]:
    """Return the stored units, idle at their stations, and each station's junction."""
    station_nodes = {station.id: station.node_id for station in repository.list_stations()}
    records = [(u.id, u.unit_type, u.station_id) for u in repository.list_units()]
    if not records:
        raise ValueError("the database has no units: run python -m db.seed first")
    return fleet_from_records(records, station_nodes), station_nodes


def open_repository() -> Repository:
    """Connect to DATABASE_URL (environment or .env); exit with a hint if it is not set."""
    from db.session import DatabaseSettings, make_engine, make_session_factory

    secret = DatabaseSettings().database_url
    if secret is None:
        raise SystemExit("DATABASE_URL is not set (see .env.example), or use --no-db")
    return Repository(make_session_factory(make_engine(secret.get_secret_value())))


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
    if summary.run_id is None:
        lines.append("  not stored (--no-db)")
    else:
        lines.append(f"  stored as run {summary.run_id} in the database")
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
    parser.add_argument("--no-db", action="store_true", help="do not store the run in the database")
    args = parser.parse_args(argv)

    from sim.loader import load_road_graph  # imported here: it pulls in osmnx

    repository = None if args.no_db else open_repository()
    summary = run_simulation(
        load_road_graph(),
        args.seed,
        args.strategy,
        args.policy,
        args.sim_hours,
        repository=repository,
    )
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
