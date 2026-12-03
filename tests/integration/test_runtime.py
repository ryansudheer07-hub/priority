"""Tests for server/runtime.py: one live run, its clock thread and its database rows."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from core.exceptions import IncidentNotFoundError
from core.incident import IncidentStatus, IncidentType
from core.vehicles import VehicleStatus
from db.repository import Repository
from db.seed import seed_database
from server.config import Settings
from server.runtime import RoadNotFoundError, SimulationRuntime, SimulationStateError
from server.ws import LiveBroadcaster
from sim.road_graph import RoadGraph
from tests.fixtures.graphs import random_city

pytestmark = pytest.mark.postgres

ADMIN_PASSWORD = "Kengeri-Dispatch-2026!"  # pragma: allowlist secret (test only)
JWT_SECRET = "j" * 48  # pragma: allowlist secret (test only)
WAIT_S = 10.0


def wait_for(condition: Callable[[], bool], timeout_s: float = WAIT_S) -> bool:
    """Poll ``condition`` until it is true or the time is up."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def make_settings(database_url: str, **changes: Any) -> Settings:
    values: dict[str, Any] = {
        "database_url": database_url,
        "jwt_secret": JWT_SECRET,
        "real_tick_s": 0.002,  # fast: about 500 ticks of 15 s per real second
        "sim_hours": 24.0,
    }
    values.update(changes)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]  # pydantic-settings init kwarg


@pytest.fixture
def graph() -> RoadGraph:
    return random_city().to_road_graph()


@pytest.fixture
def make_runtime(
    repo: Repository, graph: RoadGraph, database_url: str
) -> Iterator[Callable[..., SimulationRuntime]]:
    seed_database(repo, graph, ADMIN_PASSWORD)
    made: list[SimulationRuntime] = []

    def make(**changes: Any) -> SimulationRuntime:
        runtime = SimulationRuntime(
            graph, repo, make_settings(database_url, **changes), LiveBroadcaster()
        )
        made.append(runtime)
        return runtime

    yield make
    for runtime in made:
        runtime.shutdown()


# ------------------------------------------------------------ life cycle


def test_new_runtime_is_stopped(make_runtime: Callable[..., SimulationRuntime]) -> None:
    status = make_runtime().status()
    assert (status.state, status.run_id, status.now_s) == ("stopped", None, 0.0)
    assert (status.strategy, status.policy) == ("smart", "priority_ageing")


def test_start_pause_resume_stop(make_runtime: Callable[..., SimulationRuntime]) -> None:
    runtime = make_runtime()
    started = runtime.start()
    assert started.state == "running" and started.run_id is not None
    assert wait_for(lambda: runtime.status().now_s > 0)
    assert runtime.pause().state == "paused"
    frozen = runtime.status().now_s
    time.sleep(0.05)
    assert runtime.status().now_s == frozen
    assert runtime.resume().state == "running"
    assert runtime.stop().state == "stopped"


def test_wrong_order_of_commands_is_refused(make_runtime: Callable[..., SimulationRuntime]) -> None:
    runtime = make_runtime()
    for command in (runtime.pause, runtime.resume, runtime.stop):
        with pytest.raises(SimulationStateError):
            command()
    runtime.start()
    with pytest.raises(SimulationStateError, match="already"):
        runtime.start()
    with pytest.raises(SimulationStateError):
        runtime.resume()


def test_start_after_stop_begins_a_new_run(make_runtime: Callable[..., SimulationRuntime]) -> None:
    runtime = make_runtime()
    first = runtime.start().run_id
    runtime.stop()
    second = runtime.start().run_id
    assert first is not None and second is not None and second > first


def test_run_finishes_by_itself_after_its_hours(
    make_runtime: Callable[..., SimulationRuntime],
) -> None:
    runtime = make_runtime(sim_hours=0.05)  # 180 simulated seconds = 12 ticks
    runtime.start()
    assert wait_for(lambda: runtime.status().state == "finished")
    stopped_at = runtime.status().now_s
    assert 180.0 <= stopped_at < 180.0 + 15.0 * 3  # the clock was paused promptly
    runtime.stop()
    runtime.start()  # a finished run can be followed by a new one
    assert runtime.status().state == "running"


def test_server_refuses_to_start_without_units(
    graph: RoadGraph, repo: Repository, database_url: str
) -> None:
    runtime = SimulationRuntime(graph, repo, make_settings(database_url), LiveBroadcaster())
    with pytest.raises(SimulationStateError, match="db.seed"):
        runtime.start()


def test_failing_tick_marks_the_run_failed_and_health_degraded(
    make_runtime: Callable[..., SimulationRuntime], monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = make_runtime()
    runtime.start()
    run = runtime._run
    assert run is not None

    def broken(dt_s: float) -> None:
        raise RuntimeError("engine bug")

    monkeypatch.setattr(run.engine, "tick", broken)
    assert wait_for(lambda: runtime.health() == "degraded")
    assert runtime.status().state == "failed"


# ------------------------------------------------------------ incidents and dispatch


def test_reported_incident_is_stored_and_dispatched(
    make_runtime: Callable[..., SimulationRuntime], repo: Repository
) -> None:
    runtime = make_runtime()
    with pytest.raises(SimulationStateError):
        runtime.report(IncidentType.FIRE, 4, 12.905, 77.49)
    runtime.start()
    incident = runtime.report(IncidentType.FIRE, 4, 12.905, 77.49)
    assert (incident.lat, incident.lon) == (12.905, 77.49)

    def dispatched() -> bool:
        return any(
            row.id == incident.id and row.status is IncidentStatus.DISPATCHED
            for row in repo.open_incidents(200, 0)
        )

    assert wait_for(dispatched)


def test_manual_dispatch_while_paused(
    make_runtime: Callable[..., SimulationRuntime], repo: Repository
) -> None:
    runtime = make_runtime()
    runtime.start()
    runtime.pause()
    incident = runtime.report(IncidentType.CRIME, 2, 12.91, 77.49)
    record = runtime.dispatch(incident.id)
    assert record.incident_id == incident.id
    busy = [u for u in repo.list_units() if u.id == record.unit_id]
    assert busy[0].status is VehicleStatus.EN_ROUTE  # written by the trigger
    with pytest.raises(IncidentNotFoundError):
        runtime.dispatch(incident.id)  # no longer waiting


def test_units_come_from_the_database_when_nothing_runs(
    make_runtime: Callable[..., SimulationRuntime],
) -> None:
    runtime = make_runtime()
    units = runtime.units()
    assert len(units) == 12
    assert all(u.status is VehicleStatus.IDLE for u in units)
    runtime.start()
    assert len(runtime.units()) == 12


def test_kpis_follow_the_run(make_runtime: Callable[..., SimulationRuntime]) -> None:
    runtime = make_runtime()
    empty = runtime.kpis()
    assert (empty.run_id, empty.reported, empty.response.count) == (None, 0, 0)
    runtime.start()
    assert wait_for(lambda: runtime.kpis().arrived > 0, timeout_s=30.0)
    kpis = runtime.kpis()
    assert kpis.units_busy + kpis.units_idle == 12
    assert kpis.response.mean is not None and kpis.response.mean > 0


# ------------------------------------------------------------ rules and roads


def test_strategy_and_policy_change_now_and_for_later_runs(
    make_runtime: Callable[..., SimulationRuntime],
) -> None:
    runtime = make_runtime()
    assert runtime.set_strategy("naive").strategy == "naive"
    runtime.start()
    runtime.pause()
    runtime.report(IncidentType.MEDICAL, 3, 12.91, 77.49)
    status = runtime.set_policy("fcfs")
    assert status.policy == "fcfs"
    run = runtime._run
    assert run is not None and run.manager.queue_length() == 1  # moved to the new queue


def test_roads_can_be_closed_reopened_and_jammed(
    make_runtime: Callable[..., SimulationRuntime], graph: RoadGraph
) -> None:
    runtime = make_runtime()
    u, v, key = graph.edge_ids()[0]
    runtime.close_road(u, v, key)
    assert all(edge.v != v or edge.key != key for edge in graph.neighbours(u))
    runtime.reopen_road(u, v, key)
    assert any(edge.v == v and edge.key == key for edge in graph.neighbours(u))
    with pytest.raises(SimulationStateError):
        runtime.jam_road(u, v, key, 3.0, 600.0)
    runtime.start()
    runtime.jam_road(u, v, key, 3.0, 600.0)
    for command in (runtime.close_road, runtime.reopen_road):
        with pytest.raises(RoadNotFoundError):
            command(999_999, 1, 0)
