"""Tests for sim/engine.py: one tick of the simulation, step by step.

The road network is tiny and every unit drives at normal speed (factor 1.0),
so each arrival time below can be worked out by hand.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from core.incident import Incident, IncidentStatus, IncidentType
from core.manager import DispatchManager
from core.scheduling import FCFSPolicy
from core.strategies import SmartStrategy, TimedRoute
from core.vehicles import Ambulance, FireEngine, Vehicle, VehicleStatus
from sim.clock import SimulationClock
from sim.engine import (
    DispatchRecord,
    EngineConfig,
    SimulationEngine,
    response_stats,
)
from sim.road_graph import RoadGraph
from sim.routing import astar
from sim.traffic import TrafficConfig, TrafficModel
from tests.fixtures.graphs import Network

TICK = 10.0
HOME = 1  # the station junction


def city() -> RoadGraph:
    """1 -> 2 -> 4 takes 60 + 60 s; the detour 2 -> 3 -> 4 takes 30 + 60 s.

    Every road also exists in the other direction, so units can drive home.
    """
    network = Network(
        nodes={
            1: (12.900, 77.480),
            2: (12.901, 77.481),
            3: (12.902, 77.482),
            4: (12.901, 77.483),
            5: (12.899, 77.481),
        }
    )
    for u, v, seconds in [(1, 2, 60.0), (2, 4, 60.0), (2, 3, 30.0), (3, 4, 60.0), (1, 5, 60.0)]:
        network.add_road(u, v, seconds)
        network.add_road(v, u, seconds)
    return network.to_road_graph()


class ScriptedIncidents:
    """Hands out prepared incidents at their report time; fixed time on scene."""

    def __init__(self, incidents: list[Incident], service_s: float = 100.0) -> None:
        self.waiting = sorted(incidents, key=lambda i: i.reported_at)
        self.service_s = service_s

    def generate_until(self, until_s: float) -> list[Incident]:
        due = [i for i in self.waiting if i.reported_at < until_s]
        self.waiting = [i for i in self.waiting if i.reported_at >= until_s]
        return due

    def service_time_s(self, incident: Incident) -> float:
        return self.service_s


def medical(incident_id: int, node: int, at: float = 0.0) -> Incident:
    return Incident(
        id=incident_id,
        type=IncidentType.MEDICAL,
        severity=3,
        node_id=node,
        lat=12.9,
        lon=77.48,
        reported_at=at,
    )


class CountingRouter:
    """A* on the test city, counting the searches."""

    def __init__(self, graph: RoadGraph) -> None:
        self.graph = graph
        self.calls = 0

    def __call__(self, src: int, dst: int, traffic: Any) -> TimedRoute:
        self.calls += 1
        return astar(self.graph, src, dst, traffic)


@dataclass
class FakeRecorder:
    """Remembers every event and whether the units lock was free at the time."""

    manager: DispatchManager | None = None
    events: list[tuple[str, DispatchRecord]] = field(default_factory=list)
    lock_was_free: list[bool] = field(default_factory=list)
    homecomings: list[tuple[int, int]] = field(default_factory=list)

    def _note(self, kind: str, record: DispatchRecord) -> None:
        self.events.append((kind, record))
        if self.manager is not None:
            self.lock_was_free.append(not self.manager._units_lock.locked())

    def dispatched(self, record: DispatchRecord) -> None:
        self._note("dispatched", record)

    def arrived(self, record: DispatchRecord) -> None:
        self._note("arrived", record)

    def completed(self, record: DispatchRecord) -> None:
        self._note("completed", record)

    def returned_home(self, unit_id: int, node_id: int) -> None:
        self.homecomings.append((unit_id, node_id))
        if self.manager is not None:
            self.lock_was_free.append(not self.manager._units_lock.locked())


@dataclass
class World:
    graph: RoadGraph
    traffic: TrafficModel
    manager: DispatchManager
    router: CountingRouter
    engine: SimulationEngine
    units: list[Vehicle]

    def run_until(self, now_s: float) -> None:
        while self.engine.now_s < now_s - 1e-9:
            self.engine.tick(TICK)


def world(
    incidents: list[Incident],
    units: list[Vehicle] | None = None,
    recorder: Any = None,
    service_s: float = 100.0,
    config: EngineConfig | None = None,
) -> World:
    graph = city()
    quiet = TrafficConfig(peak_factor=1.0, jams_per_hour=0.0)  # traffic only when a test adds it
    traffic = TrafficModel(graph, np.random.default_rng(0), quiet)
    router = CountingRouter(graph)
    manager = DispatchManager(FCFSPolicy(), SmartStrategy(), router, traffic)
    fleet = units or [Ambulance(1, HOME, home_station_id=1, emergency_speed_factor=1.0)]
    for unit in fleet:
        manager.add_unit(unit)
    if isinstance(recorder, FakeRecorder):
        recorder.manager = manager
    engine = SimulationEngine(
        graph,
        manager,
        traffic,
        ScriptedIncidents(incidents, service_s),
        router,
        station_nodes={1: HOME},
        config=config,
        recorder=recorder,
    )
    return World(graph, traffic, manager, router, engine, fleet)


# ------------------------------------------------------------ one whole job


def test_one_incident_from_report_to_unit_back_home() -> None:
    w = world([medical(1, node=4)])
    unit = w.units[0]

    w.engine.tick(TICK)  # t=10: reported and dispatched; the unit starts next tick
    assert unit.status is VehicleStatus.EN_ROUTE
    assert unit.current_node == HOME

    w.run_until(120.0)
    assert unit.status is VehicleStatus.EN_ROUTE  # 110 s driven of 120
    w.run_until(130.0)
    assert unit.status is VehicleStatus.ON_SCENE
    assert unit.current_node == 4

    w.run_until(220.0)
    assert unit.status is VehicleStatus.ON_SCENE  # 100 s on scene end at 230
    w.run_until(230.0)
    assert unit.status is VehicleStatus.RETURNING
    assert unit.incident is None

    w.run_until(340.0)
    assert unit.status is VehicleStatus.RETURNING
    w.run_until(350.0)
    assert unit.status is VehicleStatus.IDLE
    assert unit.current_node == HOME

    (record,) = w.engine.records()
    assert record == DispatchRecord(
        incident_id=1,
        incident_type=IncidentType.MEDICAL,
        severity=3,
        unit_id=1,
        incident_node=4,
        reported_at=0.0,
        assigned_at=10.0,
        planned_drive_s=120.0,
        arrived_at=130.0,
        completed_at=230.0,
    )
    assert record.response_time_s == 130.0
    assert w.engine.response_times() == [130.0]


def test_incident_is_resolved_when_the_unit_leaves_the_scene() -> None:
    case = medical(1, node=4)
    w = world([case])
    w.run_until(220.0)
    assert case.status is IncidentStatus.DISPATCHED
    w.run_until(230.0)
    assert case.status is IncidentStatus.RESOLVED


def test_emergency_speed_factor_shortens_the_drive() -> None:
    fast = Ambulance(1, HOME, home_station_id=1, emergency_speed_factor=0.5)
    w = world([medical(1, node=4)], units=[fast])
    w.run_until(70.0)  # 60 s of driving needed at double speed
    assert fast.status is VehicleStatus.ON_SCENE
    assert w.engine.records()[0].planned_drive_s == 60.0


def test_incident_at_the_station_is_reached_on_the_next_tick() -> None:
    w = world([medical(1, node=HOME)])
    w.run_until(20.0)
    assert w.engine.response_times() == [20.0]


# ------------------------------------------------------------ waiting queue


def test_incident_waits_until_a_unit_is_free() -> None:
    w = world([medical(1, node=4), medical(2, node=2, at=5.0)])
    w.engine.tick(TICK)
    assert w.engine.snapshot().queue_length == 1
    w.run_until(340.0)
    assert w.engine.snapshot().queue_length == 1
    w.run_until(350.0)  # unit home and idle at 350; dispatched in the next tick
    w.run_until(360.0)
    assert w.engine.snapshot().queue_length == 0
    second = w.engine.records()[1]
    assert second.assigned_at == 360.0
    w.run_until(420.0)  # 60 s drive in the ticks ending 370 ... 420
    assert w.engine.records()[1].arrived_at == 420.0


def test_incident_no_unit_can_handle_stays_queued() -> None:
    fire = Incident(
        id=1, type=IncidentType.FIRE, severity=5, node_id=4, lat=12.9, lon=77.48, reported_at=0.0
    )
    w = world([fire])
    w.run_until(100.0)
    assert w.engine.snapshot().queue_length == 1
    assert w.engine.records() == []


def test_first_incident_without_a_route_waits_and_is_retried() -> None:
    w = world([medical(1, node=4)])
    w.graph.close_edge(2, 4)
    w.graph.close_edge(3, 4)
    w.run_until(50.0)
    assert w.engine.snapshot().queue_length == 1
    w.graph.reopen_edge(2, 4)
    w.run_until(60.0)
    assert w.engine.snapshot().queue_length == 0


# ------------------------------------------------------------ re-routing


def test_unit_takes_the_detour_when_its_road_jams() -> None:
    w = world([medical(1, node=4)])
    w.run_until(20.0)  # 10 s along 1 -> 2
    w.traffic.add_jam(2, 4, 0, factor=5.0, duration_s=3600.0)  # 2 -> 4 now 300 s
    w.run_until(160.0)  # 60 (1->2) + 30 (2->3) + 60 (3->4) = 150 s after 10
    unit = w.units[0]
    assert unit.status is VehicleStatus.ON_SCENE
    assert w.engine.records()[0].arrived_at == 160.0
    assert w.engine.snapshot().reroutes == 1


def test_unit_goes_around_a_closed_road() -> None:
    w = world([medical(1, node=4)])
    w.run_until(20.0)
    w.graph.close_edge(2, 4)
    w.run_until(160.0)
    assert w.units[0].status is VehicleStatus.ON_SCENE
    assert w.engine.snapshot().reroutes == 1


def test_small_slowdown_does_not_trigger_a_search() -> None:
    w = world([medical(1, node=4)])
    w.run_until(20.0)
    searches = w.router.calls
    w.traffic.add_jam(2, 4, 0, factor=1.15, duration_s=3600.0)  # 15% slower: below 20%
    w.run_until(100.0)
    assert w.router.calls == searches
    assert w.engine.snapshot().reroutes == 0


def test_threshold_comes_from_the_config() -> None:
    w = world([medical(1, node=4)], config=EngineConfig(reroute_slowdown=1.1))
    w.run_until(20.0)
    w.traffic.add_jam(2, 4, 0, factor=1.15, duration_s=3600.0)
    searches = w.router.calls
    w.run_until(30.0)
    assert w.router.calls == searches + 1


def test_slowdown_everywhere_is_checked_once_and_the_route_kept() -> None:
    w = world([medical(1, node=4)])
    w.run_until(20.0)
    searches = w.router.calls
    for u, v, key in w.graph.edge_ids():
        w.traffic.add_jam(u, v, key, factor=2.0, duration_s=3600.0)
    w.run_until(100.0)
    assert w.router.calls == searches + 1  # searched once, then the new times count
    assert w.engine.snapshot().reroutes == 0


def test_unit_waits_at_a_closed_road_with_no_way_around() -> None:
    w = world([medical(1, node=4)])
    w.run_until(20.0)
    w.graph.close_edge(2, 4)
    w.graph.close_edge(3, 4)
    w.run_until(200.0)
    unit = w.units[0]
    assert unit.status is VehicleStatus.EN_ROUTE
    assert unit.current_node == 2
    w.graph.reopen_edge(2, 4)
    w.run_until(250.0)
    assert unit.status is VehicleStatus.EN_ROUTE
    w.run_until(260.0)  # 60 s on 2 -> 4 in the ticks ending 210 ... 260
    assert unit.status is VehicleStatus.ON_SCENE


def test_unit_with_no_road_home_waits_and_tries_again() -> None:
    w = world([medical(1, node=4)])
    w.run_until(220.0)
    w.graph.close_edge(4, 2)
    w.graph.close_edge(4, 3)
    w.run_until(300.0)
    unit = w.units[0]
    assert unit.status is VehicleStatus.RETURNING
    assert unit.route is None
    w.graph.reopen_edge(4, 2)
    w.run_until(420.0)  # route found at 310; 120 s drive in the ticks ending 320 ... 430
    assert unit.status is VehicleStatus.RETURNING
    w.run_until(430.0)
    assert unit.status is VehicleStatus.IDLE


# ------------------------------------------------------------ recorder and snapshot


def test_recorder_hears_each_step_with_the_units_lock_free() -> None:
    recorder = FakeRecorder()
    w = world([medical(1, node=4)], recorder=recorder)
    w.run_until(400.0)
    assert [kind for kind, _ in recorder.events] == ["dispatched", "arrived", "completed"]
    assert recorder.events[1][1].arrived_at == 130.0
    assert recorder.events[2][1].completed_at == 230.0
    assert recorder.homecomings == [(1, HOME)]
    assert all(recorder.lock_was_free)


def test_snapshot_shows_time_counts_and_units() -> None:
    w = world([medical(1, node=4)])
    first = w.engine.snapshot()
    assert (first.tick, first.now_s, first.reported) == (0, 0.0, 0)
    w.run_until(130.0)
    snap = w.engine.snapshot()
    assert (snap.tick, snap.now_s) == (13, 130.0)
    assert (snap.reported, snap.dispatched, snap.arrived, snap.completed) == (1, 1, 1, 0)
    (view,) = snap.units
    assert (view.unit_id, view.status, view.node_id, view.incident_id) == (
        1,
        VehicleStatus.ON_SCENE,
        4,
        1,
    )
    assert (view.lat, view.lon) == w.graph.position(4)
    assert first.tick == 0  # an old snapshot never changes


def test_tick_returns_the_new_snapshot() -> None:
    w = world([])
    assert w.engine.tick(TICK) is w.engine.snapshot()


def test_records_returns_a_copy() -> None:
    w = world([medical(1, node=4)])
    w.run_until(10.0)
    w.engine.records().clear()
    assert len(w.engine.records()) == 1


def test_several_units_move_in_one_tick() -> None:
    units: list[Vehicle] = [
        Ambulance(1, HOME, home_station_id=1, emergency_speed_factor=1.0),
        Ambulance(2, HOME, home_station_id=1, emergency_speed_factor=1.0),
    ]
    w = world([medical(1, node=4), medical(2, node=5)], units=units)
    w.run_until(70.0)
    assert units[1].status is VehicleStatus.ON_SCENE  # node 5 is 60 s away
    w.run_until(130.0)
    assert units[0].status is VehicleStatus.ON_SCENE


# ------------------------------------------------------------ validation


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_bad_tick_length_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="dt_s"):
        world([]).engine.tick(bad)


@pytest.mark.parametrize("bad", [0.9, math.nan, math.inf])
def test_reroute_threshold_must_be_at_least_one(bad: float) -> None:
    with pytest.raises(ValueError, match="reroute_slowdown"):
        EngineConfig(reroute_slowdown=bad)


def test_every_unit_needs_a_known_home_station() -> None:
    stray = FireEngine(9, HOME, home_station_id=7)
    with pytest.raises(ValueError, match="station 7"):
        world([], units=[stray])


def test_failing_route_search_other_than_no_route_is_not_hidden() -> None:
    w = world([medical(1, node=4)])

    def broken(src: int, dst: int, traffic: Any) -> TimedRoute:
        raise RuntimeError("router crashed")

    w.engine._router = broken
    w.manager._router = broken
    with pytest.raises(RuntimeError, match="router crashed"):
        w.engine.tick(TICK)


# ------------------------------------------------------------ statistics


def test_response_stats_mean_median_and_p90() -> None:
    stats = response_stats([float(x) for x in range(1, 11)])
    assert stats.count == 10
    assert stats.mean == 5.5
    assert stats.median == 5.5
    assert stats.p90 == pytest.approx(9.1)  # linear interpolation, numpy's default


def test_response_stats_of_nothing_is_empty() -> None:
    stats = response_stats([])
    assert (stats.count, stats.mean, stats.median, stats.p90) == (0, None, None, None)


# ------------------------------------------------------------ with the clock thread


def test_clock_thread_drives_the_engine() -> None:
    w = world([medical(1, node=4)])
    done = threading.Event()

    def tick(dt_s: float) -> None:
        if w.engine.tick(dt_s).arrived:
            done.set()

    clock = SimulationClock(tick, sim_seconds_per_tick=TICK, real_tick_s=0.0001)
    clock.start()
    try:
        assert done.wait(5.0)
    finally:
        clock.stop()
    assert clock.error is None
    assert w.engine.records()[0].arrived_at == 130.0


# ------------------------------------------------------------ requests from other threads (M7)


def test_reported_incident_is_counted_and_dispatched_next_tick() -> None:
    w = world([])
    w.engine.tick(TICK)
    assert w.engine.report(medical(7, node=4, at=10.0)) == 7
    assert w.engine.snapshot().reported == 0  # snapshots change only at ticks
    w.engine.tick(TICK)
    snap = w.engine.snapshot()
    assert (snap.reported, snap.dispatched) == (1, 1)


def test_manual_dispatch_sends_the_chosen_incident_now() -> None:
    recorder = FakeRecorder()
    units: list[Vehicle] = [
        Ambulance(1, HOME, home_station_id=1, emergency_speed_factor=1.0),
        Ambulance(2, HOME, home_station_id=1, emergency_speed_factor=1.0),
    ]
    w = world([], units=units, recorder=recorder)
    w.engine.tick(TICK)
    w.engine.report(medical(1, node=4, at=10.0))
    record = w.engine.dispatch_incident(1)
    assert (record.incident_id, record.unit_id, record.assigned_at) == (1, 1, 10.0)
    assert recorder.events == [("dispatched", record)]
    w.run_until(130.0)  # starts moving in the very next tick: 120 s drive
    assert w.engine.records()[0].arrived_at == 130.0


def test_manual_dispatch_shows_in_the_snapshot_at_once() -> None:
    """Regression: the snapshot kept the old unit states until the next tick."""
    w = world([])
    w.engine.tick(TICK)
    w.engine.report(medical(1, node=4, at=10.0))
    record = w.engine.dispatch_incident(1)
    snap = w.engine.snapshot()
    assert [u.incident_id for u in snap.units if u.unit_id == record.unit_id] == [1]
    assert snap.dispatched == 1
    assert snap.tick == 1  # no tick ran: only the view was refreshed


def test_manual_dispatch_of_an_unknown_incident_raises() -> None:
    from core.exceptions import IncidentNotFoundError

    w = world([])
    with pytest.raises(IncidentNotFoundError):
        w.engine.dispatch_incident(42)


def test_manual_dispatch_waits_while_a_tick_runs() -> None:
    """The engine lock keeps request threads out of a running tick."""
    seen: list[bool] = []

    class Spy(FakeRecorder):
        def dispatched(self, record: DispatchRecord) -> None:
            def try_lock() -> None:
                got = w.engine._lock.acquire(blocking=False)
                if got:
                    w.engine._lock.release()
                seen.append(got)

            other = threading.Thread(target=try_lock)
            other.start()
            other.join()

    w = world([medical(1, node=4)], recorder=Spy())
    w.engine.tick(TICK)
    assert seen == [False]
