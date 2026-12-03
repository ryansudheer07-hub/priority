"""SimulationEngine: what happens in one tick of simulated time.

Tick order (each tick covers the interval ending at the new ``now``):

1. Move the clock to ``now`` and update traffic (rush hour, jams, floods).
2. Report every incident generated before ``now`` to the DispatchManager.
3. Dispatch waiting incidents until the queue is empty or the first one
   cannot be served yet (no suitable idle unit, or no route). It stays first
   in the queue and is tried again next tick.
4. Move every unit that was not dispatched in this tick. Units arriving on
   scene start their service time; units whose service time is over are
   sent home; units back home become idle.
5. Re-route: if the rest of a unit's route has become more than 20% slower
   than when it was planned (a jam, a flood, a closed road), search again from
   the next junction ahead and switch if the new route is faster.
6. Publish a new immutable snapshot (for the WebSocket in M7).

Arrival times are measured at tick resolution (the end of the tick).

Threads: ``tick`` runs on the clock thread; ``report`` and ``dispatch_incident``
are called by request threads. ``_lock`` (the engine lock) is held for a whole
tick and for a manual dispatch, so the two never run at the same time and the
engine's own tables (plans, service end times) need no other protection.
Lock ordering: engine lock -> queue lock -> units lock; ``_records_lock`` is
a leaf lock (nothing else is locked inside it).
Units are changed only while holding the manager's units lock
(``DispatchManager.units_locked``); route searches and recorder calls
(database I/O) happen with no units lock held.
Any thread may call ``snapshot``, ``records`` and ``response_times``.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from core.exceptions import NoUnitAvailableError, RouteNotFoundError
from core.incident import Incident, IncidentStatus, IncidentType
from core.manager import Assignment, DispatchManager
from core.strategies import Router, TimedRoute
from core.vehicles import EdgeLike, RouteLike, UnitType, Vehicle, VehicleStatus
from sim.road_graph import RoadGraph

logger = logging.getLogger(__name__)

_MOVING = (VehicleStatus.EN_ROUTE, VehicleStatus.RETURNING)


class IncidentSource(Protocol):
    """Where new incidents and service times come from (sim.generator)."""

    def generate_until(self, until_s: float) -> list[Incident]:
        """Return the incidents reported before ``until_s``."""

    def service_time_s(self, incident: Incident) -> float:
        """Return how long a unit stays on scene."""


class MovingTraffic(Protocol):
    """Traffic that changes with time (sim.traffic.TrafficModel)."""

    def update(self, now_s: float) -> None:
        """Move traffic forward to ``now_s``."""

    def edge_time(self, edge: EdgeLike) -> float:
        """Return the current travel time of ``edge``."""


@dataclass(frozen=True)
class EngineConfig:
    """Engine settings."""

    reroute_slowdown: float = 1.2  # search again when the rest of a route is 20% slower

    def __post_init__(self) -> None:
        """Reject impossible settings."""
        if not (math.isfinite(self.reroute_slowdown) and self.reroute_slowdown >= 1.0):
            raise ValueError("reroute_slowdown must be a finite number, 1 or more")


@dataclass(frozen=True)
class DispatchRecord:
    """One dispatch and its timings (simulation seconds)."""

    incident_id: int
    incident_type: IncidentType
    severity: int
    unit_id: int
    incident_node: int
    reported_at: float
    assigned_at: float
    planned_drive_s: float
    arrived_at: float | None = None
    completed_at: float | None = None

    @property
    def response_time_s(self) -> float | None:
        """Seconds from report to arrival, or None before arrival."""
        if self.arrived_at is None:
            return None
        return self.arrived_at - self.reported_at


class DispatchRecorder(Protocol):
    """Receives each step of a dispatch, e.g. to store it in the database."""

    def dispatched(self, record: DispatchRecord) -> None:
        """Handle a unit being sent."""

    def arrived(self, record: DispatchRecord) -> None:
        """Handle the unit reaching the incident."""

    def completed(self, record: DispatchRecord) -> None:
        """Handle the unit finishing on scene."""

    def returned_home(self, unit_id: int, node_id: int) -> None:
        """Handle a unit back at its station and idle again."""


@dataclass(frozen=True)
class UnitView:
    """A read-only picture of one unit."""

    unit_id: int
    unit_type: UnitType
    status: VehicleStatus
    node_id: int
    lat: float
    lon: float
    incident_id: int | None


@dataclass(frozen=True)
class EngineSnapshot:
    """Everything a viewer needs after one tick. Never changed once published."""

    tick: int
    now_s: float
    queue_length: int
    units: tuple[UnitView, ...]
    reported: int
    dispatched: int
    arrived: int
    completed: int
    reroutes: int


@dataclass(frozen=True)
class ResponseStats:
    """Summary of response times in seconds (None when there are none)."""

    count: int
    mean: float | None
    median: float | None
    p90: float | None


def response_stats(values: Iterable[float]) -> ResponseStats:
    """Return count, mean, median and 90th percentile (linear interpolation)."""
    data = np.asarray(list(values), dtype=float)
    if data.size == 0:
        return ResponseStats(0, None, None, None)
    return ResponseStats(
        count=int(data.size),
        mean=float(np.mean(data)),
        median=float(np.median(data)),
        p90=float(np.percentile(data, 90)),
    )


@dataclass(frozen=True)
class _Plan:
    """Edge travel times of a route when it was (last) planned."""

    route: RouteLike
    times: tuple[float, ...]


@dataclass(frozen=True)
class _Check:
    """A unit whose remaining route became too slow; to be searched again."""

    unit: Vehicle
    route: RouteLike
    start: int
    end: int
    current_ahead_s: float


class SimulationEngine:
    """Runs the simulation one tick at a time."""

    def __init__(
        self,
        graph: RoadGraph,
        manager: DispatchManager,
        traffic: MovingTraffic,
        source: IncidentSource,
        router: Router,
        station_nodes: Mapping[int, int],
        config: EngineConfig | None = None,
        recorder: DispatchRecorder | None = None,
    ) -> None:
        """Prepare an engine at simulation time 0.

        ``station_nodes`` maps station id -> junction; units drive home there.
        """
        self._graph = graph
        self._manager = manager
        self._traffic = traffic
        self._source = source
        self._router = router
        self._station_nodes = dict(station_nodes)
        self._config = config or EngineConfig()
        self._recorder = recorder
        with manager.units_locked() as units:
            for unit in units:
                if unit.home_station_id not in self._station_nodes:
                    raise ValueError(
                        f"unit {unit.unit_id} belongs to unknown station {unit.home_station_id}"
                    )
        self._now_s = 0.0
        self._tick = 0
        self._reported = 0
        self._reroutes = 0
        self._plans: dict[int, _Plan] = {}  # unit id -> plan of its current route
        self._scene_ends: dict[int, float] = {}  # unit id -> end of its service time
        self._records: dict[int, DispatchRecord] = {}  # incident id -> record
        self._records_lock = threading.Lock()
        self._lock = threading.Lock()  # the engine lock: one tick or manual dispatch at a time
        self._snapshot = self._build_snapshot()

    # ---------------------------------------------------------------- reading

    @property
    def now_s(self) -> float:
        """Simulation time at the end of the last tick."""
        return self._now_s

    def snapshot(self) -> EngineSnapshot:
        """Return the latest published snapshot (safe from any thread)."""
        return self._snapshot

    def records(self) -> list[DispatchRecord]:
        """Return all dispatch records, oldest first (a new list)."""
        with self._records_lock:
            return list(self._records.values())

    def response_times(self) -> list[float]:
        """Return the response time of every incident reached so far."""
        return [r.response_time_s for r in self.records() if r.response_time_s is not None]

    # ---------------------------------------------------------------- requests

    def report(self, incident: Incident) -> int:
        """Accept an incident reported by a dispatcher; it is dispatched at the next tick.

        Does not take the engine lock: the manager's own locks make reporting
        safe, so many dispatchers can report at once (producers).
        """
        incident_id = self._manager.report(incident)
        with self._records_lock:
            self._reported += 1
        return incident_id

    def dispatch_incident(self, incident_id: int) -> DispatchRecord:
        """Send a unit to one chosen waiting incident now (manual dispatch).

        Waits for a running tick to finish. Raises IncidentNotFoundError,
        NoUnitAvailableError or RouteNotFoundError like the manager does.
        """
        with self._lock:
            assignment = self._manager.dispatch_incident(incident_id)
            record = self._record_assignment(assignment)
            self._snapshot = self._build_snapshot()  # readers see the busy unit now
        self._tell_recorder("dispatched", record)
        return record

    # ---------------------------------------------------------------- tick

    def tick(self, dt_s: float) -> EngineSnapshot:
        """Advance the simulation by ``dt_s`` seconds and return the new snapshot."""
        if not (math.isfinite(dt_s) and dt_s >= 0.0):
            raise ValueError("dt_s must be zero or more seconds")
        with self._lock:
            return self._tick_locked(dt_s)

    def _tick_locked(self, dt_s: float) -> EngineSnapshot:
        """Run the body of ``tick``; the caller holds the engine lock."""
        now = self._now_s + dt_s
        self._traffic.update(now)  # 1
        self._now_s = now
        for incident in self._source.generate_until(now):  # 2
            self.report(incident)
        just_dispatched = self._dispatch_waiting()  # 3
        events, homecomings, home_trips, checks = self._move_units(dt_s, just_dispatched)  # 4
        self._plan_routes(home_trips, checks)  # 5
        for kind, record in events:  # recorder I/O with no units lock held
            self._tell_recorder(kind, record)
        for unit_id, node_id in homecomings:
            if self._recorder is not None:
                self._recorder.returned_home(unit_id, node_id)
        self._tick += 1
        self._snapshot = self._build_snapshot()  # 6: one assignment publishes it
        return self._snapshot

    def _dispatch_waiting(self) -> set[int]:
        """Dispatch until the queue is empty or blocked; return the units sent."""
        sent: set[int] = set()
        while True:
            try:
                assignment = self._manager.dispatch_next()
            except (NoUnitAvailableError, RouteNotFoundError):
                break  # the first incident waits; the manager put it back in front
            if assignment is None:
                break
            record = self._record_assignment(assignment)
            sent.add(record.unit_id)
            self._tell_recorder("dispatched", record)
        return sent

    def _record_assignment(self, assignment: Assignment) -> DispatchRecord:
        """Store the record and route plan of a new dispatch; the caller holds the engine lock."""
        incident, unit, route = assignment.incident, assignment.unit, assignment.route
        record = DispatchRecord(
            incident_id=incident.id,
            incident_type=incident.type,
            severity=incident.severity,
            unit_id=unit.unit_id,
            incident_node=incident.node_id,
            reported_at=incident.reported_at,
            assigned_at=self._now_s,
            planned_drive_s=route.total_time_s * unit.speed_factor(),
        )
        with self._records_lock:
            self._records[incident.id] = record
        self._plans[unit.unit_id] = self._plan(route)
        return record

    def _move_units(
        self, dt_s: float, skip: set[int]
    ) -> tuple[
        list[tuple[str, DispatchRecord]],
        list[tuple[int, int]],
        list[tuple[Vehicle, int, int]],
        list[_Check],
    ]:
        """Drive, arrive and complete under the units lock; collect follow-up work."""
        events: list[tuple[str, DispatchRecord]] = []
        homecomings: list[tuple[int, int]] = []
        home_trips: list[tuple[Vehicle, int, int]] = []
        checks: list[_Check] = []
        with self._manager.units_locked() as units:
            for unit in units:
                if unit.unit_id in skip:
                    continue  # dispatched at the end of this tick: starts next tick
                if self._move_one(unit, dt_s, events):
                    homecomings.append((unit.unit_id, unit.current_node))
                if unit.status is VehicleStatus.RETURNING and unit.route is None:
                    home = self._station_nodes[unit.home_station_id]
                    home_trips.append((unit, unit.current_node, home))
                elif unit.status in _MOVING and unit.route is not None:
                    check = self._slowdown_check(unit, unit.route)
                    if check is not None:
                        checks.append(check)
        return events, homecomings, home_trips, checks

    def _move_one(
        self, unit: Vehicle, dt_s: float, events: list[tuple[str, DispatchRecord]]
    ) -> bool:
        """Move one unit and handle its arrival or the end of its service.

        Returns True if the unit got back home in this tick.
        """
        # An EN_ROUTE unit without a route is still being routed by the manager.
        if unit.status in _MOVING and unit.route is not None:
            if not unit.advance(dt_s, self._traffic):
                return False
            self._plans.pop(unit.unit_id, None)
            if unit.status is VehicleStatus.RETURNING:
                unit.arrive()  # home again: IDLE
                return True
            incident = self._incident_of(unit)
            unit.arrive()
            self._scene_ends[unit.unit_id] = self._now_s + self._source.service_time_s(incident)
            events.append(("arrived", self._update_record(incident.id, arrived_at=self._now_s)))
        elif unit.status is VehicleStatus.ON_SCENE:
            if self._now_s < self._scene_ends[unit.unit_id]:
                return False
            incident = self._incident_of(unit)
            unit.complete()
            incident.status = IncidentStatus.RESOLVED
            del self._scene_ends[unit.unit_id]
            events.append(("completed", self._update_record(incident.id, completed_at=self._now_s)))
        return False

    def _slowdown_check(self, unit: Vehicle, route: RouteLike) -> _Check | None:
        """Return a check if the rest of ``route`` (the unit's route) got too slow."""
        plan = self._plans.get(unit.unit_id)
        if plan is None or plan.route is not route:
            self._plans[unit.unit_id] = self._plan(route)  # first look at this route
            return None
        ahead = unit.edges_ahead()
        if not ahead:
            return None
        planned = sum(plan.times[len(plan.times) - len(ahead) :])
        current = sum(self._traffic.edge_time(edge) for edge in ahead)
        if current <= self._config.reroute_slowdown * planned:
            return None
        return _Check(unit, route, unit.next_free_node(), ahead[-1].v, current)

    def _plan_routes(
        self, home_trips: list[tuple[Vehicle, int, int]], checks: list[_Check]
    ) -> None:
        """Search routes with no lock held, then apply them under the units lock."""
        found_home: list[tuple[Vehicle, int, TimedRoute]] = []
        for unit, src, dst in home_trips:
            route = self._search(src, dst)
            if route is not None:
                found_home.append((unit, src, route))
        found_new: list[tuple[_Check, TimedRoute]] = []
        for check in checks:
            route = self._search(check.start, check.end)
            if route is not None:
                found_new.append((check, route))
        if not found_home and not found_new:
            return
        with self._manager.units_locked():
            for unit, src, route in found_home:
                # Only this thread changes returning units, but check anyway.
                if (
                    unit.status is VehicleStatus.RETURNING
                    and unit.route is None
                    and unit.current_node == src
                ):
                    unit.set_route(route)
                    self._plans[unit.unit_id] = self._plan(route)
            for check, route in found_new:
                unit = check.unit
                if unit.route is None or unit.route is not check.route:
                    continue  # the unit's route changed meanwhile
                if route.total_time_s < check.current_ahead_s:
                    unit.change_route_ahead(route)
                    self._reroutes += 1
                # Re-plan either way, so the same slowdown does not trigger again.
                self._plans[unit.unit_id] = self._plan(unit.route)

    def _search(self, src: int, dst: int) -> TimedRoute | None:
        """Return a route, or None if roads are closed (tried again next tick)."""
        try:
            return self._router(src, dst, self._traffic)
        except RouteNotFoundError:
            logger.debug("no open route from %s to %s yet; trying again next tick", src, dst)
            return None

    # ---------------------------------------------------------------- helpers

    def _plan(self, route: RouteLike) -> _Plan:
        """Remember the current travel time of each edge of ``route``."""
        return _Plan(route, tuple(self._traffic.edge_time(edge) for edge in route.edges))

    @staticmethod
    def _incident_of(unit: Vehicle) -> Incident:
        """Return the unit's incident; a missing one is a programming error."""
        if unit.incident is None:
            raise RuntimeError(f"unit {unit.unit_id} has no incident")
        return unit.incident

    def _update_record(
        self, incident_id: int, arrived_at: float | None = None, completed_at: float | None = None
    ) -> DispatchRecord:
        """Store the arrival or completion time of a dispatch; return the new record."""
        with self._records_lock:
            record = self._records.get(incident_id)
            if record is None:
                raise RuntimeError(f"incident {incident_id} was not dispatched by the engine")
            if arrived_at is not None:
                record = replace(record, arrived_at=arrived_at)
            if completed_at is not None:
                record = replace(record, completed_at=completed_at)
            self._records[incident_id] = record
        return record

    def _tell_recorder(self, kind: str, record: DispatchRecord) -> None:
        """Pass one event to the recorder, if there is one."""
        if self._recorder is None:
            return
        if kind == "dispatched":
            self._recorder.dispatched(record)
        elif kind == "arrived":
            self._recorder.arrived(record)
        else:
            self._recorder.completed(record)

    def _build_snapshot(self) -> EngineSnapshot:
        """Collect the current state into a new immutable snapshot."""
        with self._manager.units_locked() as units:
            views = tuple(
                UnitView(
                    unit_id=unit.unit_id,
                    unit_type=unit.unit_type,
                    status=unit.status,
                    node_id=unit.current_node,
                    lat=self._graph.position(unit.current_node)[0],
                    lon=self._graph.position(unit.current_node)[1],
                    incident_id=unit.incident.id if unit.incident is not None else None,
                )
                for unit in units
            )
        records = self.records()
        return EngineSnapshot(
            tick=self._tick,
            now_s=self._now_s,
            queue_length=self._manager.queue_length(),  # units lock already released
            units=views,
            reported=self._reported,
            dispatched=len(records),
            arrived=sum(1 for r in records if r.arrived_at is not None),
            completed=sum(1 for r in records if r.completed_at is not None),
            reroutes=self._reroutes,
        )
