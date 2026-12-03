"""SimulationRuntime: the one live simulation run behind the server.

The REST routes call this class; it owns the engine, the clock thread and the
database writers of the current run, and builds a fresh run on every start.

States: stopped -> running <-> paused -> stopped. A run also ends by itself
("finished") after ``sim_hours`` simulated hours, and is "failed" if a tick
raised an error (the clock then stops and /health reports "degraded").

Threads: start / pause / resume / stop and strategy / policy changes are
serialised by ``_lock``. The clock thread never takes ``_lock`` (``stop`` holds
it while waiting for the clock thread to end, so that would deadlock).
Reports and manual dispatches go straight to the engine, which is thread-safe.
"""

from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from core.exceptions import DispatchError
from core.incident import Incident, IncidentType
from core.manager import DispatchManager
from core.scheduling import FCFSPolicy, PriorityAgeingPolicy, PriorityPolicy, SchedulingPolicy
from core.strategies import DispatchStrategy, NaiveStrategy, SmartStrategy, TimedRoute
from db.repository import Repository, RunRecorder, RunStore
from server.config import PolicyName, Settings, StrategyName
from server.ws import LiveBroadcaster
from sim.clock import SimulationClock
from sim.engine import DispatchRecord, EngineSnapshot, ResponseStats, SimulationEngine, UnitView
from sim.engine import response_stats as compute_response_stats
from sim.fleet import fleet_from_records
from sim.generator import IncidentGenerator
from sim.road_graph import RoadGraph
from sim.routing import astar
from sim.traffic import SECONDS_PER_HOUR, TrafficModel, traffic_rng

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Services:
    """Everything a request handler needs, kept on ``app.state.services``."""

    settings: Settings
    repository: Repository
    runtime: SimulationRuntime
    broadcaster: LiveBroadcaster


class SimulationStateError(DispatchError):
    """The request does not fit the simulation's state (e.g. pause while stopped)."""


class RoadNotFoundError(DispatchError):
    """There is no road with the given id on the map."""


@dataclass(frozen=True)
class SimStatus:
    """What the simulation is doing now."""

    state: str
    run_id: int | None
    now_s: float
    strategy: str
    policy: str


@dataclass(frozen=True)
class Kpis:
    """Key numbers of the current (or last) run."""

    run_id: int | None
    now_s: float
    reported: int
    dispatched: int
    arrived: int
    completed: int
    waiting: int
    units_busy: int
    units_idle: int
    reroutes: int
    response: ResponseStats


@dataclass
class _Run:
    """Everything that belongs to one run."""

    run_id: int
    traffic: TrafficModel
    manager: DispatchManager
    engine: SimulationEngine
    end_s: float  # simulation time at which the run finishes by itself
    clock: SimulationClock = field(init=False)  # set right after creation: its tick needs the run
    finished: threading.Event = field(default_factory=threading.Event)
    stopped: bool = False


def make_strategy(name: StrategyName, graph: RoadGraph) -> DispatchStrategy:
    """Return the dispatch strategy called ``name``."""
    if name == "naive":
        return NaiveStrategy(graph.position)
    return SmartStrategy()


def make_policy(
    name: PolicyName, clock: Callable[[], float], ageing_rate: float
) -> SchedulingPolicy:
    """Return a new, empty scheduling policy called ``name``."""
    if name == "fcfs":
        return FCFSPolicy()
    if name == "priority":
        return PriorityPolicy()
    return PriorityAgeingPolicy(clock, ageing_rate)


class SimulationRuntime:
    """Starts, controls and reports on the live simulation run."""

    def __init__(
        self,
        graph: RoadGraph,
        repository: Repository,
        settings: Settings,
        broadcaster: LiveBroadcaster,
    ) -> None:
        """Prepare a stopped runtime; nothing runs until ``start``."""
        self._graph = graph
        self._repository = repository
        self._settings = settings
        self._broadcaster = broadcaster
        self._strategy: StrategyName = settings.strategy
        self._policy: PolicyName = settings.policy
        self._run: _Run | None = None
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- state

    def status(self) -> SimStatus:
        """Return the current state, run id and simulation time."""
        run = self._run
        return SimStatus(
            state=self._state(run),
            run_id=run.run_id if run else None,
            now_s=run.engine.now_s if run else 0.0,
            strategy=self._strategy,
            policy=self._policy,
        )

    def health(self) -> str:
        """Return "ok", or "degraded" if the clock thread stopped with an error."""
        run = self._run
        if run is not None and run.clock.error is not None:
            return "degraded"
        return "ok"

    @staticmethod
    def _state(run: _Run | None) -> str:
        """Name the state of ``run``."""
        if run is None or run.stopped:
            return "stopped"
        if run.clock.error is not None:
            return "failed"
        if run.finished.is_set():
            return "finished"
        return "paused" if run.clock.is_paused else "running"

    # ---------------------------------------------------------------- control

    def start(self) -> SimStatus:
        """Start a new run (the previous one must be stopped)."""
        with self._lock:
            if self._state(self._run) in ("running", "paused"):
                raise SimulationStateError("the simulation is already running")
            if self._run is not None:
                self._end(self._run)
            self._run = self._build_run()
            self._run.clock.start()
            logger.info("simulation run %s started", self._run.run_id)
        return self.status()

    def pause(self) -> SimStatus:
        """Pause a running simulation."""
        with self._lock:
            self._require_state("running").clock.pause()
        return self.status()

    def resume(self) -> SimStatus:
        """Continue a paused simulation."""
        with self._lock:
            self._require_state("paused").clock.resume()
        return self.status()

    def stop(self) -> SimStatus:
        """Stop the current run for good; ``start`` begins a new one."""
        with self._lock:
            run = self._run
            if self._state(run) == "stopped" or run is None:
                raise SimulationStateError("the simulation is not running")
            self._end(run)
        return self.status()

    def shutdown(self) -> None:
        """Stop the clock thread when the server shuts down."""
        with self._lock:
            if self._run is not None and not self._run.stopped:
                self._end(self._run)

    def set_strategy(self, name: StrategyName) -> SimStatus:
        """Use another dispatch strategy, from now on and for later runs."""
        with self._lock:
            self._strategy = name
            if self._run is not None:
                self._run.manager.set_strategy(make_strategy(name, self._graph))
        return self.status()

    def set_policy(self, name: PolicyName) -> SimStatus:
        """Use another scheduling policy; waiting incidents move to the new queue."""
        with self._lock:
            self._policy = name
            if self._run is not None:
                traffic = self._run.traffic
                policy = make_policy(name, lambda: traffic.now_s, self._settings.ageing_rate)
                self._run.manager.set_policy(policy)
        return self.status()

    # ---------------------------------------------------------------- dispatchers

    def report(self, kind: IncidentType, severity: int, lat: float, lon: float) -> Incident:
        """Create, store and queue an incident at the junction nearest (lat, lon)."""
        run = self._active_run()
        incident = Incident(
            id=self._repository.next_incident_id(),
            type=kind,
            severity=severity,
            node_id=self._graph.nearest_node(lat, lon),
            lat=lat,
            lon=lon,
            reported_at=run.engine.now_s,
        )
        run.engine.report(incident)
        return incident

    def dispatch(self, incident_id: int) -> DispatchRecord:
        """Send a unit to one waiting incident now (manual dispatch)."""
        return self._active_run().engine.dispatch_incident(incident_id)

    def units(self) -> list[UnitView]:
        """Return every unit: live from the run, or as stored when nothing runs."""
        run = self._run
        if run is not None:
            return list(run.engine.snapshot().units)
        views = []
        for unit in self._repository.list_units():
            lat, lon = self._graph.position(unit.current_node)
            views.append(
                UnitView(unit.id, unit.unit_type, unit.status, unit.current_node, lat, lon, None)
            )
        return views

    def kpis(self) -> Kpis:
        """Return the key numbers of the current or last run."""
        run = self._run
        if run is None:
            return Kpis(None, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, compute_response_stats([]))
        snap: EngineSnapshot = run.engine.snapshot()
        busy = sum(1 for unit in snap.units if unit.incident_id is not None)
        return Kpis(
            run_id=run.run_id,
            now_s=snap.now_s,
            reported=snap.reported,
            dispatched=snap.dispatched,
            arrived=snap.arrived,
            completed=snap.completed,
            waiting=snap.queue_length,
            units_busy=busy,
            units_idle=len(snap.units) - busy,
            reroutes=snap.reroutes,
            response=compute_response_stats(run.engine.response_times()),
        )

    # ---------------------------------------------------------------- roads

    def close_road(self, u: int, v: int, key: int) -> None:
        """Close a road until it is reopened (affects every run)."""
        self._existing_road(u, v, key)
        self._graph.close_edge(u, v, key)

    def reopen_road(self, u: int, v: int, key: int) -> None:
        """Reopen a closed road."""
        self._existing_road(u, v, key)
        self._graph.reopen_edge(u, v, key)

    def jam_road(self, u: int, v: int, key: int, factor: float, duration_s: float) -> None:
        """Slow one road down by ``factor`` for ``duration_s`` simulated seconds."""
        self._existing_road(u, v, key)
        self._active_run().traffic.add_jam(u, v, key, factor, duration_s)

    def _existing_road(self, u: int, v: int, key: int) -> None:
        """Raise RoadNotFoundError unless the road exists."""
        if not self._graph.has_edge(u, v, key):
            raise RoadNotFoundError(f"no road {u}-{v}-{key}")

    # ---------------------------------------------------------------- internals

    def _require_state(self, wanted: str) -> _Run:
        """Return the run if it is in state ``wanted``; raise otherwise."""
        run = self._run
        if run is None or self._state(run) != wanted:
            raise SimulationStateError(f"the simulation is not {wanted}")
        return run

    def _active_run(self) -> _Run:
        """Return the run if it is running or paused."""
        run = self._run
        if run is None or self._state(run) not in ("running", "paused"):
            raise SimulationStateError("start the simulation first")
        return run

    def _end(self, run: _Run) -> None:
        """Stop the clock thread and record the end of the run (caller holds _lock)."""
        run.clock.stop()
        if run.clock.is_running:
            logger.error("clock thread of run %s did not stop in time", run.run_id)
        run.stopped = True
        self._repository.finish_run(run.run_id)
        logger.info("simulation run %s stopped", run.run_id)

    def _build_run(self) -> _Run:
        """Create the engine, units and clock of a new run (caller holds _lock)."""
        settings = self._settings
        stations = {station.id: station.node_id for station in self._repository.list_stations()}
        records = [(u.id, u.unit_type, u.station_id) for u in self._repository.list_units()]
        if not records:
            raise SimulationStateError("there are no units: run python -m db.seed first")
        units = fleet_from_records(records, stations)

        run_id = self._repository.create_run(
            settings.seed, self._strategy.upper(), self._policy.upper(), settings.sim_hours
        )
        for unit in units:  # every run starts with all units idle at their stations
            self._repository.set_unit_status(unit.unit_id, unit.status, unit.current_node)

        graph = self._graph
        traffic = TrafficModel(graph, traffic_rng(settings.seed))

        def router(src: int, dst: int, current_traffic: Any) -> TimedRoute:
            return astar(graph, src, dst, current_traffic)

        manager = DispatchManager(
            make_policy(self._policy, lambda: traffic.now_s, settings.ageing_rate),
            make_strategy(self._strategy, graph),
            router,
            traffic,
            store=RunStore(self._repository, run_id),
        )
        if not manager.locks_enabled:  # the race demo switch must never reach the server
            raise RuntimeError("the server refuses to run without dispatch locks")
        for unit in units:
            manager.add_unit(unit)
        engine = SimulationEngine(
            graph,
            manager,
            traffic,
            IncidentGenerator(graph, settings.seed, next_id=self._repository.next_incident_id),
            router,
            stations,
            recorder=RunRecorder(self._repository),
        )
        run = _Run(run_id, traffic, manager, engine, end_s=settings.sim_hours * SECONDS_PER_HOUR)
        run.clock = SimulationClock(
            functools.partial(self._tick, run),
            settings.sim_seconds_per_tick,
            settings.real_tick_s,
        )
        return run

    def _tick(self, run: _Run, dt_s: float) -> None:
        """Advance the engine, publish the snapshot, end the run on time (clock thread)."""
        snapshot = run.engine.tick(dt_s)
        self._broadcaster.publish_snapshot(snapshot)
        if snapshot.now_s >= run.end_s and not run.finished.is_set():
            run.finished.set()
            run.clock.pause()
            self._repository.finish_run(run.run_id)
            logger.info("simulation run %s finished", run.run_id)
