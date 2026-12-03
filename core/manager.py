"""DispatchManager: the shared heart of the system, used by many threads at once.

Producers: request threads call ``report()`` to add incidents to the queue.
Consumer: the simulation clock thread (and manual dispatch requests) call
``dispatch_next()`` to take incidents out and send units. This is the
producer-consumer pattern from operating systems.

Shared mutable state and what protects it:

* the waiting queue (``_policy``) and ``_known_ids``: ``_queue_lock``
* the unit registry (``_units``), every Vehicle in it, and ``_strategy``:
  ``_units_lock``

LOCK ORDERING RULE: if code ever needs both locks, it must take ``_queue_lock``
first and ``_units_lock`` second. If one thread took them in one order and
another thread in the other order, each could hold one lock and wait forever
for the other (a deadlock). Today no method holds both at once, which is the
simplest way to follow the rule.

Slow work is done outside the locks: saving to the database and the final
route search happen with no lock held, so other threads are not kept waiting.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Protocol

from core.exceptions import InvalidIncidentError, NoUnitAvailableError, RouteNotFoundError
from core.incident import Incident, IncidentStatus
from core.scheduling import SchedulingPolicy
from core.strategies import DispatchStrategy, Router, TimedRoute
from core.vehicles import Vehicle, VehicleStatus


class IncidentStore(Protocol):
    """Where reported incidents are saved (db/repository.py, M5)."""

    def save_incident(self, incident: Incident) -> None:
        """Store one incident permanently."""


@dataclass(frozen=True)
class Assignment:
    """The result of one dispatch: which unit goes where, by which route."""

    incident: Incident
    unit: Vehicle
    route: TimedRoute


class DispatchManager:
    """Owns the incident queue and the units, and matches them safely."""

    def __init__(
        self,
        policy: SchedulingPolicy,
        strategy: DispatchStrategy,
        router: Router,
        traffic: Any = None,
        store: IncidentStore | None = None,
        use_locks: bool = True,
    ) -> None:
        """Create a manager with no units.

        ``use_locks=False`` exists ONLY for the race-condition demo. It must
        never be used in the server (the server refuses to start with it).
        """
        self._policy = policy
        self._strategy = strategy
        self._router = router
        self._traffic = traffic
        self._store = store
        self._units: dict[int, Vehicle] = {}
        self._known_ids: set[int] = set()
        self._use_locks = use_locks
        self._queue_lock: AbstractContextManager[Any] = (
            threading.Lock() if use_locks else nullcontext()
        )
        self._units_lock: AbstractContextManager[Any] = (
            threading.Lock() if use_locks else nullcontext()
        )
        # TEST HOOK ONLY: called inside the units critical section, between
        # choosing a unit and marking it assigned. Tests put a short sleep here
        # to make the race condition easy to see when the locks are off.
        self.critical_section_hook: Callable[[], None] | None = None

    @property
    def locks_enabled(self) -> bool:
        """True unless the manager was built for the race-condition demo."""
        return self._use_locks

    # ---------------------------------------------------------------- units

    def add_unit(self, unit: Vehicle) -> None:
        """Register a unit; unit ids must be unique."""
        with self._units_lock:
            if unit.unit_id in self._units:
                raise ValueError(f"unit {unit.unit_id} is already registered")
            self._units[unit.unit_id] = unit

    def units(self) -> list[Vehicle]:
        """Return a new list of all units (changing the list changes nothing here)."""
        with self._units_lock:
            return list(self._units.values())

    @contextmanager
    def units_locked(self) -> Iterator[list[Vehicle]]:
        """Hold the units lock while the caller reads or changes units.

        The simulation clock thread uses this to move units. Inside the block,
        do no slow work (route searches, database calls) and never ask for the
        queue lock, because that would break the lock ordering rule.
        Units come sorted by id, so a run is repeatable.
        """
        with self._units_lock:
            yield sorted(self._units.values(), key=lambda unit: unit.unit_id)

    def set_strategy(self, strategy: DispatchStrategy) -> None:
        """Use a different strategy from the next dispatch on."""
        with self._units_lock:
            self._strategy = strategy

    # ---------------------------------------------------------------- queue

    def queue_length(self) -> int:
        """Return how many incidents are waiting."""
        with self._queue_lock:
            return len(self._policy)

    def set_policy(self, policy: SchedulingPolicy) -> None:
        """Switch scheduling policy, moving every waiting incident across."""
        with self._queue_lock:
            while len(self._policy):
                policy.push(self._policy.pop())
            self._policy = policy

    def report(self, incident: Incident) -> int:
        """Accept a new incident (producer side) and return its id.

        Order: validate, save, then queue. Saving before queueing means an
        incident is never dispatched without a stored record.
        """
        if incident.status is not IncidentStatus.OPEN:
            raise InvalidIncidentError("only OPEN incidents can be reported")
        # Check and reserve the id in one step, so two threads cannot both
        # report the same id.
        with self._queue_lock:
            if incident.id in self._known_ids:
                raise InvalidIncidentError(f"incident {incident.id} was already reported")
            self._known_ids.add(incident.id)

        if self._store is not None:
            try:
                self._store.save_incident(incident)  # slow I/O: no lock held
            except BaseException:
                with self._queue_lock:
                    self._known_ids.discard(incident.id)  # free the id again
                raise

        with self._queue_lock:
            self._policy.push(incident)
        return incident.id

    # ---------------------------------------------------------------- dispatch

    def dispatch_next(self) -> Assignment | None:
        """Send a unit to the next waiting incident (consumer side).

        Returns None if nothing is waiting. Raises NoUnitAvailableError, or
        RouteNotFoundError, after putting the incident back in the queue.
        """
        with self._queue_lock:
            if not len(self._policy):
                return None
            incident = self._policy.pop()
        return self._dispatch(incident)

    def dispatch_incident(self, incident_id: int) -> Assignment:
        """Send a unit to one chosen waiting incident (manual dispatch).

        Raises IncidentNotFoundError if it is not waiting. On NoUnitAvailableError
        or RouteNotFoundError the incident goes back in the queue (for FCFS, to
        the front of the line).
        """
        with self._queue_lock:
            incident = self._policy.remove(incident_id)
        return self._dispatch(incident)

    def _dispatch(self, incident: Incident) -> Assignment:
        """Reserve a unit for an incident already taken out of the queue, then route it."""
        # CRITICAL SECTION: checking that a unit is idle, choosing it and
        # marking it assigned must happen as one step. Otherwise two threads
        # could both see the same idle unit and both take it.
        try:
            with self._units_lock:
                idle = [u for u in self._units.values() if u.status is VehicleStatus.IDLE]
                unit = self._strategy.choose_unit(incident, idle, self._router, self._traffic)
                if self.critical_section_hook is not None:
                    self.critical_section_hook()
                unit.assign(incident)  # reserve the unit; its route comes below
                incident.status = IncidentStatus.DISPATCHED
        except NoUnitAvailableError:
            self._put_back(incident)
            raise

        # The final route search is slow, so it runs with no lock held. The
        # unit is already reserved, so no other thread can take it meanwhile.
        try:
            route = self._router(unit.current_node, incident.node_id, self._traffic)
        except RouteNotFoundError:
            with self._units_lock:
                unit.release()
                incident.status = IncidentStatus.OPEN
            self._put_back(incident)
            raise

        with self._units_lock:
            unit.set_route(route)
        return Assignment(incident, unit, route)

    def _put_back(self, incident: Incident) -> None:
        """Return an incident that could not be dispatched to the queue."""
        with self._queue_lock:
            self._policy.requeue(incident)
