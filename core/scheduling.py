"""Scheduling policies: which waiting incident is dispatched next.

These are the same ideas as CPU scheduling in an operating system:
first-come-first-served, priority, and priority with ageing (which stops
low-priority work from waiting forever, called starvation).

Thread safety: policies contain no locks. The DispatchManager only calls them
while holding its ``_queue_lock``.
"""

from __future__ import annotations

import heapq
import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable

from core.exceptions import IncidentNotFoundError
from core.incident import Incident


class SchedulingPolicy(ABC):
    """A queue of waiting incidents with its own rule for what comes out first."""

    @abstractmethod
    def push(self, incident: Incident) -> None:
        """Add a newly reported incident."""

    @abstractmethod
    def pop(self) -> Incident:
        """Remove and return the incident to serve next; IndexError if empty."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of waiting incidents."""

    @abstractmethod
    def remove(self, incident_id: int) -> Incident:
        """Take one incident out of the queue by id (for manual dispatch).

        O(n): the queue is searched. Raises IncidentNotFoundError if no
        waiting incident has this id.
        """

    def requeue(self, incident: Incident) -> None:
        """Put back an incident that was popped but could not be dispatched.

        Priority queues order by the incident's own data, so a normal push puts
        it back in the right place. FCFS overrides this to keep its place in line.
        """
        self.push(incident)


class FCFSPolicy(SchedulingPolicy):
    """First come, first served: a FIFO queue (collections.deque).

    deque adds and removes at both ends in O(1); a list would need O(n) to
    remove from the front.
    """

    def __init__(self) -> None:
        """Create an empty queue."""
        self._queue: deque[Incident] = deque()

    def push(self, incident: Incident) -> None:
        """Join the back of the line."""
        self._queue.append(incident)

    def pop(self) -> Incident:
        """Serve the front of the line."""
        return self._queue.popleft()

    def requeue(self, incident: Incident) -> None:
        """Go back to the front: the incident has waited longest."""
        self._queue.appendleft(incident)

    def remove(self, incident_id: int) -> Incident:
        """Take one incident out of the line; the others keep their order."""
        for incident in self._queue:
            if incident.id == incident_id:
                self._queue.remove(incident)
                return incident
        raise IncidentNotFoundError(f"incident {incident_id} is not waiting")

    def __len__(self) -> int:
        """Return the number of waiting incidents."""
        return len(self._queue)


class PriorityPolicy(SchedulingPolicy):
    """Highest severity first, then earliest reported: a min-heap (heapq).

    ``Incident.__lt__`` defines the order, so push and pop are O(log n).
    """

    def __init__(self) -> None:
        """Create an empty queue."""
        self._heap: list[Incident] = []

    def push(self, incident: Incident) -> None:
        """Add an incident in O(log n)."""
        heapq.heappush(self._heap, incident)

    def pop(self) -> Incident:
        """Remove the most urgent incident in O(log n)."""
        return heapq.heappop(self._heap)

    def __len__(self) -> int:
        """Return the number of waiting incidents."""
        return len(self._heap)

    def remove(self, incident_id: int) -> Incident:
        """Take one incident out: drop it from the list, then rebuild the heap (O(n))."""
        for index, incident in enumerate(self._heap):
            if incident.id == incident_id:
                del self._heap[index]
                heapq.heapify(self._heap)
                return incident
        raise IncidentNotFoundError(f"incident {incident_id} is not waiting")


class PriorityAgeingPolicy(SchedulingPolicy):
    """Priority that grows with waiting time, so nothing waits forever.

    Effective priority at time ``now`` is (see ``Incident.effective_priority``):

        severity + rate * (now - reported_at)
        = (severity - rate * reported_at) + rate * now

    The last term, ``rate * now``, is the same for every waiting incident, so
    it never changes which one is largest. The order therefore depends only on
    ``severity - rate * reported_at``, which is fixed when the incident is
    reported. That lets us keep a normal heap with O(log n) push and pop,
    instead of rescanning every incident each time.
    """

    def __init__(self, clock: Callable[[], float], ageing_rate: float) -> None:
        """Create an empty queue.

        ``clock`` returns the simulation time, and ``ageing_rate`` is priority
        points gained per second of waiting.
        """
        if not (math.isfinite(ageing_rate) and ageing_rate >= 0.0):
            raise ValueError("ageing_rate must be a finite number, zero or more")
        self._clock = clock
        self._rate = ageing_rate
        # Entries: (-fixed key, reported_at, id, incident). heapq pops the
        # smallest, so the key is negated to get the largest priority first.
        self._heap: list[tuple[float, float, int, Incident]] = []

    def push(self, incident: Incident) -> None:
        """Add an incident in O(log n)."""
        fixed_key = incident.severity - self._rate * incident.reported_at
        heapq.heappush(self._heap, (-fixed_key, incident.reported_at, incident.id, incident))

    def pop(self) -> Incident:
        """Remove the incident with the highest effective priority now."""
        return heapq.heappop(self._heap)[3]

    def __len__(self) -> int:
        """Return the number of waiting incidents."""
        return len(self._heap)

    def remove(self, incident_id: int) -> Incident:
        """Take one incident out: drop its entry, then rebuild the heap (O(n))."""
        for index, entry in enumerate(self._heap):
            if entry[2] == incident_id:
                del self._heap[index]
                heapq.heapify(self._heap)
                return entry[3]
        raise IncidentNotFoundError(f"incident {incident_id} is not waiting")
