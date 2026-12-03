"""Tests for core/scheduling.py: FCFS, priority, and priority with ageing."""

import itertools
from collections.abc import Callable

import pytest

from core.incident import Incident, IncidentType
from core.scheduling import FCFSPolicy, PriorityAgeingPolicy, PriorityPolicy, SchedulingPolicy

_ids = itertools.count(1)


def incident(severity: int, reported_at: float, incident_id: int | None = None) -> Incident:
    return Incident(
        id=incident_id if incident_id is not None else next(_ids),
        type=IncidentType.MEDICAL,
        severity=severity,
        node_id=1,
        lat=12.9,
        lon=77.48,
        reported_at=reported_at,
    )


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def ageing(rate: float = 0.01, clock: Callable[[], float] | None = None) -> PriorityAgeingPolicy:
    return PriorityAgeingPolicy(clock or FakeClock(), ageing_rate=rate)


ALL_POLICIES: list[Callable[[], SchedulingPolicy]] = [FCFSPolicy, PriorityPolicy, ageing]
each_policy = pytest.mark.parametrize("make_policy", ALL_POLICIES)


# ------------------------------------------------------------ shared behaviour


@each_policy
def test_length_counts_waiting_incidents(make_policy: Callable[[], SchedulingPolicy]) -> None:
    policy = make_policy()
    assert len(policy) == 0
    policy.push(incident(3, 0.0))
    policy.push(incident(3, 1.0))
    assert len(policy) == 2
    policy.pop()
    assert len(policy) == 1


@each_policy
def test_pop_from_an_empty_queue_raises(make_policy: Callable[[], SchedulingPolicy]) -> None:
    with pytest.raises(IndexError):
        make_policy().pop()


@each_policy
def test_every_incident_comes_out_exactly_once(make_policy: Callable[[], SchedulingPolicy]) -> None:
    policy = make_policy()
    pushed = [incident(s, float(t)) for t, s in enumerate([1, 5, 3, 3, 2, 4, 1, 5])]
    for item in pushed:
        policy.push(item)
    popped = [policy.pop() for _ in pushed]
    assert sorted(i.id for i in popped) == sorted(i.id for i in pushed)


# ------------------------------------------------------------ FCFS


def test_fcfs_serves_in_order_of_arrival_whatever_the_severity() -> None:
    policy = FCFSPolicy()
    first, second, third = incident(1, 0.0), incident(5, 1.0), incident(3, 2.0)
    for item in (first, second, third):
        policy.push(item)
    assert [policy.pop() for _ in range(3)] == [first, second, third]


def test_fcfs_requeue_puts_an_incident_back_at_the_front() -> None:
    """An incident that could not be dispatched keeps its place in the line."""
    policy = FCFSPolicy()
    first, second = incident(3, 0.0), incident(3, 1.0)
    policy.push(first)
    policy.push(second)
    policy.requeue(policy.pop())
    assert policy.pop() is first


# ------------------------------------------------------------ priority


def test_priority_serves_highest_severity_then_earliest() -> None:
    policy = PriorityPolicy()
    low, high_late, high_early = incident(1, 0.0), incident(5, 9.0), incident(5, 3.0)
    for item in (low, high_late, high_early):
        policy.push(item)
    assert [policy.pop() for _ in range(3)] == [high_early, high_late, low]


@pytest.mark.parametrize("make_policy", [PriorityPolicy, ageing])
def test_requeue_keeps_the_priority_order(make_policy: Callable[[], SchedulingPolicy]) -> None:
    policy = make_policy()
    high, low = incident(5, 0.0), incident(1, 0.0)
    policy.push(high)
    policy.push(low)
    policy.requeue(policy.pop())
    assert policy.pop() is high


# ------------------------------------------------------------ ageing


def test_without_waiting_ageing_behaves_like_priority() -> None:
    policy = ageing(rate=0.01)
    low, high = incident(1, 0.0), incident(5, 0.0)
    policy.push(low)
    policy.push(high)
    assert policy.pop() is high


def test_long_wait_beats_higher_severity() -> None:
    """Severity 1 reported at 0 s; severity 5 reported at 500 s; now 500 s.

    With 0.01 points per second: 1 + 0.01 * 500 = 6.0, which beats 5.0.
    """
    clock = FakeClock()
    policy = ageing(rate=0.01, clock=clock)
    old_minor, new_major = incident(1, 0.0), incident(5, 500.0)
    policy.push(new_major)
    policy.push(old_minor)
    clock.now = 500.0
    assert policy.pop() is old_minor


def test_short_wait_does_not_beat_higher_severity() -> None:
    """Same as above but the minor one waited only 300 s: 1 + 3 = 4.0 < 5.0."""
    clock = FakeClock()
    policy = ageing(rate=0.01, clock=clock)
    old_minor, new_major = incident(1, 200.0), incident(5, 500.0)
    policy.push(new_major)
    policy.push(old_minor)
    clock.now = 500.0
    assert policy.pop() is new_major


def test_ageing_matches_effective_priority() -> None:
    """The pop order equals sorting by Incident.effective_priority at that moment."""
    clock = FakeClock()
    policy = ageing(rate=0.004, clock=clock)
    items = [incident(s, t) for s, t in [(1, 0), (4, 600), (2, 100), (5, 900), (3, 300)]]
    for item in items:
        policy.push(item)
    clock.now = 1000.0
    expected = sorted(
        items, key=lambda i: (-i.effective_priority(1000.0, 0.004), i.reported_at, i.id)
    )
    assert [policy.pop() for _ in items] == expected


@pytest.mark.parametrize("rate", [-0.1, float("nan"), float("inf")])
def test_bad_ageing_rate_is_rejected(rate: float) -> None:
    with pytest.raises(ValueError, match="ageing"):
        ageing(rate=rate)


# ------------------------------------------------------------ starvation


def serve_under_constant_high_load(policy: SchedulingPolicy, clock: FakeClock) -> int | None:
    """One severity-1 incident waits while a new severity-5 incident arrives every minute.

    One incident is served per minute, for 24 hours. Return the minute in which
    the severity-1 incident was served, or None if it never was.
    """
    minor = incident(1, 0.0)
    policy.push(minor)
    for minute in range(1, 24 * 60 + 1):
        clock.now = minute * 60.0
        policy.push(incident(5, clock.now))
        if policy.pop() is minor:
            return minute
    return None


def test_plain_priority_starves_a_minor_incident() -> None:
    assert serve_under_constant_high_load(PriorityPolicy(), FakeClock()) is None


def test_ageing_prevents_starvation() -> None:
    """Each minute the minor incident competes with a brand-new severity-5 one.

    At 0.002 points per second it needs more than 4 extra points, so more than
    2,000 s of waiting. Minute 33 (1,980 s): 1 + 3.96 = 4.96, loses to 5.
    Minute 34 (2,040 s): 1 + 4.08 = 5.08, wins.
    """
    clock = FakeClock()
    policy = PriorityAgeingPolicy(clock, ageing_rate=0.002)
    assert serve_under_constant_high_load(policy, clock) == 34


# ------------------------------------------------------------ remove one incident (M7)


@each_policy
def test_remove_takes_out_one_incident_and_keeps_the_order(
    make_policy: Callable[[], SchedulingPolicy],
) -> None:
    policy = make_policy()
    cases = [incident(3, 1.0), incident(5, 2.0), incident(1, 3.0), incident(4, 4.0)]
    for case in cases:
        policy.push(case)
    reference = make_policy()
    for case in cases:
        if case is not cases[1]:
            reference.push(case)
    assert policy.remove(cases[1].id) is cases[1]
    assert len(policy) == 3
    assert [policy.pop() for _ in range(3)] == [reference.pop() for _ in range(3)]


@each_policy
def test_removing_an_unknown_incident_raises(make_policy: Callable[[], SchedulingPolicy]) -> None:
    from core.exceptions import IncidentNotFoundError

    policy = make_policy()
    policy.push(incident(3, 1.0, incident_id=500))
    with pytest.raises(IncidentNotFoundError, match="501"):
        policy.remove(501)
    assert len(policy) == 1
