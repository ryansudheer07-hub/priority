"""Tests for core/manager.py (single thread; see tests/integration/test_race.py)."""

from dataclasses import dataclass, field
from typing import Any

import pytest

from core.exceptions import (
    InvalidIncidentError,
    NoUnitAvailableError,
    RouteNotFoundError,
)
from core.incident import Incident, IncidentStatus, IncidentType
from core.manager import Assignment, DispatchManager
from core.scheduling import FCFSPolicy, PriorityPolicy
from core.strategies import NaiveStrategy, SmartStrategy, TimedRoute
from core.vehicles import Ambulance, FireEngine, VehicleStatus


@dataclass
class FakeRoute:
    total_time_s: float
    edges: list[Any] = field(default_factory=list)


class FakeRouter:
    """Every unit can reach every incident in 60 s, unless told otherwise."""

    def __init__(self) -> None:
        self.unreachable: set[int] = set()  # incident nodes with no route

    def __call__(self, src: int, dst: int, traffic: Any) -> TimedRoute:
        if dst in self.unreachable:
            raise RouteNotFoundError(f"no route to {dst}")
        return FakeRoute(60.0)


class FakeStore:
    """Remembers saved incidents; can be told to fail."""

    def __init__(self) -> None:
        self.saved: list[int] = []
        self.fail = False

    def save_incident(self, incident: Incident) -> None:
        if self.fail:
            raise OSError("database is down")
        self.saved.append(incident.id)


def incident(
    incident_id: int,
    severity: int = 3,
    kind: IncidentType = IncidentType.MEDICAL,
    node: int = 5,
) -> Incident:
    return Incident(
        id=incident_id,
        type=kind,
        severity=severity,
        node_id=node,
        lat=12.9,
        lon=77.48,
        reported_at=float(incident_id),
    )


def manager(**changes: Any) -> DispatchManager:
    settings: dict[str, Any] = {
        "policy": PriorityPolicy(),
        "strategy": SmartStrategy(),
        "router": FakeRouter(),
    }
    settings.update(changes)
    result = DispatchManager(**settings)
    result.add_unit(Ambulance(unit_id=1, current_node=1, home_station_id=1))
    return result


# ------------------------------------------------------------ report


def test_report_queues_saves_and_returns_the_id() -> None:
    store = FakeStore()
    m = manager(store=store)
    assert m.report(incident(7)) == 7
    assert m.queue_length() == 1
    assert store.saved == [7]


def test_report_without_a_store_still_queues() -> None:
    m = manager()
    m.report(incident(7))
    assert m.queue_length() == 1


def test_same_incident_id_cannot_be_reported_twice() -> None:
    m = manager()
    m.report(incident(7))
    with pytest.raises(InvalidIncidentError, match="7"):
        m.report(incident(7))
    assert m.queue_length() == 1


def test_only_open_incidents_can_be_reported() -> None:
    case = incident(7)
    case.status = IncidentStatus.RESOLVED
    with pytest.raises(InvalidIncidentError, match="OPEN"):
        manager().report(case)


def test_incident_that_cannot_be_saved_is_not_queued() -> None:
    """Saving comes first, so nothing is dispatched without a stored record."""
    store = FakeStore()
    store.fail = True
    m = manager(store=store)
    with pytest.raises(OSError, match="database"):
        m.report(incident(7))
    assert m.queue_length() == 0
    store.fail = False
    assert m.report(incident(7)) == 7  # the id is free again


# ------------------------------------------------------------ dispatch


def test_dispatch_with_an_empty_queue_returns_none() -> None:
    assert manager().dispatch_next() is None


def test_dispatch_assigns_a_unit_and_gives_it_a_route() -> None:
    m = manager()
    case = incident(7)
    m.report(case)
    result = m.dispatch_next()
    assert isinstance(result, Assignment)
    assert (result.incident, result.unit.unit_id, result.route.total_time_s) == (case, 1, 60.0)
    assert result.unit.status is VehicleStatus.EN_ROUTE
    assert result.unit.incident is case
    assert result.unit.route is result.route
    assert case.status is IncidentStatus.DISPATCHED
    assert m.queue_length() == 0


def test_dispatch_follows_the_policy() -> None:
    m = manager()
    for case in (incident(1, severity=2), incident(2, severity=5), incident(3, severity=4)):
        m.report(case)
    result = m.dispatch_next()
    assert result is not None
    assert result.incident.id == 2


def test_no_free_unit_puts_the_incident_back() -> None:
    m = manager(policy=FCFSPolicy())
    m.report(incident(1))
    m.report(incident(2))
    m.report(incident(3))
    m.dispatch_next()  # incident 1 takes the only ambulance
    with pytest.raises(NoUnitAvailableError):
        m.dispatch_next()
    assert m.queue_length() == 2
    m.add_unit(Ambulance(unit_id=2, current_node=1, home_station_id=1))
    result = m.dispatch_next()
    assert result is not None
    assert result.incident.id == 2  # it kept its place at the front


def test_unsuitable_unit_is_not_sent() -> None:
    m = manager()
    m.report(incident(1, kind=IncidentType.FIRE))
    with pytest.raises(NoUnitAvailableError):
        m.dispatch_next()
    m.add_unit(FireEngine(unit_id=2, current_node=1, home_station_id=1))
    result = m.dispatch_next()
    assert result is not None
    assert result.unit.unit_id == 2


def test_route_failure_releases_the_unit_and_requeues_the_incident() -> None:
    """Naive picks a unit without routing; the route search afterwards fails."""
    router = FakeRouter()
    router.unreachable.add(5)
    m = manager(router=router, strategy=NaiveStrategy(position=lambda node: (12.9, 77.48)))
    case = incident(7, node=5)
    m.report(case)
    with pytest.raises(RouteNotFoundError):
        m.dispatch_next()
    (unit,) = m.units()
    assert (unit.status, unit.incident) == (VehicleStatus.IDLE, None)
    assert case.status is IncidentStatus.OPEN
    assert m.queue_length() == 1


# ------------------------------------------------------------ units and settings


def test_unit_ids_must_be_unique() -> None:
    m = manager()
    with pytest.raises(ValueError, match="1"):
        m.add_unit(Ambulance(unit_id=1, current_node=1, home_station_id=1))


def test_units_returns_a_copy_of_the_list() -> None:
    m = manager()
    m.units().clear()
    assert len(m.units()) == 1


def test_changing_the_policy_keeps_every_waiting_incident() -> None:
    m = manager(policy=FCFSPolicy())
    for case in (incident(1, severity=1), incident(2, severity=5), incident(3, severity=3)):
        m.report(case)
    m.set_policy(PriorityPolicy())
    assert m.queue_length() == 3
    result = m.dispatch_next()
    assert result is not None
    assert result.incident.id == 2


def test_changing_the_strategy_is_used_for_the_next_dispatch() -> None:
    m = manager()
    m.add_unit(Ambulance(unit_id=2, current_node=2, home_station_id=1))
    positions = {1: (13.5, 78.0), 2: (12.9, 77.48)}  # unit 2 is right at the incident
    m.set_strategy(NaiveStrategy(position=positions.__getitem__))
    m.report(incident(7))
    result = m.dispatch_next()
    assert result is not None
    assert result.unit.unit_id == 2


def test_locks_are_on_by_default() -> None:
    assert manager().locks_enabled
    assert not manager(use_locks=False).locks_enabled


# ------------------------------------------------------------ units_locked (M6)


def test_units_locked_gives_the_units_sorted_by_id_while_holding_the_lock() -> None:
    m = manager()
    m.add_unit(FireEngine(unit_id=0, current_node=1, home_station_id=1))
    with m.units_locked() as units:
        assert [u.unit_id for u in units] == [0, 1]
        assert m._units_lock.locked()  # a real threading.Lock here
    assert not m._units_lock.locked()


def test_units_locked_without_locks_still_gives_the_units() -> None:
    with manager(use_locks=False).units_locked() as units:
        assert [u.unit_id for u in units] == [1]


# ------------------------------------------------------------ manual dispatch (M7)


def test_dispatch_incident_sends_a_unit_to_the_chosen_incident() -> None:
    m = manager()
    m.report(incident(1, severity=5))
    m.report(incident(2, severity=1))
    result = m.dispatch_incident(2)  # not the most urgent one
    assert result.incident.id == 2
    assert result.unit.unit_id == 1
    assert result.incident.status is IncidentStatus.DISPATCHED
    assert m.queue_length() == 1


def test_dispatch_incident_unknown_id_raises_not_found() -> None:
    from core.exceptions import IncidentNotFoundError

    m = manager()
    m.report(incident(1))
    with pytest.raises(IncidentNotFoundError):
        m.dispatch_incident(99)
    assert m.queue_length() == 1


def test_dispatch_incident_without_a_unit_puts_it_back() -> None:
    m = manager()
    m.report(incident(1))
    m.report(incident(2))
    m.dispatch_next()  # the only unit is now busy
    with pytest.raises(NoUnitAvailableError):
        m.dispatch_incident(2)
    assert m.queue_length() == 1


def test_dispatch_incident_without_a_route_releases_the_unit() -> None:
    router = FakeRouter()
    router.unreachable.add(9)
    m = manager(router=router, strategy=NaiveStrategy(lambda node: (12.9, 77.48)))
    m.report(incident(1, node=9))
    with pytest.raises(RouteNotFoundError):
        m.dispatch_incident(1)
    assert m.queue_length() == 1
    assert m.units()[0].status is VehicleStatus.IDLE
