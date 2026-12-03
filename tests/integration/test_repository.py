"""Tests for db/repository.py against a real PostgreSQL database."""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from core.incident import Incident, IncidentStatus, IncidentType
from core.manager import DispatchManager
from core.scheduling import FCFSPolicy
from core.strategies import SmartStrategy
from core.users import Role
from core.vehicles import UnitType, VehicleStatus
from db import models
from db.repository import AlreadyExistsError, Repository, RunStore

pytestmark = pytest.mark.postgres


def make_incident(repo: Repository, **changes: Any) -> Incident:
    fields: dict[str, Any] = {
        "id": repo.next_incident_id(),
        "type": IncidentType.MEDICAL,
        "severity": 3,
        "node_id": 11,
        "lat": 12.91,
        "lon": 77.48,
        "reported_at": 60.0,
    }
    fields.update(changes)
    return Incident(**fields)


def station_and_unit(repo: Repository) -> tuple[int, int]:
    station = repo.add_station("Hospital A", "HOSPITAL", node_id=1, lat=12.9, lon=77.48)
    unit = repo.add_unit("AMB-1", UnitType.AMBULANCE, station, current_node=1)
    return station, unit


# ------------------------------------------------------------ users


def test_user_round_trip(repo: Repository) -> None:
    user_id = repo.create_user("asha", "$argon2id$fake", Role.DISPATCHER)
    found = repo.find_user("asha")
    assert found is not None
    assert (found.id, found.username, found.password_hash, found.role, found.is_active) == (
        user_id,
        "asha",
        "$argon2id$fake",
        Role.DISPATCHER,
        True,
    )
    assert repo.find_user("nobody") is None


def test_duplicate_username_raises_a_clear_error(repo: Repository) -> None:
    repo.create_user("asha", "$argon2id$fake", Role.DISPATCHER)
    with pytest.raises(AlreadyExistsError, match="asha"):
        repo.create_user("asha", "$argon2id$other", Role.ADMIN)


def test_lookup_with_sql_in_the_username_is_just_text(repo: Repository) -> None:
    """Bound parameters: the input is compared as text, never run as SQL."""
    repo.create_user("asha", "$argon2id$fake", Role.DISPATCHER)
    assert repo.find_user("asha' OR '1'='1") is None
    assert repo.find_user("x'; DROP TABLE app_user; --") is None
    assert repo.find_user("asha") is not None


# ------------------------------------------------------------ incidents


def test_incident_ids_come_from_the_database_and_never_repeat(repo: Repository) -> None:
    seen: list[int] = []
    lock = threading.Lock()

    def take(count: int) -> None:
        for _ in range(count):
            new_id = repo.next_incident_id()
            with lock:
                seen.append(new_id)

    threads = [threading.Thread(target=take, args=(25,)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(seen) == 200
    assert len(set(seen)) == 200


def test_saved_incident_appears_in_the_open_incidents_view(repo: Repository) -> None:
    run = repo.create_run(seed=42, strategy="SMART", policy="FCFS", sim_hours=24.0)
    incident = make_incident(repo, severity=4)
    repo.save_incident(incident, run)
    (row,) = repo.open_incidents(limit=10, offset=0)
    assert (row.id, row.run_id, row.type, row.severity, row.status, row.unit_call_sign) == (
        incident.id,
        run,
        IncidentType.MEDICAL,
        4,
        IncidentStatus.OPEN,
        None,
    )


def test_open_incidents_are_most_urgent_first_and_paginated(repo: Repository) -> None:
    run = repo.create_run(seed=42, strategy="SMART", policy="FCFS", sim_hours=24.0)
    for severity, time_s in [(2, 10.0), (5, 30.0), (5, 20.0), (1, 5.0)]:
        repo.save_incident(make_incident(repo, severity=severity, reported_at=time_s), run)
    order = [(r.severity, r.reported_at) for r in repo.open_incidents(limit=200, offset=0)]
    assert order == [(5, 20.0), (5, 30.0), (2, 10.0), (1, 5.0)]
    page = [(r.severity, r.reported_at) for r in repo.open_incidents(limit=2, offset=1)]
    assert page == [(5, 30.0), (2, 10.0)]


@pytest.mark.parametrize(("limit", "offset"), [(0, 0), (201, 0), (10, -1)])
def test_pagination_limits_are_enforced(repo: Repository, limit: int, offset: int) -> None:
    with pytest.raises(ValueError, match="limit|offset"):
        repo.open_incidents(limit=limit, offset=offset)


def test_resolved_incidents_leave_the_view(repo: Repository) -> None:
    run = repo.create_run(seed=42, strategy="SMART", policy="FCFS", sim_hours=24.0)
    incident = make_incident(repo)
    repo.save_incident(incident, run)
    repo.set_incident_status(incident.id, IncidentStatus.RESOLVED)
    assert repo.open_incidents(limit=10, offset=0) == []


def test_manager_saves_reports_through_a_run_store(repo: Repository) -> None:
    """End to end: DispatchManager.report() writes the incident to PostgreSQL."""
    run = repo.create_run(seed=1, strategy="SMART", policy="FCFS", sim_hours=1.0)

    def no_router(src: int, dst: int, traffic: Any) -> Any:
        raise AssertionError("not needed")

    manager = DispatchManager(FCFSPolicy(), SmartStrategy(), no_router, store=RunStore(repo, run))
    incident = make_incident(repo)
    manager.report(incident)
    assert [r.id for r in repo.open_incidents(limit=10, offset=0)] == [incident.id]


# ------------------------------------------------------------ units and dispatch


def test_list_units(repo: Repository) -> None:
    station, unit = station_and_unit(repo)
    (record,) = repo.list_units()
    assert (record.id, record.call_sign, record.unit_type, record.station_id) == (
        unit,
        "AMB-1",
        UnitType.AMBULANCE,
        station,
    )
    assert (record.status, record.current_node) == (VehicleStatus.IDLE, 1)


def test_adding_the_same_station_or_unit_twice_returns_the_same_id(repo: Repository) -> None:
    station, unit = station_and_unit(repo)
    assert repo.add_station("Hospital A", "HOSPITAL", node_id=1, lat=12.9, lon=77.48) == station
    assert repo.add_unit("AMB-1", UnitType.AMBULANCE, station, current_node=1) == unit
    assert len(repo.list_units()) == 1


def test_dispatch_life_cycle_and_response_time(repo: Repository) -> None:
    _, unit = station_and_unit(repo)
    run = repo.create_run(seed=42, strategy="SMART", policy="FCFS", sim_hours=24.0)
    incident = make_incident(repo, reported_at=60.0)
    repo.save_incident(incident, run)

    dispatch = repo.record_dispatch(incident.id, unit, assigned_at_s=75.0, route_time_s=200.0)
    assert repo.list_units()[0].status is VehicleStatus.EN_ROUTE  # set by the trigger
    (row,) = repo.open_incidents(limit=10, offset=0)
    assert (row.status, row.unit_call_sign) == (IncidentStatus.DISPATCHED, "AMB-1")

    repo.mark_arrived(dispatch, at_s=260.0)
    repo.mark_completed(dispatch, at_s=1460.0)
    assert repo.response_times(run) == [200.0]  # arrived 260 - reported 60


def test_response_times_skip_units_that_have_not_arrived(repo: Repository) -> None:
    _, unit = station_and_unit(repo)
    run = repo.create_run(seed=42, strategy="SMART", policy="FCFS", sim_hours=24.0)
    incident = make_incident(repo)
    repo.save_incident(incident, run)
    repo.record_dispatch(incident.id, unit, assigned_at_s=75.0, route_time_s=200.0)
    assert repo.response_times(run) == []


def test_set_unit_status(repo: Repository) -> None:
    _, unit = station_and_unit(repo)
    repo.set_unit_status(unit, VehicleStatus.RETURNING, current_node=7)
    record = repo.list_units()[0]
    assert (record.status, record.current_node) == (VehicleStatus.RETURNING, 7)


def test_finish_run(repo: Repository, sessions: sessionmaker[Session]) -> None:
    run = repo.create_run(seed=42, strategy="NAIVE", policy="PRIORITY_AGEING", sim_hours=2.5)
    repo.finish_run(run)
    with sessions() as session:
        row = session.get(models.SimRun, run)
        assert row is not None
        assert row.finished_at is not None
        assert row.finished_at >= row.started_at


# ------------------------------------------------------------ request log


def test_request_is_logged(repo: Repository, sessions: sessionmaker[Session]) -> None:
    repo.log_request(
        method="POST",
        endpoint="/api/v1/incidents",
        status_code=201,
        response_ms=12.5,
        client_ip="192.168.1.20",
        request_id="7f1c2a9e-0000-4000-8000-000000000001",
    )
    with sessions() as session:
        row = session.execute(select(models.RequestLog)).scalar_one()
        assert (row.method, row.endpoint, row.status_code, row.client_ip) == (
            "POST",
            "/api/v1/incidents",
            201,
            "192.168.1.20",
        )
        assert session.execute(select(func.count()).select_from(models.RequestLog)).scalar() == 1


# ------------------------------------------------------------ errors


def test_updating_a_missing_dispatch_raises(repo: Repository) -> None:
    with pytest.raises(ValueError, match="no dispatch 999"):
        repo.mark_arrived(999, at_s=10.0)


def test_other_database_errors_are_not_hidden(repo: Repository) -> None:
    """A too-short username breaks a CHECK rule: that is not 'already exists'."""
    with pytest.raises(IntegrityError) as caught:
        repo.create_user("ab", "$argon2id$fake", Role.DISPATCHER)
    assert not isinstance(caught.value, AlreadyExistsError)


def test_saved_incident_keeps_its_status(repo: Repository) -> None:
    run = repo.create_run(seed=42, strategy="SMART", policy="FCFS", sim_hours=24.0)
    incident = make_incident(repo)
    incident.status = IncidentStatus.RESOLVED
    repo.save_incident(incident, run)
    assert repo.open_incidents(limit=10, offset=0) == []


# ------------------------------------------------------------ stations and run recorder (M7)


def test_list_stations(repo: Repository) -> None:
    from db.repository import StationRecord

    station, _ = station_and_unit(repo)
    assert repo.list_stations() == [StationRecord(station, "Hospital A", "HOSPITAL", 1)]


def test_run_recorder_writes_every_step_of_a_dispatch(repo: Repository) -> None:
    from db.repository import RunRecorder
    from sim.engine import DispatchRecord

    _, unit = station_and_unit(repo)
    run = repo.create_run(seed=1, strategy="SMART", policy="FCFS", sim_hours=1.0)
    case = make_incident(repo, node_id=11, reported_at=60.0)
    repo.save_incident(case, run)
    record = DispatchRecord(
        incident_id=case.id,
        incident_type=case.type,
        severity=case.severity,
        unit_id=unit,
        incident_node=11,
        reported_at=60.0,
        assigned_at=75.0,
        planned_drive_s=100.0,
    )
    recorder = RunRecorder(repo)

    recorder.dispatched(record)  # the trigger marks unit and incident busy
    assert repo.list_units()[0].status is VehicleStatus.EN_ROUTE
    assert repo.open_incidents(10, 0)[0].status is IncidentStatus.DISPATCHED

    recorder.arrived(replace(record, arrived_at=175.0))
    (unit_row,) = repo.list_units()
    assert (unit_row.status, unit_row.current_node) == (VehicleStatus.ON_SCENE, 11)
    assert repo.response_times(run) == [115.0]

    recorder.completed(replace(record, arrived_at=175.0, completed_at=900.0))
    assert repo.list_units()[0].status is VehicleStatus.RETURNING
    assert repo.open_incidents(10, 0) == []  # resolved

    recorder.returned_home(unit, node_id=1)
    (unit_row,) = repo.list_units()
    assert (unit_row.status, unit_row.current_node) == (VehicleStatus.IDLE, 1)


def test_run_recorder_refuses_an_unknown_dispatch(repo: Repository) -> None:
    from db.repository import RunRecorder
    from sim.engine import DispatchRecord

    record = DispatchRecord(1, IncidentType.FIRE, 3, 1, 1, 0.0, 0.0, 1.0, arrived_at=5.0)
    with pytest.raises(ValueError, match="incident 1"):
        RunRecorder(repo).arrived(record)
