"""Every database read and write of the application goes through this module.

All queries use the SQLAlchemy ORM / expression language, so every value is
sent as a bound parameter and is never pasted into SQL text (no SQL injection).

Thread safety: each method opens its own short-lived session and closes it
before returning. A Repository can therefore be shared by any number of
threads; no session is ever shared.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

import psycopg.errors
from sqlalchemy import column, func, insert, select, table, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from core.incident import Incident, IncidentStatus, IncidentType
from core.users import Role
from core.vehicles import UnitType, VehicleStatus
from db import models

if TYPE_CHECKING:  # only for type hints: db must not need the engine to import
    from sim.engine import DispatchRecord

MAX_PAGE_SIZE = 200

# The view created by db/sql/postgres_objects.sql, described for queries.
_open_incidents_view = table(
    "v_open_incidents",
    column("id"),
    column("run_id"),
    column("incident_type"),
    column("severity"),
    column("node_id"),
    column("lat"),
    column("lon"),
    column("reported_at"),
    column("status"),
    column("unit_call_sign"),
    column("assigned_at"),
)


class AlreadyExistsError(ValueError):
    """A row with the same unique value (such as a username) already exists."""


@dataclass(frozen=True)
class UserRecord:
    """A stored user, including the password hash (never the password)."""

    id: int
    username: str
    password_hash: str
    role: Role
    is_active: bool


@dataclass(frozen=True)
class StationRecord:
    """A stored station."""

    id: int
    name: str
    kind: str
    node_id: int


@dataclass(frozen=True)
class UnitRecord:
    """A stored unit."""

    id: int
    call_sign: str
    unit_type: UnitType
    station_id: int
    status: VehicleStatus
    current_node: int


@dataclass(frozen=True)
class OpenIncidentRow:
    """One row of the v_open_incidents view."""

    id: int
    run_id: int
    type: IncidentType
    severity: int
    node_id: int
    lat: float
    lon: float
    reported_at: float
    status: IncidentStatus
    unit_call_sign: str | None
    assigned_at: float | None


class Repository:
    """Reads and writes rows; knows nothing about HTTP or the simulation."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        """Use ``sessions`` to open one short session per method call."""
        self._sessions = sessions

    # ------------------------------------------------------------ users

    def create_user(self, username: str, password_hash: str, role: Role) -> int:
        """Store a new user and return its id."""
        try:
            with self._sessions.begin() as session:
                user = models.AppUser(
                    username=username, password_hash=password_hash, role=role.value
                )
                session.add(user)
                session.flush()
                return user.id
        except IntegrityError as error:
            if isinstance(error.orig, psycopg.errors.UniqueViolation):
                raise AlreadyExistsError(f"user {username!r} already exists") from error
            raise

    def find_user(self, username: str) -> UserRecord | None:
        """Return the user with this username, or None."""
        with self._sessions() as session:
            row = session.execute(
                select(models.AppUser).where(models.AppUser.username == username)
            ).scalar_one_or_none()
            if row is None:
                return None
            return UserRecord(
                row.id, row.username, row.password_hash, Role(row.role), row.is_active
            )

    # ------------------------------------------------------------ runs

    def create_run(self, seed: int, strategy: str, policy: str, sim_hours: float) -> int:
        """Store the settings of a new simulation run and return its id."""
        with self._sessions.begin() as session:
            run = models.SimRun(seed=seed, strategy=strategy, policy=policy, sim_hours=sim_hours)
            session.add(run)
            session.flush()
            return run.id

    def finish_run(self, run_id: int) -> None:
        """Record the wall-clock time at which a run ended."""
        with self._sessions.begin() as session:
            session.execute(
                update(models.SimRun)
                .where(models.SimRun.id == run_id)
                .values(finished_at=func.now())
            )

    # ------------------------------------------------------------ incidents

    def next_incident_id(self) -> int:
        """Take the next number from the incident id sequence.

        A sequence never gives the same number twice, even to many threads at
        once, so ids can be handed out before the row is written.
        """
        sequence = func.pg_get_serial_sequence(models.Incident.__tablename__, "id")
        with self._sessions.begin() as session:
            return int(session.execute(select(func.nextval(sequence))).scalar_one())

    def save_incident(self, incident: Incident, run_id: int) -> None:
        """Store a new incident of run ``run_id``."""
        type_id = (
            select(models.IncidentType.id)
            .where(models.IncidentType.code == incident.type.value)
            .scalar_subquery()
        )
        with self._sessions.begin() as session:
            session.execute(
                insert(models.Incident).values(
                    id=incident.id,
                    run_id=run_id,
                    incident_type_id=type_id,
                    severity=incident.severity,
                    node_id=incident.node_id,
                    lat=incident.lat,
                    lon=incident.lon,
                    reported_at=incident.reported_at,
                    status=incident.status.value,
                )
            )

    def set_incident_status(self, incident_id: int, status: IncidentStatus) -> None:
        """Change the status of an incident."""
        with self._sessions.begin() as session:
            session.execute(
                update(models.Incident)
                .where(models.Incident.id == incident_id)
                .values(status=status.value)
            )

    def open_incidents(self, limit: int, offset: int) -> list[OpenIncidentRow]:
        """Return a page of unresolved incidents, most urgent first."""
        if not 1 <= limit <= MAX_PAGE_SIZE:
            raise ValueError(f"limit must be between 1 and {MAX_PAGE_SIZE}")
        if offset < 0:
            raise ValueError("offset must not be negative")
        view = _open_incidents_view.c
        query = (
            select(_open_incidents_view)
            .order_by(view.severity.desc(), view.reported_at, view.id)
            .limit(limit)
            .offset(offset)
        )
        with self._sessions() as session:
            return [
                OpenIncidentRow(
                    id=row.id,
                    run_id=row.run_id,
                    type=IncidentType(row.incident_type),
                    severity=row.severity,
                    node_id=row.node_id,
                    lat=row.lat,
                    lon=row.lon,
                    reported_at=row.reported_at,
                    status=IncidentStatus(row.status),
                    unit_call_sign=row.unit_call_sign,
                    assigned_at=row.assigned_at,
                )
                for row in session.execute(query)
            ]

    # ------------------------------------------------------------ stations and units

    def add_station(self, name: str, kind: str, node_id: int, lat: float, lon: float) -> int:
        """Store a station and return its id; an existing name returns the old id."""
        values = {"name": name, "kind": kind, "node_id": node_id, "lat": lat, "lon": lon}
        with self._sessions.begin() as session:
            session.execute(pg_insert(models.Station).values(values).on_conflict_do_nothing())
            return int(
                session.execute(
                    select(models.Station.id).where(models.Station.name == name)
                ).scalar_one()
            )

    def add_unit(
        self, call_sign: str, unit_type: UnitType, station_id: int, current_node: int
    ) -> int:
        """Store a unit and return its id; an existing call sign returns the old id."""
        type_id = (
            select(models.UnitType.id)
            .where(models.UnitType.code == unit_type.value)
            .scalar_subquery()
        )
        values = {
            "call_sign": call_sign,
            "unit_type_id": type_id,
            "station_id": station_id,
            "current_node": current_node,
        }
        with self._sessions.begin() as session:
            session.execute(pg_insert(models.Unit).values(values).on_conflict_do_nothing())
            return int(
                session.execute(
                    select(models.Unit.id).where(models.Unit.call_sign == call_sign)
                ).scalar_one()
            )

    def list_stations(self) -> list[StationRecord]:
        """Return every station, ordered by id."""
        query = select(models.Station).order_by(models.Station.id)
        with self._sessions() as session:
            return [
                StationRecord(row.id, row.name, row.kind, row.node_id)
                for row in session.execute(query).scalars()
            ]

    def list_units(self) -> list[UnitRecord]:
        """Return every unit with its type code (a join), ordered by id."""
        query = (
            select(models.Unit, models.UnitType.code)
            .join(models.UnitType, models.UnitType.id == models.Unit.unit_type_id)
            .order_by(models.Unit.id)
        )
        with self._sessions() as session:
            return [
                UnitRecord(
                    id=unit.id,
                    call_sign=unit.call_sign,
                    unit_type=UnitType(code),
                    station_id=unit.station_id,
                    status=VehicleStatus(unit.status),
                    current_node=unit.current_node,
                )
                for unit, code in session.execute(query)
            ]

    def set_unit_status(self, unit_id: int, status: VehicleStatus, current_node: int) -> None:
        """Store a unit's status and position."""
        with self._sessions.begin() as session:
            session.execute(
                update(models.Unit)
                .where(models.Unit.id == unit_id)
                .values(status=status.value, current_node=current_node)
            )

    # ------------------------------------------------------------ dispatches

    def record_dispatch(
        self, incident_id: int, unit_id: int, assigned_at_s: float, route_time_s: float
    ) -> int:
        """Store a dispatch and return its id.

        The trigger trg_mark_unit_busy marks the unit EN_ROUTE and the incident
        DISPATCHED in the same transaction.
        """
        with self._sessions.begin() as session:
            row = models.Dispatch(
                incident_id=incident_id,
                unit_id=unit_id,
                assigned_at=assigned_at_s,
                route_time_s=route_time_s,
            )
            session.add(row)
            session.flush()
            return row.id

    def mark_arrived(self, dispatch_id: int, at_s: float) -> None:
        """Record when the unit reached the incident."""
        self._set_dispatch_time(dispatch_id, arrived_at=at_s)

    def mark_completed(self, dispatch_id: int, at_s: float) -> None:
        """Record when the unit finished on scene."""
        self._set_dispatch_time(dispatch_id, completed_at=at_s)

    def _set_dispatch_time(self, dispatch_id: int, **values: float) -> None:
        """Update one time column of a dispatch; raise if the dispatch does not exist."""
        with self._sessions.begin() as session:
            row = session.get(models.Dispatch, dispatch_id)
            if row is None:
                raise ValueError(f"no dispatch {dispatch_id}")
            for name, value in values.items():
                setattr(row, name, value)

    def response_times(self, run_id: int) -> list[float]:
        """Return arrival minus report time, in seconds, for each arrived unit of a run."""
        query = (
            select(models.Dispatch.arrived_at - models.Incident.reported_at)
            .join(models.Incident, models.Incident.id == models.Dispatch.incident_id)
            .where(models.Incident.run_id == run_id, models.Dispatch.arrived_at.is_not(None))
            .order_by(models.Incident.reported_at, models.Incident.id)
        )
        with self._sessions() as session:
            # The WHERE clause already drops rows without an arrival time; the
            # check below states that again so the type is a plain float.
            return [float(value) for value in session.execute(query).scalars() if value is not None]

    # ------------------------------------------------------------ request log

    def log_request(
        self,
        method: str,
        endpoint: str,
        status_code: int,
        response_ms: float,
        client_ip: str,
        request_id: str | None,
    ) -> None:
        """Store one handled HTTP request (no body, no headers, no tokens)."""
        with self._sessions.begin() as session:
            session.add(
                models.RequestLog(
                    method=method,
                    endpoint=endpoint,
                    status_code=status_code,
                    response_ms=response_ms,
                    client_ip=client_ip,
                    request_id=request_id,
                )
            )


class RunStore:
    """Saves the incidents of one run; plugs into DispatchManager as its store."""

    def __init__(self, repository: Repository, run_id: int) -> None:
        """Bind the repository to one run."""
        self._repository = repository
        self._run_id = run_id

    def save_incident(self, incident: Incident) -> None:
        """Store ``incident`` as part of this run."""
        self._repository.save_incident(incident, self._run_id)


class RunRecorder:
    """Writes each step of the engine's dispatches to the database.

    Plugs into SimulationEngine as its recorder. Called by the clock thread and
    by request threads (manual dispatch), so the incident -> dispatch id table
    is protected by a lock. The lock is never held during database calls.
    """

    def __init__(self, repository: Repository) -> None:
        """Write through ``repository``."""
        self._repository = repository
        self._dispatch_ids: dict[int, int] = {}  # incident id -> dispatch row id
        self._lock = threading.Lock()

    def dispatched(self, record: DispatchRecord) -> None:
        """Store the dispatch; the trigger marks the unit and incident busy."""
        dispatch_id = self._repository.record_dispatch(
            record.incident_id, record.unit_id, record.assigned_at, record.planned_drive_s
        )
        with self._lock:
            self._dispatch_ids[record.incident_id] = dispatch_id

    def arrived(self, record: DispatchRecord) -> None:
        """Store the arrival time; the unit is now on scene."""
        if record.arrived_at is None:
            raise ValueError(f"incident {record.incident_id} has no arrival time")
        self._repository.mark_arrived(self._dispatch_id(record), record.arrived_at)
        self._repository.set_unit_status(
            record.unit_id, VehicleStatus.ON_SCENE, record.incident_node
        )

    def completed(self, record: DispatchRecord) -> None:
        """Store the completion time; the incident is resolved, the unit returning."""
        if record.completed_at is None:
            raise ValueError(f"incident {record.incident_id} has no completion time")
        self._repository.mark_completed(self._dispatch_id(record), record.completed_at)
        self._repository.set_incident_status(record.incident_id, IncidentStatus.RESOLVED)
        self._repository.set_unit_status(
            record.unit_id, VehicleStatus.RETURNING, record.incident_node
        )
        with self._lock:
            del self._dispatch_ids[record.incident_id]

    def returned_home(self, unit_id: int, node_id: int) -> None:
        """Store that the unit is idle at its station again."""
        self._repository.set_unit_status(unit_id, VehicleStatus.IDLE, node_id)

    def _dispatch_id(self, record: DispatchRecord) -> int:
        """Return the dispatch row id of a recorded dispatch."""
        with self._lock:
            dispatch_id = self._dispatch_ids.get(record.incident_id)
        if dispatch_id is None:
            raise ValueError(f"incident {record.incident_id} has no recorded dispatch")
        return dispatch_id
