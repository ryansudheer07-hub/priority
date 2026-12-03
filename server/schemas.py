"""Request and response bodies of the REST API (Pydantic v2).

Every request model forbids unknown fields and bounds every value, so bad
input is refused with 422 before any of our code runs.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from core.incident import MAX_SEVERITY, MIN_SEVERITY, IncidentStatus, IncidentType
from core.vehicles import UnitType, VehicleStatus
from server.config import PolicyName, StrategyName


class _Request(BaseModel):
    """Base of every request body: unknown fields are an error."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- auth


class LoginRequest(_Request):
    """Username and password."""

    username: StrictStr = Field(min_length=1, max_length=64)
    password: StrictStr = Field(min_length=1, max_length=128)


class TokenResponse(BaseModel):
    """A bearer token and its lifetime in seconds."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - OAuth2 token type name, not a secret
    expires_in: int


# ---------------------------------------------------------------- incidents


class IncidentCreate(_Request):
    """A new incident. The server checks that the point lies inside the map area."""

    type: IncidentType
    severity: StrictInt = Field(ge=MIN_SEVERITY, le=MAX_SEVERITY)
    lat: float = Field(ge=-90.0, le=90.0, allow_inf_nan=False)
    lon: float = Field(ge=-180.0, le=180.0, allow_inf_nan=False)


class IncidentCreated(BaseModel):
    """The stored incident."""

    id: int
    type: IncidentType
    severity: int
    node_id: int
    lat: float
    lon: float
    reported_at: float
    status: IncidentStatus


class IncidentRow(BaseModel):
    """One open incident with its unit, if one was sent."""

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


class IncidentPage(BaseModel):
    """A page of open incidents, most urgent first."""

    items: list[IncidentRow]
    limit: int
    offset: int


class DispatchResult(BaseModel):
    """A unit sent to an incident."""

    incident_id: int
    unit_id: int
    assigned_at: float
    planned_drive_s: float


# ---------------------------------------------------------------- units and KPIs


class UnitOut(BaseModel):
    """One unit and where it is."""

    id: int
    type: UnitType
    status: VehicleStatus
    node_id: int
    lat: float
    lon: float
    incident_id: int | None


class ResponseTimes(BaseModel):
    """Response time statistics in seconds (null when nothing has arrived yet)."""

    count: int
    mean_s: float | None
    median_s: float | None
    p90_s: float | None


class KpiOut(BaseModel):
    """Key numbers of the current or last run."""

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
    response_times: ResponseTimes


# ---------------------------------------------------------------- simulation control


class StrategyUpdate(_Request):
    """Which dispatch strategy to use."""

    strategy: StrategyName


class PolicyUpdate(_Request):
    """Which scheduling policy to use."""

    policy: PolicyName


class SimStatusOut(BaseModel):
    """What the simulation is doing now."""

    state: str
    run_id: int | None
    now_s: float
    strategy: str
    policy: str


class JamRequest(_Request):
    """Slow one road down for a while."""

    factor: float = Field(ge=1.0, le=10.0, allow_inf_nan=False)
    duration_minutes: float = Field(gt=0.0, le=240.0, allow_inf_nan=False)


class Health(BaseModel):
    """Liveness: "ok", or "degraded" if the simulation clock crashed."""

    status: Literal["ok", "degraded"]
