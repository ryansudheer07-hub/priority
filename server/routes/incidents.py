"""Incidents: report, list the open ones, and dispatch one by hand."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from slowapi import Limiter

from core.users import Permission, User
from db.repository import MAX_PAGE_SIZE
from server.config import Settings
from server.routes import get_services, limit, require
from server.schemas import (
    DispatchResult,
    IncidentCreate,
    IncidentCreated,
    IncidentPage,
    IncidentRow,
)

MAX_ID = 2**63 - 1  # largest BIGINT


def build(limiter: Limiter, settings: Settings) -> APIRouter:
    """Return the incident routes."""
    router = APIRouter(tags=["incidents"])

    @router.post("/incidents", status_code=201)
    @limit(limiter, settings.write_rate_limit)
    def report_incident(
        request: Request,
        body: IncidentCreate,
        user: Annotated[User, Depends(require(Permission.REPORT_INCIDENT))],
    ) -> IncidentCreated:
        """Report an incident; it is queued and dispatched at the next tick."""
        services = get_services(request)
        if not services.settings.in_map_area(body.lat, body.lon):
            raise HTTPException(422, "location is outside the map area")
        incident = services.runtime.report(body.type, body.severity, body.lat, body.lon)
        return IncidentCreated(
            id=incident.id,
            type=incident.type,
            severity=incident.severity,
            node_id=incident.node_id,
            lat=incident.lat,
            lon=incident.lon,
            reported_at=incident.reported_at,
            status=incident.status,
        )

    @router.get("/incidents")
    def list_incidents(
        request: Request,
        user: Annotated[User, Depends(require(Permission.VIEW_INCIDENTS))],
        status: Literal["open"] = "open",
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = 50,
        offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    ) -> IncidentPage:
        """Return a page of open incidents, most urgent first."""
        rows = get_services(request).repository.open_incidents(limit, offset)
        items = [
            IncidentRow(
                id=row.id,
                run_id=row.run_id,
                type=row.type,
                severity=row.severity,
                node_id=row.node_id,
                lat=row.lat,
                lon=row.lon,
                reported_at=row.reported_at,
                status=row.status,
                unit_call_sign=row.unit_call_sign,
                assigned_at=row.assigned_at,
            )
            for row in rows
        ]
        return IncidentPage(items=items, limit=limit, offset=offset)

    @router.post("/dispatch/{incident_id}")
    @limit(limiter, settings.write_rate_limit)
    def dispatch_incident(
        request: Request,
        incident_id: Annotated[int, Path(gt=0, le=MAX_ID)],
        user: Annotated[User, Depends(require(Permission.MANUAL_DISPATCH))],
    ) -> DispatchResult:
        """Send a unit to one waiting incident now."""
        record = get_services(request).runtime.dispatch(incident_id)
        return DispatchResult(
            incident_id=record.incident_id,
            unit_id=record.unit_id,
            assigned_at=record.assigned_at,
            planned_drive_s=record.planned_drive_s,
        )

    return router
