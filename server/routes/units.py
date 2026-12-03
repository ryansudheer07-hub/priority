"""GET /api/v1/units: every unit and where it is."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from core.users import Permission, User
from server.routes import get_services, require
from server.schemas import UnitOut


def build() -> APIRouter:
    """Return the unit routes."""
    router = APIRouter(tags=["units"])

    @router.get("/units")
    def list_units(
        request: Request,
        user: Annotated[User, Depends(require(Permission.VIEW_UNITS))],
    ) -> list[UnitOut]:
        """Return every unit, live while a run is going."""
        return [
            UnitOut(
                id=unit.unit_id,
                type=unit.unit_type,
                status=unit.status,
                node_id=unit.node_id,
                lat=unit.lat,
                lon=unit.lon,
                incident_id=unit.incident_id,
            )
            for unit in get_services(request).runtime.units()
        ]

    return router
