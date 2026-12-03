"""GET /api/v1/kpis: key numbers of the current or last run."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from core.users import Permission, User
from server.routes import get_services, require
from server.schemas import KpiOut, ResponseTimes


def build() -> APIRouter:
    """Return the KPI routes."""
    router = APIRouter(tags=["kpis"])

    @router.get("/kpis")
    def kpis(
        request: Request,
        user: Annotated[User, Depends(require(Permission.VIEW_KPIS))],
    ) -> KpiOut:
        """Return counts, unit use and response-time statistics."""
        k = get_services(request).runtime.kpis()
        return KpiOut(
            run_id=k.run_id,
            now_s=k.now_s,
            reported=k.reported,
            dispatched=k.dispatched,
            arrived=k.arrived,
            completed=k.completed,
            waiting=k.waiting,
            units_busy=k.units_busy,
            units_idle=k.units_idle,
            reroutes=k.reroutes,
            response_times=ResponseTimes(
                count=k.response.count,
                mean_s=k.response.mean,
                median_s=k.response.median,
                p90_s=k.response.p90,
            ),
        )

    return router
