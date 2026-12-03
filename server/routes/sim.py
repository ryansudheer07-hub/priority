"""Simulation and road control (admin only).

PUT /sim/strategy, PUT /sim/policy, POST /sim/start|pause|resume|stop and
POST /roads/{edge_id}/close|reopen|jam. A road id is "u-v-key", for example
"123-456-0" (the two junctions and which parallel road).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request
from slowapi import Limiter

from core.users import Permission, User
from server.config import Settings
from server.routes import get_services, limit, require
from server.runtime import SimStatus
from server.schemas import JamRequest, PolicyUpdate, SimStatusOut, StrategyUpdate

EDGE_ID_PATTERN = r"^\d{1,19}-\d{1,19}-\d{1,4}$"

EdgeId = Annotated[str, Path(pattern=EDGE_ID_PATTERN, max_length=50)]

# Defined at module level on purpose: with "from __future__ import annotations"
# FastAPI reads these hints as text and can only resolve module-level names.
RulesUser = Annotated[User, Depends(require(Permission.CHANGE_DISPATCH_RULES))]
ControlUser = Annotated[User, Depends(require(Permission.CONTROL_SIMULATION))]
RoadsUser = Annotated[User, Depends(require(Permission.CONTROL_ROADS))]


def _out(status: SimStatus) -> SimStatusOut:
    """Convert a runtime status to the response model."""
    return SimStatusOut(
        state=status.state,
        run_id=status.run_id,
        now_s=status.now_s,
        strategy=status.strategy,
        policy=status.policy,
    )


def _road(edge_id: str) -> tuple[int, int, int]:
    """Split a validated "u-v-key" road id into numbers."""
    u, v, key = (int(part) for part in edge_id.split("-"))
    return u, v, key


def build(limiter: Limiter, settings: Settings) -> APIRouter:
    """Return the simulation and road control routes."""
    router = APIRouter(tags=["simulation"])
    write_limit = limit(limiter, settings.write_rate_limit)

    @router.put("/sim/strategy")
    @write_limit
    def set_strategy(request: Request, body: StrategyUpdate, user: RulesUser) -> SimStatusOut:
        """Choose the dispatch strategy."""
        return _out(get_services(request).runtime.set_strategy(body.strategy))

    @router.put("/sim/policy")
    @write_limit
    def set_policy(request: Request, body: PolicyUpdate, user: RulesUser) -> SimStatusOut:
        """Choose the scheduling policy."""
        return _out(get_services(request).runtime.set_policy(body.policy))

    @router.post("/sim/start")
    @write_limit
    def start(request: Request, user: ControlUser) -> SimStatusOut:
        """Start a new run."""
        return _out(get_services(request).runtime.start())

    @router.post("/sim/pause")
    @write_limit
    def pause(request: Request, user: ControlUser) -> SimStatusOut:
        """Pause the running simulation."""
        return _out(get_services(request).runtime.pause())

    @router.post("/sim/resume")
    @write_limit
    def resume(request: Request, user: ControlUser) -> SimStatusOut:
        """Continue a paused simulation."""
        return _out(get_services(request).runtime.resume())

    @router.post("/sim/stop")
    @write_limit
    def stop(request: Request, user: ControlUser) -> SimStatusOut:
        """Stop the current run for good."""
        return _out(get_services(request).runtime.stop())

    @router.post("/roads/{edge_id}/close", status_code=204)
    @write_limit
    def close_road(request: Request, edge_id: EdgeId, user: RoadsUser) -> None:
        """Close a road until it is reopened."""
        get_services(request).runtime.close_road(*_road(edge_id))

    @router.post("/roads/{edge_id}/reopen", status_code=204)
    @write_limit
    def reopen_road(request: Request, edge_id: EdgeId, user: RoadsUser) -> None:
        """Reopen a closed road."""
        get_services(request).runtime.reopen_road(*_road(edge_id))

    @router.post("/roads/{edge_id}/jam", status_code=204)
    @write_limit
    def jam_road(request: Request, edge_id: EdgeId, body: JamRequest, user: RoadsUser) -> None:
        """Slow a road down for a while (needs a running simulation)."""
        get_services(request).runtime.jam_road(
            *_road(edge_id), body.factor, body.duration_minutes * 60.0
        )

    return router
