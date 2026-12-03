"""Turn exceptions into HTTP responses without leaking internals.

Expected problems (our DispatchError family) get a clear status and message.
Anything else is a bug: the full traceback goes to the server log, and the
client only gets "internal server error" plus the request ID to quote.
"""

from __future__ import annotations

import json

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from core.exceptions import (
    AuthorizationError,
    DispatchError,
    IncidentNotFoundError,
    InvalidIncidentError,
    InvalidStateTransitionError,
    NoUnitAvailableError,
    RouteNotFoundError,
    UnitAlreadyAssignedError,
)
from server.runtime import RoadNotFoundError, SimulationStateError

# Most specific first: the first matching class decides the status code.
STATUS_FOR_ERROR: list[tuple[type[DispatchError], int]] = [
    (AuthorizationError, 403),
    (IncidentNotFoundError, 404),
    (RoadNotFoundError, 404),
    (InvalidIncidentError, 422),
    (NoUnitAvailableError, 409),
    (UnitAlreadyAssignedError, 409),
    (RouteNotFoundError, 409),
    (InvalidStateTransitionError, 409),
    (SimulationStateError, 409),
]


def status_for(error: DispatchError) -> int:
    """Return the HTTP status for an expected error (400 if not listed)."""
    for error_class, status in STATUS_FOR_ERROR:
        if isinstance(error, error_class):
            return status
    return 400


async def _dispatch_error(request: Request, error: Exception) -> JSONResponse:
    """Answer an expected business error with its status and message."""
    if not isinstance(error, DispatchError):  # pragma: no cover - registered for DispatchError only
        raise error
    return JSONResponse({"detail": str(error)}, status_code=status_for(error))


async def _validation_error(request: Request, error: Exception) -> JSONResponse:
    """Answer bad input with 422, listing where and why, but never echoing the input."""
    if not isinstance(error, RequestValidationError):  # pragma: no cover - see registration
        raise error
    problems = [
        {"loc": list(problem.get("loc", ())), "msg": problem.get("msg", "invalid")}
        for problem in error.errors()
    ]
    return JSONResponse({"detail": problems}, status_code=422)


async def _too_many_requests(request: Request, error: Exception) -> Response:
    """Answer 429 when a client goes over its rate limit (slowapi's own answer)."""
    if not isinstance(error, RateLimitExceeded):  # pragma: no cover - see registration
        raise error
    return _rate_limit_exceeded_handler(request, error)


def internal_error_body(request_id: str) -> bytes:
    """Return the JSON body of a 500: no detail, only the request ID to quote.

    RequestContextMiddleware sends it. It cannot be an exception handler:
    Starlette runs those outside every middleware, where the request ID is gone.
    """
    return json.dumps({"detail": "internal server error", "request_id": request_id}).encode()


def install_error_handlers(app: FastAPI) -> None:
    """Register the handlers above on ``app``."""
    app.add_exception_handler(RateLimitExceeded, _too_many_requests)
    app.add_exception_handler(DispatchError, _dispatch_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
