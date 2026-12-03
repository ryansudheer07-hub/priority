"""REST route modules, one per resource (incidents, units, sim, auth, kpis).

This file holds what every route module shares: the role check, the rate
limit decorator and access to the app's services.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, TypeVar

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from slowapi import Limiter

from core.users import Permission, User
from server.auth import InvalidTokenError, decode_access_token, user_for
from server.runtime import Services

F = TypeVar("F", bound=Callable[..., Any])

_bearer = HTTPBearer(auto_error=False)


def get_services(request: Request) -> Services:
    """Return the services stored on the app by ``create_app``."""
    services: Services = request.app.state.services
    return services


def require(permission: Permission) -> Callable[..., User]:
    """Return a dependency that admits only users holding ``permission``.

    No or bad token -> 401. Valid token but wrong role -> 403 (AuthorizationError,
    mapped in server/errors.py).
    """

    def check(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    ) -> User:
        if credentials is None:
            raise HTTPException(401, "not authenticated", headers={"WWW-Authenticate": "Bearer"})
        secret = get_services(request).settings.jwt_secret.get_secret_value()
        try:
            claims = decode_access_token(credentials.credentials, secret)
        except InvalidTokenError as error:
            raise HTTPException(
                401, "invalid or expired token", headers={"WWW-Authenticate": "Bearer"}
            ) from error
        user = user_for(claims)
        user.require(permission)
        return user

    return check


def limit(limiter: Limiter, rate: str) -> Callable[[F], F]:
    """Return slowapi's per-IP rate limit decorator with a proper type.

    slowapi ships no type hints; this wrapper keeps mypy --strict precise.
    The decorated endpoint must take a ``request: Request`` parameter.
    """
    decorator: Callable[[F], F] = limiter.limit(rate)
    return decorator
