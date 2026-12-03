"""POST /api/v1/auth/login: trade a username and password for a token."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from slowapi import Limiter

from server.auth import authenticate, create_access_token
from server.config import Settings
from server.routes import get_services, limit
from server.schemas import LoginRequest, TokenResponse


def build(limiter: Limiter, settings: Settings) -> APIRouter:
    """Return the auth routes, rate limited strictly (password guessing)."""
    router = APIRouter(tags=["auth"])

    @router.post("/auth/login")
    @limit(limiter, settings.login_rate_limit)
    def login(request: Request, body: LoginRequest) -> TokenResponse:
        """Return a token; the same "invalid credentials" answer for every failure."""
        services = get_services(request)
        user = authenticate(services.repository, body.username, body.password)
        if user is None:
            raise HTTPException(401, "invalid credentials")
        minutes = services.settings.jwt_expire_minutes
        token = create_access_token(
            user.username,
            user.role,
            services.settings.jwt_secret.get_secret_value(),
            minutes,
        )
        return TokenResponse(access_token=token, expires_in=minutes * 60)

    return router
