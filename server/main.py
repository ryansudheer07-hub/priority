"""The FastAPI application: ``create_app(settings)`` builds it, ``main()`` serves it.

Start the server (after migrating and seeding the database):

    python -m server.main

It listens on HOST:PORT from the settings, 127.0.0.1:8000 by default (this
machine only). Set HOST=0.0.0.0 only for the LAN demo.

Request threads: the endpoints are plain ``def`` functions, so FastAPI runs
each request on a worker thread. Many dispatchers can therefore report at the
same time, and the DispatchManager's locks keep them safe.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio
import uvicorn
from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from db.repository import Repository
from db.session import make_engine, make_session_factory
from server import ws
from server.config import Settings
from server.errors import install_error_handlers, internal_error_body
from server.logging_conf import configure_logging, request_id_var
from server.routes import auth, get_services, incidents, kpis, sim, units
from server.runtime import Services, SimulationRuntime
from server.schemas import Health
from sim.road_graph import RoadGraph

logger = logging.getLogger(__name__)

API_PREFIX = "/api/v1"
WS_MAX_MESSAGE_BYTES = 16 * 1024  # largest WebSocket message the server accepts
_LOGGED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
_BODY_METHODS = {"POST", "PUT", "PATCH"}


class RequestContextMiddleware:
    """Request ID, body size limit, timing and the request_log row, for every HTTP request.

    Written as plain ASGI (not BaseHTTPMiddleware) so it can answer 411/413
    before the body is read. Bodies must declare their size (Content-Length);
    the server then never reads more than that.
    """

    def __init__(self, app: ASGIApp, repository: Repository, max_body_bytes: int) -> None:
        """Wrap ``app``."""
        self._app = app
        self._repository = repository
        self._max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one connection event."""
        if scope["type"] != "http":
            await self._app(scope, receive, send)  # WebSockets have their own limits
            return
        request_id = uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status = 500
        started_response = False

        async def send_with_id(message: Message) -> None:
            nonlocal status, started_response
            if message["type"] == "http.response.start":
                status = message["status"]
                started_response = True
                message.setdefault("headers", []).append((b"x-request-id", request_id.encode()))
            await send(message)

        try:
            refusal = self._size_refusal(scope)
            if refusal is not None:
                await self._refuse(send_with_id, *refusal)
            else:
                await self._app(scope, receive, send_with_id)
        except Exception:
            # A bug: full traceback to the log, only the request ID to the client.
            logger.exception("unhandled error")
            if started_response:
                raise  # too late to send a clean 500; the server closes the connection
            await self._send_json(send_with_id, 500, internal_error_body(request_id))
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            await self._log(scope, status, elapsed_ms, request_id)
            request_id_var.reset(token)

    def _size_refusal(self, scope: Scope) -> tuple[int, str] | None:
        """Return (status, message) if the body is too large or its size unknown."""
        if scope["method"] not in _BODY_METHODS:
            return None
        headers = dict(scope["headers"])
        length = headers.get(b"content-length")
        if length is None:
            if b"transfer-encoding" in headers:
                return 411, "Content-Length required"
            return None  # no body at all
        if not length.isdigit() or int(length) > self._max_body_bytes:
            return 413, "request body too large"
        return None

    @classmethod
    async def _refuse(cls, send: Send, status: int, message: str) -> None:
        """Answer with a small JSON error without reading the body."""
        await cls._send_json(send, status, json.dumps({"detail": message}).encode())

    @staticmethod
    async def _send_json(send: Send, status: int, body: bytes) -> None:
        """Send a complete JSON response."""
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def _log(self, scope: Scope, status: int, elapsed_ms: float, request_id: str) -> None:
        """Write one request_log row: no body, headers or tokens; never fails the request."""
        method = scope["method"]
        path = scope["path"][:200]
        client = scope.get("client")
        client_ip = (client[0] if client else "unknown")[:45]
        logger.info("%s %s -> %s in %.1f ms", method, path, status, elapsed_ms)
        if method not in _LOGGED_METHODS:
            return
        try:
            await anyio.to_thread.run_sync(
                self._repository.log_request,
                method,
                path,
                status,
                elapsed_ms,
                client_ip,
                request_id,
            )
        except Exception:
            # The answer was already sent; losing one log row must not hide it.
            logger.exception("could not write the request_log row")


def create_app(
    settings: Settings,
    graph: RoadGraph | None = None,
    repository: Repository | None = None,
) -> FastAPI:
    """Build the application. ``graph`` and ``repository`` may be given by tests."""
    configure_logging(settings.log_path)
    db_engine = None
    if repository is None:
        db_engine = make_engine(settings.database_url.get_secret_value())
        repository = Repository(make_session_factory(db_engine))
    if graph is None:
        from sim.loader import load_road_graph  # imported here: it pulls in osmnx

        graph = load_road_graph()

    broadcaster = ws.LiveBroadcaster(settings.ws_queue_size, settings.ws_max_dropped)
    runtime = SimulationRuntime(graph, repository, settings, broadcaster)
    services = Services(settings, repository, runtime, broadcaster)
    limiter = Limiter(key_func=get_remote_address, storage_uri="memory://")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("server ready (env=%s)", settings.env)
        yield
        runtime.shutdown()  # stop the clock thread before the process ends
        if db_engine is not None:
            db_engine.dispose()

    dev = settings.env == "dev"
    app = FastAPI(
        title="Emergency Dispatch Simulator",
        version="0.1.0",
        lifespan=lifespan,
        debug=False,
        docs_url="/docs" if dev else None,
        redoc_url=None,
        openapi_url="/openapi.json" if dev else None,
    )
    app.state.services = services
    app.state.limiter = limiter
    install_error_handlers(app)

    api = APIRouter(prefix=API_PREFIX)

    @api.get("/health", tags=["health"])
    def health(request: Request) -> Health:
        """Public liveness check: "ok", or "degraded" if the simulation clock crashed."""
        return Health(status="ok" if get_services(request).runtime.health() == "ok" else "degraded")

    api.include_router(auth.build(limiter, settings))
    api.include_router(incidents.build(limiter, settings))
    api.include_router(units.build())
    api.include_router(kpis.build())
    api.include_router(sim.build(limiter, settings))
    api.include_router(ws.router)
    app.include_router(api)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,  # tokens travel in the Authorization header, not cookies
        allow_methods=["GET", "POST", "PUT"],
        allow_headers=["Authorization", "Content-Type"],
    )
    app.add_middleware(
        RequestContextMiddleware,
        repository=repository,
        max_body_bytes=settings.max_body_bytes,
    )
    return app


def main() -> None:
    """Read the settings (refusing unsafe ones) and serve the app."""
    settings = Settings()  # raises a ValidationError naming any unsafe setting
    if settings.host != "127.0.0.1":
        logger.warning("listening on %s: anyone on this network can connect", settings.host)
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        ws_max_size=WS_MAX_MESSAGE_BYTES,
        log_config=None,  # keep our logging setup
        server_header=False,
    )


if __name__ == "__main__":
    main()
