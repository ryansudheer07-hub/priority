"""End-to-end tests of the REST API and WebSocket (FastAPI TestClient + PostgreSQL)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker
from starlette.websockets import WebSocketDisconnect

import server.ws
from core.users import Role
from db import models
from db.repository import Repository
from db.seed import seed_database
from server.auth import hash_password
from server.config import Settings
from server.main import create_app
from sim.road_graph import RoadGraph
from tests.fixtures.graphs import random_city

pytestmark = pytest.mark.postgres

GUESS = "my-secret-guess"  # pragma: allowlist secret (test only: must never be echoed)
ADMIN_PASSWORD = "Kengeri-Dispatch-2026!"  # pragma: allowlist secret (test only)
DISPATCHER_PASSWORD = "Control-Room-2026?"  # pragma: allowlist secret (test only)
JWT_SECRET = "j" * 48  # pragma: allowlist secret (test only)
INSIDE = {"lat": 12.91, "lon": 77.48}  # inside the default Kengeri map area
API = "/api/v1"


def make_settings(database_url: str, **changes: Any) -> Settings:
    values: dict[str, Any] = {
        "database_url": database_url,
        "jwt_secret": JWT_SECRET,
        "env": "test",
        "log_file": "test-server.log",
        "real_tick_s": 0.002,
        "login_rate_limit": "1000/minute",
        "write_rate_limit": "1000/minute",
    }
    values.update(changes)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]  # pydantic-settings init kwarg


@pytest.fixture
def graph() -> RoadGraph:
    return random_city().to_road_graph()


@pytest.fixture
def make_client(
    repo: Repository, graph: RoadGraph, database_url: str
) -> Iterator[Callable[..., TestClient]]:
    seed_database(repo, graph, ADMIN_PASSWORD)
    repo.create_user("dispatcher1", hash_password(DISPATCHER_PASSWORD), Role.DISPATCHER)
    clients: list[TestClient] = []

    def make(**changes: Any) -> TestClient:
        app = create_app(make_settings(database_url, **changes), graph=graph, repository=repo)
        client = TestClient(app)
        client.__enter__()  # runs the app's start-up and, at the end, its shut-down
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client: Callable[..., TestClient]) -> TestClient:
    return make_client()


def login(client: TestClient, username: str, password: str) -> str:
    response = client.post(f"{API}/auth/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    token: str = response.json()["access_token"]
    return token


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def admin(client: TestClient) -> dict[str, str]:
    return bearer(login(client, "admin", ADMIN_PASSWORD))


@pytest.fixture
def dispatcher(client: TestClient) -> dict[str, str]:
    return bearer(login(client, "dispatcher1", DISPATCHER_PASSWORD))


# (method, path, json body) of every protected route
DISPATCHER_ROUTES: list[tuple[str, str, dict[str, Any] | None]] = [
    ("POST", "/incidents", {"type": "MEDICAL", "severity": 3, **INSIDE}),
    ("GET", "/incidents", None),
    ("GET", "/units", None),
    ("POST", "/dispatch/1", None),
    ("GET", "/kpis", None),
]
ADMIN_ROUTES: list[tuple[str, str, dict[str, Any] | None]] = [
    ("PUT", "/sim/strategy", {"strategy": "naive"}),
    ("PUT", "/sim/policy", {"policy": "fcfs"}),
    ("POST", "/sim/start", None),
    ("POST", "/sim/pause", None),
    ("POST", "/sim/resume", None),
    ("POST", "/sim/stop", None),
    ("POST", "/roads/0-1-0/close", None),
    ("POST", "/roads/0-1-0/reopen", None),
    ("POST", "/roads/0-1-0/jam", {"factor": 3.0, "duration_minutes": 10}),
]


def call(
    client: TestClient,
    route: tuple[str, str, dict[str, Any] | None],
    headers: dict[str, str] | None = None,
) -> Any:
    method, path, body = route
    return client.request(method, API + path, json=body, headers=headers or {})


# ------------------------------------------------------------ public routes and auth


def test_health_is_public_and_says_only_ok(client: TestClient) -> None:
    response = client.get(f"{API}/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-request-id"]


def test_health_reports_a_crashed_clock(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = client.app.state.services.runtime  # type: ignore[attr-defined]  # Starlette app
    monkeypatch.setattr(runtime, "health", lambda: "degraded")
    assert client.get(f"{API}/health").json() == {"status": "degraded"}


@pytest.mark.parametrize("route", DISPATCHER_ROUTES + ADMIN_ROUTES)
def test_every_protected_route_needs_a_token(
    client: TestClient, route: tuple[str, str, dict[str, Any] | None]
) -> None:
    assert call(client, route).status_code == 401
    assert call(client, route, {"Authorization": "Bearer not-a-token"}).status_code == 401


@pytest.mark.parametrize("route", ADMIN_ROUTES)
def test_admin_routes_refuse_dispatchers(
    client: TestClient,
    dispatcher: dict[str, str],
    route: tuple[str, str, dict[str, Any] | None],
) -> None:
    response = call(client, route, dispatcher)
    assert response.status_code == 403
    assert "DISPATCHER" in response.json()["detail"]


@pytest.mark.parametrize("route", DISPATCHER_ROUTES)
def test_dispatcher_routes_admit_dispatchers_and_admins(
    client: TestClient,
    dispatcher: dict[str, str],
    admin: dict[str, str],
    route: tuple[str, str, dict[str, Any] | None],
) -> None:
    for headers in (dispatcher, admin):
        assert call(client, route, headers).status_code not in (401, 403)


def test_login_gives_the_same_answer_for_every_failure(client: TestClient) -> None:
    wrong_password = client.post(
        f"{API}/auth/login",
        json={"username": "admin", "password": "nope"},  # pragma: allowlist secret
    )
    unknown_user = client.post(f"{API}/auth/login", json={"username": "ghost", "password": "nope"})
    assert wrong_password.status_code == unknown_user.status_code == 401
    assert wrong_password.json() == unknown_user.json() == {"detail": "invalid credentials"}


def test_login_token_lifetime(client: TestClient) -> None:
    response = client.post(
        f"{API}/auth/login", json={"username": "admin", "password": ADMIN_PASSWORD}
    )
    assert response.json()["token_type"] == "bearer"
    assert response.json()["expires_in"] == 30 * 60


def test_login_is_rate_limited(make_client: Callable[..., TestClient]) -> None:
    client = make_client(login_rate_limit="3/minute")
    body = {"username": "admin", "password": "wrong"}  # pragma: allowlist secret (test only)
    codes = [client.post(f"{API}/auth/login", json=body).status_code for _ in range(4)]
    assert codes == [401, 401, 401, 429]


def test_writes_are_rate_limited(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client(write_rate_limit="2/minute")
    headers = bearer(login(client, "admin", ADMIN_PASSWORD))
    codes = [
        client.put(f"{API}/sim/strategy", json={"strategy": "smart"}, headers=headers).status_code
        for _ in range(3)
    ]
    assert codes == [200, 200, 429]


# ------------------------------------------------------------ validation (422)


@pytest.mark.parametrize(
    "body",
    [
        {"type": "MEDICAL", "severity": 6, **INSIDE},  # severity out of range
        {"type": "MEDICAL", "severity": 0, **INSIDE},
        {"type": "MEDICAL", "severity": "3", **INSIDE},  # strings are not numbers
        {"type": "ALIENS", "severity": 3, **INSIDE},  # unknown type
        {"type": "MEDICAL", "severity": 3, **INSIDE, "priority": 1},  # unknown field
        {"type": "MEDICAL", "severity": 3, "lat": 13.5, "lon": 77.48},  # outside the map
        {"type": "MEDICAL", "severity": 3, "lat": 95.0, "lon": 77.48},  # not on Earth
        {"type": "MEDICAL", "severity": 3},  # missing location
    ],
)
def test_bad_incident_reports_are_refused(
    client: TestClient, dispatcher: dict[str, str], body: dict[str, Any]
) -> None:
    assert client.post(f"{API}/incidents", json=body, headers=dispatcher).status_code == 422


@pytest.mark.parametrize("path", ["/dispatch/0", "/dispatch/-4", "/dispatch/abc"])
def test_dispatch_needs_a_positive_integer_id(
    client: TestClient, dispatcher: dict[str, str], path: str
) -> None:
    assert client.post(API + path, headers=dispatcher).status_code == 422


@pytest.mark.parametrize("query", ["limit=0", "limit=201", "offset=-1", "status=closed"])
def test_incident_list_bounds(client: TestClient, dispatcher: dict[str, str], query: str) -> None:
    assert client.get(f"{API}/incidents?{query}", headers=dispatcher).status_code == 422


@pytest.mark.parametrize("edge_id", ["abc", "1-2", "1-2-3-4", "1--2-0"])
def test_road_ids_must_look_like_u_v_key(
    client: TestClient, admin: dict[str, str], edge_id: str
) -> None:
    assert client.post(f"{API}/roads/{edge_id}/close", headers=admin).status_code == 422


def test_validation_errors_never_echo_the_input(client: TestClient) -> None:
    response = client.post(
        f"{API}/auth/login",
        json={"username": "admin", "password": GUESS, "extra": GUESS},
    )
    assert response.status_code == 422
    assert GUESS not in response.text


@pytest.mark.parametrize(
    "body", [{"strategy": "fastest"}, {"policy": "random"}, {"strategy": "smart", "x": 1}]
)
def test_rules_must_be_known_names(
    client: TestClient, admin: dict[str, str], body: dict[str, Any]
) -> None:
    path = "/sim/strategy" if "strategy" in body else "/sim/policy"
    assert client.put(API + path, json=body, headers=admin).status_code == 422


# ------------------------------------------------------------ simulation flow (200 / 409 / 404)


def test_full_flow_report_list_dispatch(
    client: TestClient, admin: dict[str, str], dispatcher: dict[str, str]
) -> None:
    body = {"type": "FIRE", "severity": 5, **INSIDE}
    assert client.post(f"{API}/incidents", json=body, headers=dispatcher).status_code == 409

    assert client.post(f"{API}/sim/start", headers=admin).json()["state"] == "running"
    assert client.post(f"{API}/sim/start", headers=admin).status_code == 409
    assert client.post(f"{API}/sim/pause", headers=admin).json()["state"] == "paused"

    created = client.post(f"{API}/incidents", json=body, headers=dispatcher)
    assert created.status_code == 201
    incident_id = created.json()["id"]
    assert created.json()["status"] == "OPEN"

    page = client.get(f"{API}/incidents?limit=10", headers=dispatcher).json()
    assert [row["id"] for row in page["items"]] == [incident_id]

    sent = client.post(f"{API}/dispatch/{incident_id}", headers=dispatcher)
    assert sent.status_code == 200
    assert sent.json()["incident_id"] == incident_id
    again = client.post(f"{API}/dispatch/{incident_id}", headers=dispatcher)
    assert again.status_code == 404

    units = client.get(f"{API}/units", headers=dispatcher).json()
    assert any(unit["incident_id"] == incident_id for unit in units)

    assert client.post(f"{API}/sim/resume", headers=admin).json()["state"] == "running"
    assert client.post(f"{API}/sim/stop", headers=admin).json()["state"] == "stopped"
    assert client.post(f"{API}/sim/stop", headers=admin).status_code == 409


def test_manual_dispatch_with_no_free_unit_is_a_conflict(
    client: TestClient, admin: dict[str, str], dispatcher: dict[str, str]
) -> None:
    client.post(f"{API}/sim/start", headers=admin)
    client.post(f"{API}/sim/pause", headers=admin)
    ids = [
        client.post(
            f"{API}/incidents", json={"type": "FIRE", "severity": 3, **INSIDE}, headers=dispatcher
        ).json()["id"]
        for _ in range(3)
    ]
    codes = [client.post(f"{API}/dispatch/{i}", headers=dispatcher).status_code for i in ids]
    assert codes == [200, 200, 409]  # only two fire engines


def test_kpis_and_rules(client: TestClient, admin: dict[str, str]) -> None:
    kpis = client.get(f"{API}/kpis", headers=admin).json()
    assert kpis["run_id"] is None and kpis["response_times"]["count"] == 0
    strategy = client.put(f"{API}/sim/strategy", json={"strategy": "naive"}, headers=admin)
    policy = client.put(f"{API}/sim/policy", json={"policy": "fcfs"}, headers=admin)
    assert strategy.json()["strategy"] == "naive"
    assert policy.json()["policy"] == "fcfs"


def test_roads(client: TestClient, admin: dict[str, str], graph: RoadGraph) -> None:
    u, v, key = graph.edge_ids()[0]
    road = f"{API}/roads/{u}-{v}-{key}"
    assert client.post(f"{road}/close", headers=admin).status_code == 204
    assert client.post(f"{road}/reopen", headers=admin).status_code == 204
    jam = {"factor": 3.0, "duration_minutes": 10}
    assert client.post(f"{road}/jam", json=jam, headers=admin).status_code == 409  # no run
    client.post(f"{API}/sim/start", headers=admin)
    assert client.post(f"{road}/jam", json=jam, headers=admin).status_code == 204
    assert client.post(f"{road}/jam", json={**jam, "factor": 50}, headers=admin).status_code == 422
    assert client.post(f"{API}/roads/999999-1-0/close", headers=admin).status_code == 404


# ------------------------------------------------------------ limits, errors, logging


def test_large_body_is_refused_before_it_is_read(
    client: TestClient, dispatcher: dict[str, str]
) -> None:
    big = {"type": "MEDICAL", "severity": 3, **INSIDE, "pad": "x" * 20_000}
    assert client.post(f"{API}/incidents", json=big, headers=dispatcher).status_code == 413


def test_body_without_a_declared_size_is_refused(
    client: TestClient, dispatcher: dict[str, str]
) -> None:
    def chunks() -> Iterator[bytes]:
        yield b'{"type":"MEDICAL",'
        yield b'"severity":3,"lat":12.91,"lon":77.48}'

    response = client.post(
        f"{API}/incidents",
        content=chunks(),
        headers={**dispatcher, "Content-Type": "application/json"},
    )
    assert response.status_code == 411


def test_unexpected_errors_show_only_a_request_id(
    client: TestClient, admin: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = client.app.state.services.runtime  # type: ignore[attr-defined]  # Starlette app

    def broken() -> None:
        raise RuntimeError("secret internal detail at C:\\path\\file.py")

    monkeypatch.setattr(runtime, "kpis", broken)
    response = client.get(f"{API}/kpis", headers=admin)
    assert response.status_code == 500
    assert response.json() == {
        "detail": "internal server error",
        "request_id": response.headers["x-request-id"],
    }
    assert "secret" not in response.text and "Traceback" not in response.text


def test_every_request_is_logged_without_secrets(
    client: TestClient, sessions: sessionmaker[Session]
) -> None:
    client.post(f"{API}/auth/login", json={"username": "admin", "password": ADMIN_PASSWORD})
    response = client.get(f"{API}/health")
    with sessions() as session:
        rows = session.execute(select(models.RequestLog)).scalars().all()
    by_endpoint = {row.endpoint: row for row in rows}
    login_row = by_endpoint[f"{API}/auth/login"]
    assert (login_row.method, login_row.status_code) == ("POST", 200)
    health_row = by_endpoint[f"{API}/health"]
    assert health_row.request_id == response.headers["x-request-id"]
    assert health_row.client_ip == "testclient"
    assert health_row.response_ms >= 0
    assert all(ADMIN_PASSWORD not in (row.endpoint or "") for row in rows)


def test_swagger_only_in_dev(make_client: Callable[..., TestClient]) -> None:
    assert make_client(env="prod").get("/docs").status_code == 404
    assert make_client(env="prod").get("/openapi.json").status_code == 404
    assert make_client(env="dev").get("/docs").status_code == 200


def test_cors_allows_only_listed_origins(make_client: Callable[..., TestClient]) -> None:
    client = make_client(cors_origins="http://lab-pc:5173")
    preflight = {"Access-Control-Request-Method": "GET"}
    allowed = client.options(f"{API}/units", headers={"Origin": "http://lab-pc:5173", **preflight})
    assert allowed.headers.get("access-control-allow-origin") == "http://lab-pc:5173"
    other = client.options(f"{API}/units", headers={"Origin": "http://evil.example", **preflight})
    assert "access-control-allow-origin" not in other.headers


# ------------------------------------------------------------ WebSocket


def test_live_feed_sends_snapshots_to_an_authenticated_viewer(
    client: TestClient, admin: dict[str, str], dispatcher: dict[str, str]
) -> None:
    token = dispatcher["Authorization"].removeprefix("Bearer ")
    with client.websocket_connect(f"{API}/ws/live") as live:
        live.send_text(json.dumps({"token": token}))
        client.post(f"{API}/sim/start", headers=admin)
        snapshot = json.loads(live.receive_text())
        assert {"tick", "now_s", "queue", "counts", "units"} <= snapshot.keys()
        assert len(snapshot["units"]) == 12


@pytest.mark.parametrize(
    "first_message",
    ['{"token": "forged"}', "not json", '{"no_token": 1}', '{"token": 5}', "x" * 5000],
)
def test_live_feed_refuses_a_bad_first_message(client: TestClient, first_message: str) -> None:
    with client.websocket_connect(f"{API}/ws/live") as live:
        live.send_text(first_message)
        with pytest.raises(WebSocketDisconnect) as closed:
            live.receive_text()
    assert closed.value.code == 1008


def test_live_feed_closes_when_no_token_arrives_in_time(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.ws, "AUTH_TIMEOUT_S", 0.2)
    with (
        client.websocket_connect(f"{API}/ws/live") as live,
        pytest.raises(WebSocketDisconnect) as closed,
    ):
        live.receive_text()
    assert closed.value.code == 1008


def test_live_feed_cuts_off_a_client_that_falls_behind(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client(ws_queue_size=1, ws_max_dropped=1)
    token = login(client, "dispatcher1", DISPATCHER_PASSWORD)
    broadcaster = client.app.state.services.broadcaster  # type: ignore[attr-defined]
    with client.websocket_connect(f"{API}/ws/live") as live:
        live.send_text(json.dumps({"token": token}))
        deadline = time.monotonic() + 5.0
        while broadcaster.client_count == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        for i in range(2000):  # far faster than any client can read
            broadcaster.publish(f'{{"n":{i}}}')
        with pytest.raises(WebSocketDisconnect) as closed:
            while True:
                live.receive_text()
    assert closed.value.code == 1013
