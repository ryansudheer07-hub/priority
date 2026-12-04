"""scripts/load_test.py against the real app, served by uvicorn on a random local port."""

from __future__ import annotations

import csv
import importlib.util
import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
import uvicorn

from db.repository import Repository
from db.seed import seed_database
from server.config import Settings
from server.main import create_app
from tests.fixtures.graphs import random_city

pytestmark = pytest.mark.postgres

ADMIN_PASSWORD = "Kengeri-Dispatch-2026!"  # pragma: allowlist secret (test only)
JWT_SECRET = "j" * 48  # pragma: allowlist secret (test only)
_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "load_test.py"


def _load() -> ModuleType:
    """Import the script as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("load_test", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


load = _load()


@pytest.fixture
def base_url(repo: Repository, database_url: str) -> Iterator[str]:
    """Serve the real app (test database, small map) on 127.0.0.1 and a free port."""
    graph = random_city().to_road_graph()
    seed_database(repo, graph, ADMIN_PASSWORD)
    settings = Settings(  # type: ignore[call-arg]  # pydantic-settings init kwarg
        _env_file=None,
        database_url=database_url,
        jwt_secret=JWT_SECRET,
        env="test",
        log_file="test-server.log",
        real_tick_s=0.01,
    )
    app = create_app(settings, graph=graph, repository=repo)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10.0)


def test_load_test_against_the_real_server(base_url: str, tmp_path: Path) -> None:
    target = load.parse_base_url(base_url)
    load.check_health(target)
    token = load.login(target, "admin", ADMIN_PASSWORD)
    admin = load.ApiClient(target, token)
    status, _ = admin.request("POST", "/api/v1/sim/start")
    admin.close()
    assert status == 200

    out = tmp_path / "load.csv"
    summary = load.run_load(
        target,
        token,
        clients=4,
        duration_s=2.0,
        write_share=0.3,
        seed=7,
        csv_path=out,
        sample_s=0.5,
        server_pid=os.getpid(),  # uvicorn runs inside this test process
    )
    totals = summary.totals
    assert totals.errors == 0
    assert totals.ok > 20
    assert summary.by_endpoint.get("POST /incidents", 0) > 0
    # The default write limit (60/minute per IP) is shared by all four clients.
    assert totals.ok + totals.rate_limited + totals.conflict == totals.requests
    with out.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert sum(int(row["requests"]) for row in rows) == totals.requests
    assert all(float(row["server_rss_mb"]) > 0 for row in rows)


def test_wrong_password_is_refused_by_the_real_server(base_url: str) -> None:
    target = load.parse_base_url(base_url)
    with pytest.raises(SystemExit, match="login failed"):
        load.login(target, "admin", "not-the-password")  # pragma: allowlist secret
