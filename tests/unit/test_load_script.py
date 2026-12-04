"""Tests for scripts/load_test.py, against a small fake API server on 127.0.0.1."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "load_test.py"
PASSWORD = "fake-password"  # pragma: allowlist secret (test only)
TOKEN = "fake-token"  # pragma: allowlist secret (test only)


def _load() -> ModuleType:
    """Import the script as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("load_test", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


load = _load()


class FakeApi(BaseHTTPRequestHandler):
    """Answers like the real API: health, login, reads, and rate-limited writes."""

    writes = 0
    lock = threading.Lock()
    seen_paths: list[str] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib name
        """Keep the test output quiet."""

    def _reply(self, status: int, body: object) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> Any:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length)) if length else None

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {TOKEN}"

    def do_GET(self) -> None:  # noqa: N802 - stdlib method name
        with FakeApi.lock:
            FakeApi.seen_paths.append(self.path)
        if self.path == "/api/v1/health":
            self._reply(200, {"status": "ok"})
        elif not self._authorized():
            self._reply(401, {"detail": "not authenticated"})
        else:
            self._reply(200, [])

    def do_POST(self) -> None:  # noqa: N802 - stdlib method name
        body = self._body()
        with FakeApi.lock:
            FakeApi.seen_paths.append(self.path)
        if self.path == "/api/v1/auth/login":
            if body == {"username": "admin", "password": PASSWORD}:
                self._reply(200, {"access_token": TOKEN, "token_type": "bearer"})
            else:
                self._reply(401, {"detail": "wrong username or password"})
        elif not self._authorized():
            self._reply(401, {"detail": "not authenticated"})
        elif self.path == "/api/v1/incidents":
            assert {"type", "severity", "lat", "lon"} == set(body)
            with FakeApi.lock:
                FakeApi.writes += 1
                status = 201 if FakeApi.writes % 2 else 429  # every second write limited
            self._reply(status, {"id": 1})
        else:
            self._reply(404, {"detail": "not found"})


@pytest.fixture
def server() -> Iterator[str]:
    FakeApi.writes = 0
    FakeApi.seen_paths = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


# ------------------------------------------------------------ pieces


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:8000", ("http", "127.0.0.1", 8000)),
        ("http://192.168.1.20:8000/", ("http", "192.168.1.20", 8000)),
        ("https://dispatch.lan", ("https", "dispatch.lan", 443)),
        ("http://localhost", ("http", "localhost", 80)),
    ],
)
def test_base_url_is_parsed(url: str, expected: tuple[str, str, int]) -> None:
    target = load.parse_base_url(url)
    assert (target.scheme, target.host, target.port) == expected


@pytest.mark.parametrize(
    "url",
    [
        "ftp://127.0.0.1",
        "file:///etc/passwd",
        "http://user:pw@127.0.0.1:8000",  # pragma: allowlist secret (test only)
        "http://127.0.0.1:8000/api?x=1",
        "http://127.0.0.1:8000/other",
        "127.0.0.1:8000",
        "http://",
    ],
)
def test_bad_base_urls_are_refused(url: str) -> None:
    with pytest.raises(ValueError):
        load.parse_base_url(url)


def test_plain_http_to_another_machine_gets_a_warning() -> None:
    assert load.transport_warning(load.parse_base_url("http://127.0.0.1:8000")) is None
    assert load.transport_warning(load.parse_base_url("https://10.0.0.5")) is None
    warning = load.transport_warning(load.parse_base_url("http://192.168.1.20:8000"))
    assert warning is not None and "not encrypted" in warning


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (200, "ok"),
        (201, "ok"),
        (409, "conflict"),
        (429, "rate_limited"),
        (500, "error"),
        (401, "error"),
        (0, "error"),
    ],
)
def test_statuses_are_classified(status: int, kind: str) -> None:
    assert load.classify(status) == kind


def test_percentiles() -> None:
    assert load.percentile([], 0.5) is None
    assert load.percentile([3.0], 0.95) == 3.0
    values = [float(v) for v in range(1, 101)]
    assert load.percentile(values, 0.5) == pytest.approx(50.5)
    assert load.percentile(values, 0.95) == pytest.approx(95.05)


def test_stats_windows_reset_but_totals_keep_counting() -> None:
    stats = load.Stats()
    stats.record("GET /units", 200, 0.010)
    stats.record("POST /incidents", 429, 0.002)
    first = stats.take_window()
    assert (first.requests, first.ok, first.rate_limited) == (2, 1, 1)
    stats.record("GET /kpis", 500, 0.030)
    second = stats.take_window()
    assert (second.requests, second.errors) == (1, 1)
    total = stats.totals()
    assert (total.requests, total.ok, total.rate_limited, total.errors) == (3, 1, 1, 1)
    assert stats.by_endpoint() == {"GET /units": 1, "POST /incidents": 1, "GET /kpis": 1}


def test_csv_goes_into_the_logs_folder_with_a_time_stamp() -> None:
    from datetime import datetime

    path = load.csv_path_for(datetime(2026, 12, 4, 9, 5, 7))
    assert path.name == "load_test_20261204_090507.csv"
    assert path.parent == load.LOG_DIR


# ------------------------------------------------------------ against the fake server


def test_login_returns_the_token(server: str) -> None:
    target = load.parse_base_url(server)
    assert load.login(target, "admin", PASSWORD) == TOKEN


def test_wrong_login_stops_with_a_clear_message(server: str) -> None:
    target = load.parse_base_url(server)
    with pytest.raises(SystemExit, match="login failed"):
        load.login(target, "admin", "wrong")  # pragma: allowlist secret


def test_unreachable_server_stops_with_a_clear_message() -> None:
    target = load.parse_base_url("http://127.0.0.1:9")  # discard port: nothing listens
    with pytest.raises(SystemExit, match="cannot reach"):
        load.check_health(target)


def test_load_run_writes_csv_rows_and_counts_every_request(server: str, tmp_path: Path) -> None:
    target = load.parse_base_url(server)
    out = tmp_path / "load.csv"
    summary = load.run_load(
        target,
        TOKEN,
        clients=4,
        duration_s=1.0,
        write_share=0.5,
        seed=1,
        csv_path=out,
        sample_s=0.2,
        server_pid=None,
    )
    assert summary.totals.requests > 20
    assert summary.totals.errors == 0
    assert summary.totals.rate_limited > 0  # the fake limits every second write
    assert summary.totals.ok + summary.totals.rate_limited == summary.totals.requests
    assert set(summary.by_endpoint) <= {
        "GET /units",
        "GET /kpis",
        "GET /incidents",
        "POST /incidents",
    }
    with out.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) >= 3
    assert list(rows[0]) == list(load.CSV_COLUMNS)
    assert sum(int(row["requests"]) for row in rows) == summary.totals.requests
    assert all(0.0 <= float(row["cpu_percent"]) <= 100.0 for row in rows)
    assert all(row["server_rss_mb"] == "" for row in rows)  # no --server-pid given
    text = load.format_summary(summary)
    assert "requests" in text and "p95" in text and str(out) in text


def test_load_run_can_watch_a_server_process(server: str, tmp_path: Path) -> None:
    import os

    target = load.parse_base_url(server)
    out = tmp_path / "load.csv"
    load.run_load(
        target,
        TOKEN,
        clients=1,
        duration_s=0.5,
        write_share=0.0,
        seed=1,
        csv_path=out,
        sample_s=0.1,
        server_pid=os.getpid(),  # this test process plays the server
    )
    with out.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and all(float(row["server_rss_mb"]) > 0 for row in rows)
    assert "POST /api/v1/incidents" not in FakeApi.seen_paths  # write share 0


def test_command_line_end_to_end(
    server: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LOAD_TEST_USERNAME", "admin")
    monkeypatch.setenv("LOAD_TEST_PASSWORD", PASSWORD)
    monkeypatch.setattr(load, "LOG_DIR", tmp_path)
    code = load.main(["--base-url", server, "--clients", "2", "--duration", "1"])
    assert code == 0
    out = capsys.readouterr().out
    assert "CSV written to" in out
    assert len(list(tmp_path.glob("load_test_*.csv"))) == 1
    assert PASSWORD not in out and TOKEN not in out


def test_command_line_without_a_password_and_no_terminal_stops(
    monkeypatch: pytest.MonkeyPatch, server: str
) -> None:
    monkeypatch.delenv("LOAD_TEST_PASSWORD", raising=False)
    monkeypatch.setattr(
        load.LoadTestSettings,
        "model_config",
        {**load.LoadTestSettings.model_config, "env_file": None},
    )
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit, match="LOAD_TEST_PASSWORD"):
        load.main(["--base-url", server])


@pytest.mark.parametrize(
    "argv",
    [
        ["--clients", "0"],
        ["--clients", "100000"],
        ["--duration", "0"],
        ["--duration", "100000"],
        ["--write-share", "1.5"],
        ["--sample", "0"],
        ["--server-pid", "-4"],
    ],
)
def test_command_line_rejects_bad_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        load.main(argv)
    assert stopped.value.code == 2


def test_command_line_rejects_a_bad_url() -> None:
    with pytest.raises(SystemExit) as stopped:
        load.main(["--base-url", "ftp://127.0.0.1"])
    assert stopped.value.code == 2
