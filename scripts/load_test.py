"""Load test: many dispatcher clients hit a running server at once.

Examples (run from the project folder, with the server already running)::

    python scripts/load_test.py                                  # 10 clients, 30 s, this PC
    python scripts/load_test.py --base-url http://192.168.1.20:8000 --clients 25 --duration 60
    python scripts/load_test.py --server-pid 12345               # also sample the server

Each client is a thread with its own keep-alive connection. It logs in once
(shared token) and then, until the time is up, sends a mix of requests:
mostly reads (units, KPIs, incident list) and a share of incident reports
(``--write-share``). Every second, psutil samples this machine's CPU and
memory (and the server process, if ``--server-pid`` is given) together with
the requests finished in that second. The samples are written to
``logs/load_test_<date>_<time>.csv``; a summary is printed at the end.

Credentials: LOAD_TEST_USERNAME (default "admin") and LOAD_TEST_PASSWORD from
the environment or .env, or the password is asked for. They are never printed.

What the answers mean: 2xx ok; 409 the simulation is not running or no unit
is free (expected when nothing runs); 429 the server's rate limit (writes are
limited per client IP, so all clients on one machine share one limit); any
other status or a broken connection is an error. Exit code 1 if any error.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import http.client
import json
import math
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import psutil
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Let "python scripts/load_test.py" find the project packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.incident import IncidentType  # noqa: E402
from server.config import LOG_DIR, Settings  # noqa: E402

API = "/api/v1"
TIMEOUT_S = 10.0
MAX_CLIENTS = 500
MAX_DURATION_S = 3600.0
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
MAX_SEVERITY = 5
CSV_COLUMNS = (
    "elapsed_s",
    "requests",
    "ok",
    "conflict",
    "rate_limited",
    "errors",
    "requests_per_s",
    "p50_ms",
    "p95_ms",
    "cpu_percent",
    "memory_percent",
    "server_cpu_percent",
    "server_rss_mb",
)
READS = (
    ("GET /units", f"{API}/units"),
    ("GET /kpis", f"{API}/kpis"),
    ("GET /incidents", f"{API}/incidents?status=open&limit=50"),
)


class LoadTestSettings(BaseSettings):
    """Who the load test logs in as, and the map area for reports."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    load_test_username: str = "admin"
    load_test_password: SecretStr | None = None
    map_bbox: str = str(Settings.model_fields["map_bbox"].default)


# ---------------------------------------------------------------- target and HTTP


@dataclass(frozen=True)
class Target:
    """Where the server is."""

    scheme: str
    host: str
    port: int

    @property
    def base(self) -> str:
        """The address as text, for messages."""
        return f"{self.scheme}://{self.host}:{self.port}"


def parse_base_url(url: str) -> Target:
    """Check and split the server address; only plain http(s)://host[:port] is accepted."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError("the address must start with http:// or https://")
    if not parts.hostname:
        raise ValueError("the address has no host name")
    if parts.username or parts.password:
        raise ValueError("do not put a user name or password in the address")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ValueError("give only the server address, e.g. http://192.168.1.20:8000")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return Target(parts.scheme, parts.hostname, port)


def transport_warning(target: Target) -> str | None:
    """Return a warning when the password and token would cross a network unencrypted."""
    if target.scheme == "http" and target.host not in LOOPBACK_HOSTS:
        return (
            f"warning: {target.base} is plain HTTP, so the password and token are not "
            "encrypted on the network. Use this only on a trusted lab network."
        )
    return None


class ApiClient:
    """One keep-alive connection to the server (one per thread; not thread-safe)."""

    def __init__(self, target: Target, token: str | None = None) -> None:
        """Prepare a connection; it opens on the first request."""
        connection_class = (
            http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
        )
        self._connection = connection_class(target.host, target.port, timeout=TIMEOUT_S)
        self._token = token

    def request(self, method: str, path: str, body: object = None) -> tuple[int, bytes]:
        """Send one request; status 0 means the connection failed."""
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(data))
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        try:
            self._connection.request(method, path, body=data, headers=headers)
            response = self._connection.getresponse()
            return response.status, response.read()  # read all, so the connection is reusable
        except (OSError, http.client.HTTPException):
            self._connection.close()  # the next request opens a fresh connection
            return 0, b""

    def close(self) -> None:
        """Close the connection."""
        self._connection.close()


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return None


def check_health(target: Target) -> None:
    """Stop with a clear message unless the server answers ``{"status": "ok"}``."""
    client = ApiClient(target)
    try:
        status, raw = client.request("GET", f"{API}/health")
    finally:
        client.close()
    if status == 0:
        raise SystemExit(f"cannot reach {target.base}: is the server running and the port open?")
    if status != 200 or _json(raw) != {"status": "ok"}:
        raise SystemExit(f"the server at {target.base} is not healthy (HTTP {status})")


def login(target: Target, username: str, password: str) -> str:
    """Log in once and return the access token."""
    client = ApiClient(target)
    try:
        status, raw = client.request(
            "POST", f"{API}/auth/login", {"username": username, "password": password}
        )
    finally:
        client.close()
    if status == 429:
        raise SystemExit("login failed: too many attempts, wait a minute and try again")
    body = _json(raw)
    token = body.get("access_token") if isinstance(body, dict) else None
    if status != 200 or not isinstance(token, str):
        raise SystemExit(
            f"login failed (HTTP {status}): check LOAD_TEST_USERNAME and LOAD_TEST_PASSWORD"
        )
    return token


# ---------------------------------------------------------------- counting


def classify(status: int) -> str:
    """Sort an answer into ok / conflict / rate_limited / error."""
    if 200 <= status < 300:
        return "ok"
    if status == 409:
        return "conflict"
    if status == 429:
        return "rate_limited"
    return "error"


def percentile(values: list[float] | tuple[float, ...], q: float) -> float | None:
    """Return the ``q`` quantile (0..1) with linear interpolation, or None if empty."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass(frozen=True)
class Counts:
    """Answers counted over a time window or the whole run."""

    requests: int = 0
    ok: int = 0
    conflict: int = 0
    rate_limited: int = 0
    errors: int = 0
    latencies_s: tuple[float, ...] = ()


@dataclass
class _Tally:
    kinds: Counter[str] = field(default_factory=Counter)
    latencies_s: list[float] = field(default_factory=list)

    def add(self, kind: str, latency_s: float) -> None:
        self.kinds[kind] += 1
        self.latencies_s.append(latency_s)

    def counts(self) -> Counts:
        return Counts(
            requests=sum(self.kinds.values()),
            ok=self.kinds["ok"],
            conflict=self.kinds["conflict"],
            rate_limited=self.kinds["rate_limited"],
            errors=self.kinds["error"],
            latencies_s=tuple(self.latencies_s),
        )


class Stats:
    """Thread-safe request counters: the current sampling window and the whole run."""

    def __init__(self) -> None:
        """Start with nothing counted."""
        self._lock = threading.Lock()
        self._window = _Tally()
        self._total = _Tally()
        self._endpoints: Counter[str] = Counter()

    def record(self, endpoint: str, status: int, latency_s: float) -> None:
        """Count one finished request."""
        kind = classify(status)
        with self._lock:
            self._window.add(kind, latency_s)
            self._total.add(kind, latency_s)
            self._endpoints[endpoint] += 1

    def take_window(self) -> Counts:
        """Return the counts since the last call and start a new window."""
        with self._lock:
            window, self._window = self._window, _Tally()
        return window.counts()

    def totals(self) -> Counts:
        """Return the counts of the whole run."""
        with self._lock:
            return self._total.counts()

    def by_endpoint(self) -> dict[str, int]:
        """Return how many requests went to each endpoint."""
        with self._lock:
            return dict(self._endpoints)


# ---------------------------------------------------------------- sampling


def csv_path_for(now: datetime) -> Path:
    """Return the CSV file for a run started at ``now`` (always inside logs/)."""
    return LOG_DIR / f"load_test_{now:%Y%m%d_%H%M%S}.csv"


def _ms(value_s: float | None) -> str:
    return "" if value_s is None else f"{value_s * 1000:.1f}"


class ResourceSampler(threading.Thread):
    """Every ``interval_s``: one CSV row with the requests done and the CPU/memory used."""

    def __init__(
        self, stats: Stats, csv_path: Path, interval_s: float, server_pid: int | None
    ) -> None:
        """Prepare the CSV file and prime the CPU counters (their first reading is 0)."""
        super().__init__(name="resource-sampler", daemon=True)
        self._stats = stats
        self._interval_s = interval_s
        self._stop_event = threading.Event()
        self._server = psutil.Process(server_pid) if server_pid is not None else None
        psutil.cpu_percent(None)
        if self._server is not None:
            self._server.cpu_percent(None)
        self._clock_start = time.perf_counter()
        self._last_sample = self._clock_start
        self.peak_cpu_percent = 0.0
        self.peak_server_rss_mb: float | None = None
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(CSV_COLUMNS)

    def run(self) -> None:
        """Sample until stopped, then once more for the last requests."""
        try:
            while not self._stop_event.wait(self._interval_s):
                self._sample()
            self._sample()
        finally:
            self._file.close()

    def stop(self) -> None:
        """Ask for the last sample and wait for the file to be closed."""
        self._stop_event.set()
        self.join()

    def _sample(self) -> None:
        now = time.perf_counter()
        span_s = max(now - self._last_sample, 1e-9)
        self._last_sample = now
        window = self._stats.take_window()
        cpu = psutil.cpu_percent(None)
        memory = psutil.virtual_memory().percent
        server_cpu = server_rss = ""
        if self._server is not None:
            try:
                server_cpu = f"{self._server.cpu_percent(None):.1f}"
                rss_mb = self._server.memory_info().rss / 1_000_000
            except psutil.Error:  # the server stopped during the test
                pass
            else:
                server_rss = f"{rss_mb:.1f}"
                self.peak_server_rss_mb = max(self.peak_server_rss_mb or 0.0, rss_mb)
        self.peak_cpu_percent = max(self.peak_cpu_percent, cpu)
        self._writer.writerow(
            (
                f"{now - self._clock_start:.2f}",
                window.requests,
                window.ok,
                window.conflict,
                window.rate_limited,
                window.errors,
                f"{window.requests / span_s:.1f}",
                _ms(percentile(window.latencies_s, 0.50)),
                _ms(percentile(window.latencies_s, 0.95)),
                f"{cpu:.1f}",
                f"{memory:.1f}",
                server_cpu,
                server_rss,
            )
        )
        self._file.flush()  # a stopped run still leaves its rows on disk


# ---------------------------------------------------------------- the run


@dataclass(frozen=True)
class LoadSummary:
    """Result of one load run."""

    target: Target
    clients: int
    elapsed_s: float
    totals: Counts
    by_endpoint: dict[str, int]
    csv_path: Path
    peak_cpu_percent: float
    peak_server_rss_mb: float | None


def _parse_bbox(text: str) -> tuple[float, float, float, float]:
    north, south, east, west = (float(part) for part in text.split(","))
    return north, south, east, west


def _client_loop(
    target: Target,
    token: str,
    number: int,
    seed: int,
    write_share: float,
    bbox: tuple[float, float, float, float],
    stats: Stats,
    stop: threading.Event,
) -> None:
    """One client: send requests until ``stop`` is set."""
    rng = np.random.default_rng([seed, number])
    north, south, east, west = bbox
    kinds = [kind.value for kind in IncidentType]
    client = ApiClient(target, token)
    try:
        while not stop.is_set():
            if rng.random() < write_share:
                endpoint = "POST /incidents"
                body: dict[str, Any] | None = {
                    "type": kinds[int(rng.integers(len(kinds)))],
                    "severity": int(rng.integers(1, MAX_SEVERITY + 1)),
                    "lat": float(rng.uniform(south, north)),
                    "lon": float(rng.uniform(west, east)),
                }
                method, path = "POST", f"{API}/incidents"
            else:
                endpoint, path = READS[int(rng.integers(len(READS)))]
                method, body = "GET", None
            started = time.perf_counter()
            status, _ = client.request(method, path, body)
            stats.record(endpoint, status, time.perf_counter() - started)
    finally:
        client.close()


def run_load(
    target: Target,
    token: str,
    *,
    clients: int,
    duration_s: float,
    write_share: float,
    seed: int,
    csv_path: Path,
    sample_s: float,
    server_pid: int | None,
    bbox: tuple[float, float, float, float] | None = None,
) -> LoadSummary:
    """Run ``clients`` threads for ``duration_s`` seconds and sample resources meanwhile."""
    area = bbox or _parse_bbox(LoadTestSettings.model_fields["map_bbox"].default)
    stats = Stats()
    stop = threading.Event()
    sampler = ResourceSampler(stats, csv_path, sample_s, server_pid)
    workers = [
        threading.Thread(
            target=_client_loop,
            args=(target, token, number, seed, write_share, area, stats, stop),
            name=f"load-client-{number}",
            daemon=True,
        )
        for number in range(clients)
    ]
    started = time.perf_counter()
    sampler.start()
    for worker in workers:
        worker.start()
    stop.wait(duration_s)
    stop.set()
    for worker in workers:
        worker.join(TIMEOUT_S + 5.0)  # a request in flight may take up to its timeout
    elapsed = time.perf_counter() - started
    sampler.stop()
    return LoadSummary(
        target=target,
        clients=clients,
        elapsed_s=elapsed,
        totals=stats.totals(),
        by_endpoint=stats.by_endpoint(),
        csv_path=csv_path,
        peak_cpu_percent=sampler.peak_cpu_percent,
        peak_server_rss_mb=sampler.peak_server_rss_mb,
    )


def format_summary(summary: LoadSummary) -> str:
    """Return the run results as readable text."""
    t = summary.totals
    rate = t.requests / summary.elapsed_s if summary.elapsed_s > 0 else 0.0
    p50, p95, p99 = (percentile(t.latencies_s, q) for q in (0.50, 0.95, 0.99))
    lines = [
        f"Load test: {summary.clients} clients for {summary.elapsed_s:.1f} s "
        f"against {summary.target.base}",
        f"  requests {t.requests} ({rate:.1f}/s): ok {t.ok}, conflict (409) {t.conflict}, "
        f"rate limited (429) {t.rate_limited}, errors {t.errors}",
        f"  latency: p50 {_ms(p50) or '-'} ms, p95 {_ms(p95) or '-'} ms, p99 {_ms(p99) or '-'} ms",
        "  per endpoint: "
        + ", ".join(f"{name} {count}" for name, count in sorted(summary.by_endpoint.items())),
        f"  peak CPU on this machine {summary.peak_cpu_percent:.0f}%",
    ]
    if summary.peak_server_rss_mb is not None:
        lines.append(f"  peak server memory {summary.peak_server_rss_mb:.0f} MB")
    lines.append(f"  CSV written to {summary.csv_path}")
    return "\n".join(lines)


# ---------------------------------------------------------------- command line


def _bounded(kind: type[int] | type[float], low: float, high: float) -> Any:
    """Argparse type: a number between ``low`` and ``high``."""

    def parse(text: str) -> int | float:
        value = kind(text)
        if not (math.isfinite(value) and low <= value <= high):
            raise argparse.ArgumentTypeError(f"must be between {low:g} and {high:g}")
        return value

    return parse


def _password(settings: LoadTestSettings) -> str:
    """Return the password from the settings, or ask for it on a terminal."""
    if settings.load_test_password is not None:
        return settings.load_test_password.get_secret_value()
    if not sys.stdin.isatty():
        raise SystemExit("LOAD_TEST_PASSWORD is not set and there is no terminal to ask for it")
    return getpass.getpass(f"password for {settings.load_test_username}: ")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the load test, print the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--clients", type=_bounded(int, 1, MAX_CLIENTS), default=10)
    parser.add_argument("--duration", type=_bounded(float, 1, MAX_DURATION_S), default=30.0)
    parser.add_argument(
        "--write-share",
        type=_bounded(float, 0.0, 1.0),
        default=0.1,
        help="share of requests that report an incident (the rest read)",
    )
    parser.add_argument("--sample", type=_bounded(float, 0.1, 60.0), default=1.0)
    parser.add_argument(
        "--server-pid",
        type=_bounded(int, 1, 2**31),
        default=None,
        help="also sample this process (only when the server runs on this machine)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        target = parse_base_url(args.base_url)
    except ValueError as error:
        parser.error(str(error))

    settings = LoadTestSettings()
    password = _password(settings)
    warning = transport_warning(target)
    if warning:
        print(warning)
    if args.server_pid is not None and not psutil.pid_exists(args.server_pid):
        raise SystemExit(f"no process with id {args.server_pid} on this machine")

    check_health(target)
    token = login(target, settings.load_test_username, password)
    summary = run_load(
        target,
        token,
        clients=args.clients,
        duration_s=args.duration,
        write_share=args.write_share,
        seed=args.seed,
        csv_path=csv_path_for(datetime.now()),
        sample_s=args.sample,
        server_pid=args.server_pid,
        bbox=_parse_bbox(settings.map_bbox),
    )
    print(format_summary(summary))
    return 0 if summary.totals.errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
