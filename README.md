# Real-Time Emergency Dispatch & Traffic Routing Simulator

ADS481 Capstone Project 1 — CHRIST University, B.Tech CS (AI & ML), 4th semester.

Dispatchers on several machines report emergencies over the network. A multi-threaded
Python server assigns the best ambulance / fire engine / police car and routes it with
A* over a real OpenStreetMap road graph (Kengeri, Bengaluru) whose travel times change
with simulated traffic. Every event is stored in PostgreSQL for statistical analysis.

> ⚠️ **LAN demo, not production.** The server binds to `127.0.0.1` by default.
> Only set `HOST=0.0.0.0` on a trusted lab network, and put it behind HTTPS for
> anything beyond the lab.

## Team ownership

| Folder | Owner | Topic |
|---|---|---|
| `core/`, `sim/` | Member 2 | OOP domain, graph, routing, simulation |
| `db/`, `analytics/` | Member 1 | Database, statistics (later) |
| `server/` | Member 3 | Networking, REST, WebSocket, security |

## Setup (Windows, Python 3.11+)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install
copy .env.example .env      # then fill in real secrets
```

> **Windows Smart App Control:** if it blocks compiled Python files (errors such as
> "An Application Control policy has blocked this file"), reinstall the affected
> package as plain Python (same version, only slower):
> ```bash
> python -m pip install --force-reinstall --no-deps --no-binary mypy mypy==1.18.2
> set DISABLE_SQLALCHEMY_CEXT=1
> python -m pip install --force-reinstall --no-deps --no-binary sqlalchemy SQLAlchemy==2.1.9
> ```
> All tools are run as `python -m <tool>` for the same reason. pydantic and numpy have
> no plain-Python version; if those are blocked, develop inside a Linux container.

PostgreSQL 16 must be running locally, with databases `dispatch` and `dispatch_test`
owned by a normal (non-superuser) role. Put both URLs in `.env`, then:

```bash
python -m db.migrate        # create / update the tables in DATABASE_URL
python -m db.seed           # stations, units and the admin user (needs ADMIN_PASSWORD)
```

To run a seeded 24-hour simulation without the server (prints mean, median and p90
response time; the same seed always gives the same numbers). Every incident, dispatch
and unit state is stored as one `sim_run`; add `--no-db` to store nothing:

```bash
python scripts/run_headless.py --strategy smart --policy priority_ageing --seed 42
python scripts/run_headless.py --seed 42 --no-db     # no database needed
```

## Running the server

After migrating and seeding, with `.env` filled in:

```bash
python -m server.main       # serves http://127.0.0.1:8000
```

The server refuses to start if `JWT_SECRET` or `DATABASE_URL` is missing, a placeholder
or too weak. It loads the map, then waits; an admin starts the live simulation. With
`ENV=dev` the interactive API docs are at `/docs`. Logs go to the console and to
`logs/server.log` (rotating).

All routes are under `/api/v1`. Send `Authorization: Bearer <token>` from the login.

| Method and path | Who | What |
|---|---|---|
| `GET /health` | anyone | `{"status": "ok"}` |
| `POST /auth/login` | anyone | `{"username", "password"}` → token (30 min); 5 tries a minute |
| `POST /incidents` | dispatcher, admin | report `{"type", "severity" 1–5, "lat", "lon"}` (inside the map) |
| `GET /incidents?status=open&limit=50&offset=0` | dispatcher, admin | waiting incidents, at most 200 a page |
| `POST /dispatch/{incident_id}` | dispatcher, admin | send the best free unit now |
| `GET /units` | dispatcher, admin | every unit, its place and job |
| `GET /kpis` | dispatcher, admin | counts and response times of the run |
| `PUT /sim/strategy`, `PUT /sim/policy` | admin | `{"strategy": "smart"/"naive"}`, `{"policy": "fcfs"/"priority"/"priority_ageing"}` |
| `POST /sim/start`, `/pause`, `/resume`, `/stop` | admin | control the live run |
| `POST /roads/{u-v-key}/close`, `/reopen`, `/jam` | admin | change a road; jam takes `{"factor", "duration_minutes"}` |
| `WS /ws/live` | dispatcher, admin | first message `{"token": "..."}`, then one JSON snapshot per tick |

Errors: 401 no or bad token, 403 wrong role, 404 unknown incident or road, 409 not
possible now (no free unit, run not started), 411/413 body size, 422 bad input,
429 too many requests. Any other error returns only a `request_id` to quote; the
details are in the server log.

The database tests wipe `TEST_DATABASE_URL`, whose name must end in `_test`. To run
the other tests without PostgreSQL: `python -m pytest -m "not postgres"`.

## Demo scripts

**Race condition, locks on vs off** (no server or database needed):

```bash
python scripts/race_test.py                 # 60 dispatchers at once against 3 ambulances
```

With the locks on, each ambulance gets exactly one incident and the other 57 wait in the
queue. With the locks off (demo only; the server refuses to run that way), many threads
grab the same ambulance and their incidents are lost. Sample output:

```text
mode       threads units assigned waiting double-booked  lost errors     time
locks ON        60     3        3      57             0     0      0     24ms
locks OFF       60     3        1       0            59    59      0     12ms
locks ON: safe in every run
locks OFF: race shown in 3 of 3 runs (177 incidents lost)
```

**Load test** (the server must be running and an admin must have started the simulation,
or reports get 409):

```bash
set LOAD_TEST_USERNAME=admin              # or put both in .env; the password is never printed
set LOAD_TEST_PASSWORD=...                # if not set, you are asked for it
python scripts/load_test.py --clients 20 --duration 60 --server-pid <server PID>
```

Each client is a thread with its own connection: mostly reads (units, KPIs, incident
list) plus 10% incident reports (`--write-share`). Every second, psutil records CPU and
memory (and the server process with `--server-pid`, only on the server machine) together
with requests, status classes and p50/p95 latency, into `logs/load_test_<date>_<time>.csv`.
Writes are rate limited per client IP (`WRITE_RATE_LIMIT`, 60/minute), so 429 answers are
expected when many clients share one machine; they are counted, not treated as errors.

## Running on several machines (LAN demo)

One machine runs PostgreSQL and the server; the others are dispatcher clients. Use a
trusted lab network only: the API is plain HTTP, so passwords and tokens are not
encrypted on the wire. Anything beyond the lab needs HTTPS (a reverse proxy in front).

**Server machine**

1. Find its LAN address: `ipconfig` → IPv4 Address, e.g. `192.168.1.20`.
2. In `.env` set `HOST=0.0.0.0` (the server logs a warning that it is reachable) and keep
   `PORT=8000`. Leave PostgreSQL on `127.0.0.1`: only the server talks to the database.
3. Open the port for the private network only (PowerShell as administrator):
   ```powershell
   New-NetFirewallRule -DisplayName "Dispatch demo 8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
   ```
   Check that the Wi-Fi/Ethernet network is set to *Private*, not *Public*.
4. `python -m server.main`, then log in as admin and `POST /api/v1/sim/start`.
5. After the demo: set `HOST=127.0.0.1` again and remove the rule
   (`Remove-NetFirewallRule -DisplayName "Dispatch demo 8000"`).

**Each client machine**

1. Clone the repo and `pip install -r requirements.txt` (no database or `.env` secrets needed).
2. Check the connection: `curl http://192.168.1.20:8000/api/v1/health` → `{"status":"ok"}`.
3. Log in with your own dispatcher account (the admin creates these) and use the API, or run
   `python scripts/load_test.py --base-url http://192.168.1.20:8000`. The script warns
   that plain HTTP is unencrypted.
4. A browser page on another origin must be listed in the server's `CORS_ORIGINS`.

Each client machine has its own rate-limit allowance, because limits are per IP address.

## Quality gates (all must pass before every commit to main)

```bash
python -m ruff check . && python -m ruff format --check .
python -m mypy core sim db server --strict
python -m pytest -q --cov=core --cov=sim --cov=db --cov=server --cov-fail-under=80
python -m bandit -q -r core sim db server scripts -ll
python -m pip_audit -r requirements.txt -r requirements-dev.txt
python -m pre_commit run --all-files
```

## Docs

- [Architecture](docs/ARCHITECTURE.md) · [Security checklist](docs/SECURITY.md)
- [Bug log](docs/BUGS.md) · [Meeting log](docs/MEETING_LOG.md)

## Status

| Milestone | Status |
|---|---|
| M0 Scaffold | ✅ |
| M1 OOP core | ✅ |
| M2 Road graph and routing | ✅ |
| M3 Traffic and incidents | ✅ |
| M4 Dispatch, scheduling, concurrency | ✅ |
| M5 Database | ✅ |
| M6 Clock, engine, headless run | ✅ |
| M7 REST, WebSocket, security | ✅ |
| M8 Load and race tests, multi-machine demo | ✅ |
