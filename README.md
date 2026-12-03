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

To run a seeded 24-hour simulation without server or database (prints mean, median
and p90 response time; the same seed always gives the same numbers):

```bash
python scripts/run_headless.py --strategy smart --policy priority_ageing --seed 42
```

The database tests wipe `TEST_DATABASE_URL`, whose name must end in `_test`. To run
the other tests without PostgreSQL: `python -m pytest -m "not postgres"`.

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
| M7–M8 | ⬜ |
