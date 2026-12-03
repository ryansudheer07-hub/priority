"""Tests for scripts/run_headless.py writing its run to PostgreSQL."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from core.incident import IncidentStatus
from core.vehicles import VehicleStatus
from db import models
from db.repository import Repository
from db.seed import seed_database
from sim.road_graph import RoadGraph
from tests.fixtures.graphs import random_city

pytestmark = pytest.mark.postgres

ADMIN_PASSWORD = "Kengeri-Dispatch-2026!"  # pragma: allowlist secret (test only)
_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_headless.py"


def _load() -> ModuleType:
    """Import the script as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("run_headless", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


headless = _load()


@pytest.fixture
def graph() -> RoadGraph:
    return random_city().to_road_graph()


def count(sessions: sessionmaker[Session], model: type[models.Base]) -> int:
    with sessions() as session:
        return int(session.execute(select(func.count()).select_from(model)).scalar_one())


def test_run_writes_every_event_to_the_database(
    repo: Repository, sessions: sessionmaker[Session], graph: RoadGraph
) -> None:
    seed_database(repo, graph, ADMIN_PASSWORD)
    summary = headless.run_simulation(graph, 42, "smart", "priority", 6.0, repository=repo)

    assert summary.run_id is not None
    assert count(sessions, models.Incident) == summary.reported > 0
    assert count(sessions, models.Dispatch) == summary.dispatched > 0
    with sessions() as session:
        run = session.get(models.SimRun, summary.run_id)
        assert run is not None
        assert (run.seed, run.strategy, run.policy) == (42, "SMART", "PRIORITY")
        assert run.finished_at is not None
        arrived = session.execute(
            select(func.count()).where(models.Dispatch.arrived_at.is_not(None))
        ).scalar_one()
        assert arrived == len(summary.response_times)
        resolved = session.execute(
            select(func.count()).where(models.Incident.status == IncidentStatus.RESOLVED.value)
        ).scalar_one()
        assert resolved > 0


def test_writing_to_the_database_does_not_change_the_result(
    repo: Repository, graph: RoadGraph
) -> None:
    seed_database(repo, graph, ADMIN_PASSWORD)
    stored = headless.run_simulation(graph, 42, "smart", "priority", 6.0, repository=repo)
    plain = headless.run_simulation(graph, 42, "smart", "priority", 6.0)
    assert stored.response_times == plain.response_times
    assert plain.run_id is None


def test_units_are_left_as_the_run_ended(repo: Repository, graph: RoadGraph) -> None:
    seed_database(repo, graph, ADMIN_PASSWORD)
    headless.run_simulation(graph, 42, "smart", "priority", 6.0, repository=repo)
    statuses = {unit.status for unit in repo.list_units()}
    assert statuses <= set(VehicleStatus)


def test_a_database_without_units_is_refused(repo: Repository, graph: RoadGraph) -> None:
    with pytest.raises(ValueError, match="db.seed"):
        headless.run_simulation(graph, 42, "smart", "priority", 1.0, repository=repo)
