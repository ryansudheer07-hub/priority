"""Tests for scripts/run_headless.py: a seeded, repeatable run without a server."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.fixtures.graphs import random_city

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_headless.py"


def _load() -> ModuleType:
    """Import the script as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("run_headless", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


headless = _load()


def run(**changes: object) -> object:
    settings: dict[str, object] = {
        "seed": 42,
        "strategy": "smart",
        "policy": "priority",
        "sim_hours": 6.0,
    }
    settings.update(changes)
    return headless.run_simulation(random_city().to_road_graph(), **settings)


def test_same_seed_gives_exactly_the_same_run() -> None:
    assert run() == run()


def test_different_seed_gives_a_different_run() -> None:
    assert run(seed=1) != run(seed=2)


def test_run_reports_dispatches_and_reaches_incidents() -> None:
    summary = run()
    assert summary.reported > 10  # about 4 per hour, more in rush hour
    assert summary.dispatched <= summary.reported
    assert 0 < summary.stats.count <= summary.dispatched
    assert summary.stats.mean > 0
    assert summary.stats.median <= summary.stats.p90


@pytest.mark.parametrize("strategy", ["naive", "smart"])
@pytest.mark.parametrize("policy", ["fcfs", "priority", "priority_ageing"])
def test_every_strategy_and_policy_runs(strategy: str, policy: str) -> None:
    summary = run(strategy=strategy, policy=policy, sim_hours=2.0)
    assert summary.strategy == strategy
    assert summary.policy == policy


def test_unknown_names_are_refused() -> None:
    with pytest.raises(ValueError, match="strategy"):
        run(strategy="fastest")
    with pytest.raises(ValueError, match="policy"):
        run(policy="random")


@pytest.mark.parametrize("hours", [0.0, -1.0, float("nan")])
def test_run_length_must_be_positive(hours: float) -> None:
    with pytest.raises(ValueError, match="sim_hours"):
        run(sim_hours=hours)


def test_report_prints_mean_median_and_p90() -> None:
    text = headless.format_summary(run(sim_hours=2.0))
    for word in ("seed 42", "smart", "priority", "mean", "median", "p90"):
        assert word in text


def test_run_without_a_database_has_no_run_id() -> None:
    assert run(sim_hours=0.5).run_id is None


def test_report_names_the_stored_run() -> None:
    import dataclasses

    summary = dataclasses.replace(run(sim_hours=0.5), run_id=17)
    assert "stored as run 17" in headless.format_summary(summary)


def test_report_without_arrivals_says_so() -> None:
    summary = run(sim_hours=0.01)
    assert "no incident was reached" in headless.format_summary(summary)


def test_command_line_uses_the_cached_map(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sim.loader

    monkeypatch.setattr(sim.loader, "load_road_graph", lambda: random_city().to_road_graph())
    assert headless.main(["--seed", "7", "--sim-hours", "1", "--strategy", "naive", "--no-db"]) == 0
    out = capsys.readouterr().out
    assert "seed 7" in out and "naive" in out


def test_command_line_without_a_database_says_so(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sim.loader

    monkeypatch.setattr(sim.loader, "load_road_graph", lambda: random_city().to_road_graph())
    assert headless.main(["--sim-hours", "1", "--no-db"]) == 0
    out = capsys.readouterr().out
    assert "not stored" in out


def test_command_line_stores_the_run_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import sim.loader

    monkeypatch.setattr(sim.loader, "load_road_graph", lambda: random_city().to_road_graph())
    opened: list[object] = []
    sentinel = object()

    def fake_open() -> object:
        opened.append(sentinel)
        return sentinel

    seen: dict[str, object] = {}
    real_run = headless.run_simulation
    summary = real_run(random_city().to_road_graph(), 42, "smart", "priority", 0.01)

    def fake_run(graph: object, *args: object, repository: object = None, **kw: object) -> object:
        seen["repository"] = repository
        return summary

    monkeypatch.setattr(headless, "open_repository", fake_open)
    monkeypatch.setattr(headless, "run_simulation", fake_run)
    assert headless.main(["--sim-hours", "1"]) == 0
    assert seen["repository"] is sentinel and opened == [sentinel]


def test_command_line_needs_a_database_url_unless_no_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import db.session

    monkeypatch.setattr(
        db.session.DatabaseSettings,
        "model_config",
        {**db.session.DatabaseSettings.model_config, "env_file": None},
    )
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit, match="DATABASE_URL"):
        headless.open_repository()


def test_command_line_rejects_bad_arguments() -> None:
    with pytest.raises(SystemExit):
        headless.main(["--strategy", "fastest"])
    with pytest.raises(SystemExit):
        headless.main(["--sim-hours", "-3"])


def test_traffic_has_its_own_random_stream() -> None:
    """Jams must not copy the incident arrivals: the streams must differ."""
    import numpy as np

    generator_streams = np.random.SeedSequence(5).spawn(2)  # what IncidentGenerator uses
    traffic_draws = headless.traffic_rng(5).random(4)
    for stream in generator_streams:
        assert not np.allclose(traffic_draws, np.random.default_rng(stream).random(4))
    assert np.allclose(traffic_draws, headless.traffic_rng(5).random(4))  # still repeatable
