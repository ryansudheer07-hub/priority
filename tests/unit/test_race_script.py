"""Tests for scripts/race_test.py: the lock-on vs lock-off concurrency demo."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "race_test.py"


def _load() -> ModuleType:
    """Import the script as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("race_test", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


race = _load()


def test_with_locks_every_incident_is_either_assigned_once_or_still_waiting() -> None:
    result = race.run_race(use_locks=True, threads=40, units=3, delay_s=0.002)
    assert result.double_booked == 0 and result.lost == 0 and result.errors == 0
    assert result.assigned == 3
    assert result.waiting == 37
    assert result.safe


def test_without_locks_the_race_shows() -> None:
    """With a pause inside the critical section the race is practically certain."""
    result = race.run_race(use_locks=False, threads=40, units=3, delay_s=0.005)
    assert result.double_booked > 0
    assert result.lost == result.double_booked  # every refused taker lost its incident
    assert not result.safe


def test_summary_counts_add_up() -> None:
    result = race.run_race(use_locks=False, threads=20, units=2, delay_s=0.005)
    assert result.assigned + result.waiting + result.lost + result.errors == 20


def test_report_compares_both_modes() -> None:
    locked = race.run_race(use_locks=True, threads=10, units=2, delay_s=0.0)
    unlocked = race.run_race(use_locks=False, threads=10, units=2, delay_s=0.005)
    text = race.format_report([locked, unlocked])
    assert "locks ON" in text and "locks OFF" in text
    assert "double-booked" in text and "lost" in text


def test_command_line_runs_both_modes_and_succeeds(capsys: pytest.CaptureFixture[str]) -> None:
    assert race.main(["--threads", "20", "--units", "2", "--repeat", "2"]) == 0
    out = capsys.readouterr().out
    assert "locks ON" in out and "locks OFF" in out


def test_command_line_fails_if_the_locked_run_is_unsafe(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = race.run_race

    def broken(use_locks: bool, **kwargs: object) -> object:
        # Pretend the locks did nothing: an unlocked run reported as a locked one.
        return dataclasses.replace(real(use_locks=False, **kwargs), use_locks=use_locks)

    monkeypatch.setattr(race, "run_race", broken)
    assert race.main(["--mode", "locked", "--threads", "20", "--units", "2"]) == 1
    assert "UNSAFE" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["--threads", "1"],
        ["--threads", "100000"],
        ["--units", "0"],
        ["--delay-ms", "-1"],
        ["--delay-ms", "5000"],
        ["--repeat", "0"],
        ["--mode", "sometimes"],
        ["--threads", "5", "--units", "6"],
    ],
)
def test_command_line_rejects_bad_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        race.main(argv)
    assert stopped.value.code == 2
