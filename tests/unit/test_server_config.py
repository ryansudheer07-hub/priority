"""Tests for server/config.py: the server refuses to start with unsafe settings."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from server.config import Settings

GOOD_SECRET = "x" * 48  # pragma: allowlist secret (test only)
GOOD_URL = "postgresql+psycopg://app:pw@127.0.0.1:5432/dispatch"  # pragma: allowlist secret
PLACEHOLDER_URL = "postgresql+psycopg://app:CHANGE_ME@h/db"  # pragma: allowlist secret


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide real environment variables (CI sets ENV=test) so the defaults are what we test."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def settings(**changes: Any) -> Settings:
    """Settings from the given values only (the real .env is ignored)."""
    values: dict[str, Any] = {"jwt_secret": GOOD_SECRET, "database_url": GOOD_URL}
    values.update(changes)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]  # pydantic-settings init kwarg


def test_safe_defaults() -> None:
    s = settings()
    assert s.env == "prod"  # Swagger stays off unless ENV=dev is chosen on purpose
    assert s.host == "127.0.0.1"
    assert s.port == 8000
    assert s.jwt_expire_minutes == 30
    assert s.cors_origin_list == []
    assert s.max_body_bytes == 16 * 1024
    assert s.sim_seconds_per_tick == 15.0
    assert s.real_tick_s == 1.0


@pytest.mark.parametrize("secret", [None, "", "CHANGE_ME", "short", "y" * 31, "CHANGE_ME" * 5])
def test_weak_or_missing_jwt_secret_is_refused(secret: str | None) -> None:
    with pytest.raises(ValidationError, match="jwt_secret"):
        settings(jwt_secret=secret)


@pytest.mark.parametrize("url", [None, "", PLACEHOLDER_URL])
def test_missing_or_placeholder_database_url_is_refused(url: str | None) -> None:
    with pytest.raises(ValidationError, match="database_url"):
        settings(database_url=url)


def test_secrets_are_hidden_when_printed() -> None:
    text = repr(settings())
    assert GOOD_SECRET not in text
    assert "pw@" not in text


@pytest.mark.parametrize("minutes", [0, 31, 120])
def test_token_lifetime_is_at_most_thirty_minutes(minutes: int) -> None:
    with pytest.raises(ValidationError, match="jwt_expire_minutes"):
        settings(jwt_expire_minutes=minutes)


def test_cors_origins_are_a_comma_separated_allowlist() -> None:
    s = settings(cors_origins="http://127.0.0.1:5173, http://lab-pc:5173")
    assert s.cors_origin_list == ["http://127.0.0.1:5173", "http://lab-pc:5173"]


def test_cors_wildcard_is_refused() -> None:
    with pytest.raises(ValidationError, match="cors_origins"):
        settings(cors_origins="http://a, *")


@pytest.mark.parametrize("port", [0, 70000])
def test_port_must_be_valid(port: int) -> None:
    with pytest.raises(ValidationError, match="port"):
        settings(port=port)


def test_env_must_be_known() -> None:
    with pytest.raises(ValidationError, match="env"):
        settings(env="debug")


def test_map_bbox_is_parsed_and_checks_points() -> None:
    s = settings(map_bbox="12.94,12.89,77.51,77.46")
    assert s.bbox == (12.94, 12.89, 77.51, 77.46)
    assert s.in_map_area(12.91, 77.48)
    assert not s.in_map_area(13.5, 77.48)
    assert not s.in_map_area(12.91, 78.0)


@pytest.mark.parametrize("bbox", ["1,2,3", "a,b,c,d", "12.89,12.94,77.51,77.46", "95,0,1,0"])
def test_bad_map_bbox_is_refused(bbox: str) -> None:
    with pytest.raises(ValidationError, match="map_bbox"):
        settings(map_bbox=bbox)


@pytest.mark.parametrize("name", ["../evil.log", "sub/server.log", "C:\\x.log", ""])
def test_log_file_must_be_a_plain_name_inside_logs(name: str) -> None:
    with pytest.raises(ValidationError, match="log_file"):
        settings(log_file=name)


def test_log_path_is_inside_the_logs_folder() -> None:
    s = settings(log_file="custom.log")
    assert s.log_path.parent.name == "logs"
    assert s.log_path.name == "custom.log"


@pytest.mark.parametrize("strategy", ["smart", "naive"])
def test_strategy_and_policy_names(strategy: str) -> None:
    s = settings(strategy=strategy, policy="fcfs")
    assert (s.strategy, s.policy) == (strategy, "fcfs")
    with pytest.raises(ValidationError, match="policy"):
        settings(policy="random")
