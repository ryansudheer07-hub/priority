"""Tests for the JWT and login part of server/auth.py."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta

import jwt
import pytest

import server.auth as auth
from core.users import Admin, Dispatcher, Role
from db.repository import UserRecord
from server.auth import (
    InvalidTokenError,
    TokenClaims,
    authenticate,
    create_access_token,
    decode_access_token,
    hash_password,
    user_for,
)

SECRET = "s" * 64  # pragma: allowlist secret (test only)
OTHER_SECRET = "t" * 48  # pragma: allowlist secret (test only)
PASSWORD = "Kengeri-Dispatch-2026!"  # pragma: allowlist secret (test only)


def token(role: Role = Role.DISPATCHER, minutes: int = 30, now: datetime | None = None) -> str:
    return create_access_token("asha", role, SECRET, minutes, now=now)


def test_token_round_trip() -> None:
    assert decode_access_token(token(Role.ADMIN), SECRET) == TokenClaims("asha", Role.ADMIN)


def test_token_carries_iat_exp_sub_and_role() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    claims = jwt.decode(token(now=now), SECRET, algorithms=["HS256"], options={"verify_exp": False})
    assert claims["sub"] == "asha"
    assert claims["role"] == "DISPATCHER"
    assert claims["exp"] - claims["iat"] == 30 * 60


@pytest.mark.parametrize("minutes", [0, 31])
def test_token_lifetime_must_be_one_to_thirty_minutes(minutes: int) -> None:
    with pytest.raises(ValueError, match="minutes"):
        token(minutes=minutes)


def test_expired_token_is_refused() -> None:
    old = token(minutes=5, now=datetime.now(UTC) - timedelta(minutes=6))
    with pytest.raises(InvalidTokenError):
        decode_access_token(old, SECRET)


def test_token_signed_with_another_secret_is_refused() -> None:
    forged = create_access_token("asha", Role.ADMIN, OTHER_SECRET, 30)
    with pytest.raises(InvalidTokenError):
        decode_access_token(forged, SECRET)


def _b64(data: dict[str, object]) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()


def test_unsigned_none_algorithm_token_is_refused() -> None:
    now = int(datetime.now(UTC).timestamp())
    payload = {"sub": "asha", "role": "ADMIN", "iat": now, "exp": now + 600}
    unsigned = f"{_b64({'alg': 'none', 'typ': 'JWT'})}.{_b64(payload)}."
    with pytest.raises(InvalidTokenError):
        decode_access_token(unsigned, SECRET)


def test_other_algorithm_is_refused_even_with_the_right_secret() -> None:
    now = int(datetime.now(UTC).timestamp())
    payload = {"sub": "asha", "role": "ADMIN", "iat": now, "exp": now + 600}
    other = jwt.encode(payload, SECRET, algorithm="HS512")
    with pytest.raises(InvalidTokenError):
        decode_access_token(other, SECRET)


def test_tampered_token_is_refused() -> None:
    header, payload, signature = token().split(".")
    changed = json.loads(base64.urlsafe_b64decode(payload + "=="))
    changed["role"] = "ADMIN"
    with pytest.raises(InvalidTokenError):
        decode_access_token(f"{header}.{_b64(changed)}.{signature}", SECRET)


@pytest.mark.parametrize("missing", ["sub", "role", "iat", "exp"])
def test_token_without_a_required_claim_is_refused(missing: str) -> None:
    now = int(datetime.now(UTC).timestamp())
    payload: dict[str, object] = {"sub": "asha", "role": "ADMIN", "iat": now, "exp": now + 600}
    del payload[missing]
    with pytest.raises(InvalidTokenError):
        decode_access_token(jwt.encode(payload, SECRET, algorithm="HS256"), SECRET)


def test_token_with_an_unknown_role_is_refused() -> None:
    now = int(datetime.now(UTC).timestamp())
    payload = {"sub": "asha", "role": "ROOT", "iat": now, "exp": now + 600}
    with pytest.raises(InvalidTokenError):
        decode_access_token(jwt.encode(payload, SECRET, algorithm="HS256"), SECRET)


@pytest.mark.parametrize("garbage", ["", "abc", "a.b.c"])
def test_garbage_is_refused(garbage: str) -> None:
    with pytest.raises(InvalidTokenError):
        decode_access_token(garbage, SECRET)


def test_user_for_builds_the_right_class() -> None:
    assert isinstance(user_for(TokenClaims("a", Role.ADMIN)), Admin)
    assert isinstance(user_for(TokenClaims("d", Role.DISPATCHER)), Dispatcher)


# ------------------------------------------------------------ login


class Users:
    """An in-memory user table."""

    def __init__(self) -> None:
        self.rows = {
            "asha": UserRecord(1, "asha", hash_password(PASSWORD), Role.DISPATCHER, True),
            "gone": UserRecord(2, "gone", hash_password(PASSWORD), Role.ADMIN, False),
        }

    def find_user(self, username: str) -> UserRecord | None:
        return self.rows.get(username)


USERS = Users()


def test_authenticate_accepts_the_right_password_only() -> None:
    user = authenticate(USERS, "asha", PASSWORD)
    assert user is not None and user.username == "asha"
    assert authenticate(USERS, "asha", PASSWORD + "x") is None


def test_unknown_and_disabled_users_are_refused() -> None:
    assert authenticate(USERS, "nobody", PASSWORD) is None
    assert authenticate(USERS, "gone", PASSWORD) is None


def test_unknown_user_still_costs_one_password_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same work for unknown users, so response time does not reveal who exists."""
    calls: list[str] = []
    real = auth.verify_password

    def counting(password: str, password_hash: str) -> bool:
        calls.append(password_hash)
        return real(password, password_hash)

    monkeypatch.setattr(auth, "verify_password", counting)
    authenticate(USERS, "nobody", PASSWORD)
    assert len(calls) == 1
