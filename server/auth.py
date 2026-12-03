"""Password hashing and password rules.

Passwords are hashed with Argon2id (argon2-cffi). Argon2id is slow and needs a
lot of memory on purpose, which makes guessing passwords from a stolen hash
very expensive. Each hash includes a random salt.

Login tokens are JWTs signed with HS256. The algorithm is fixed when a token
is checked, so a token claiming "none" or any other algorithm is refused.
Tokens live at most 30 minutes and must carry sub, role, iat and exp.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from core.users import Admin, Dispatcher, Role, User
from db.repository import UserRecord

MIN_PASSWORD_LENGTH = 12
ALGORITHM = "HS256"
MAX_TOKEN_MINUTES = 30
_REQUIRED_CLAIMS = ["sub", "role", "iat", "exp"]

# argon2-cffi's defaults follow RFC 9106: 3 passes over 64 MiB, 4 lanes, Argon2id.
_HASHER = PasswordHasher()


class WeakPasswordError(ValueError):
    """The password does not meet the rules. The message never contains it."""


def hash_password(password: str) -> str:
    """Return an Argon2id hash of ``password`` (safe to store)."""
    return _HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Return True only if ``password`` matches ``password_hash``.

    A wrong password and a damaged hash both return False, so the caller can
    always answer with the same "invalid credentials" message.
    """
    try:
        return _HASHER.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def check_password_strength(password: str, username: str = "") -> None:
    """Raise WeakPasswordError unless the password follows every rule."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise WeakPasswordError(f"password needs at least {MIN_PASSWORD_LENGTH} characters")
    if not any(c.islower() for c in password):
        raise WeakPasswordError("password needs a small letter")
    if not any(c.isupper() for c in password):
        raise WeakPasswordError("password needs a capital letter")
    if not any(c.isdigit() for c in password):
        raise WeakPasswordError("password needs a digit")
    if all(c.isalnum() for c in password):
        raise WeakPasswordError("password needs a symbol such as - or !")
    if "change_me" in password.lower():
        raise WeakPasswordError("password is still the placeholder from .env.example")
    if username and username.lower() in password.lower():
        raise WeakPasswordError("password must not contain the username")


# ---------------------------------------------------------------- tokens


class InvalidTokenError(Exception):
    """The token is missing, malformed, expired, forged or has bad claims."""


@dataclass(frozen=True)
class TokenClaims:
    """Who a valid token belongs to."""

    username: str
    role: Role


def create_access_token(
    username: str,
    role: Role,
    secret: str,
    expire_minutes: int,
    now: datetime | None = None,
) -> str:
    """Return a signed token for ``username`` that expires after ``expire_minutes``."""
    if not 1 <= expire_minutes <= MAX_TOKEN_MINUTES:
        raise ValueError(f"token lifetime must be 1 to {MAX_TOKEN_MINUTES} minutes")
    issued = now or datetime.now(UTC)
    payload = {
        "sub": username,
        "role": role.value,
        "iat": issued,
        "exp": issued + timedelta(minutes=expire_minutes),
    }
    return jwt.encode(payload, secret, algorithm=ALGORITHM)


def decode_access_token(token: str, secret: str) -> TokenClaims:
    """Check the signature, expiry and claims of ``token``; raise InvalidTokenError if bad."""
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[ALGORITHM],  # fixed: never trust the algorithm named in the token
            options={"require": _REQUIRED_CLAIMS},
        )
        return TokenClaims(username=str(payload["sub"]), role=Role(payload["role"]))
    except (jwt.InvalidTokenError, ValueError) as error:
        # ValueError: a role that does not exist. The reason stays in the
        # exception chain for the server log; clients only see "401".
        raise InvalidTokenError("invalid or expired token") from error


def user_for(claims: TokenClaims) -> User:
    """Return the domain user object (with its permissions) for valid claims."""
    if claims.role is Role.ADMIN:
        return Admin(user_id=0, username=claims.username)
    return Dispatcher(user_id=0, username=claims.username)


# ---------------------------------------------------------------- login


class UserLookup(Protocol):
    """Anything that can find a stored user (db.repository.Repository)."""

    def find_user(self, username: str) -> UserRecord | None:
        """Return the user with this name, or None."""


@functools.cache
def _dummy_hash() -> str:
    """Return a hash of a random throw-away password, made once on first use."""
    return hash_password("unused-" + datetime.now(UTC).isoformat())


def authenticate(users: UserLookup, username: str, password: str) -> UserRecord | None:
    """Return the user if the password is right and the account active, else None.

    An unknown user still costs one full password check against a dummy hash,
    so the response time does not tell an attacker which usernames exist.
    """
    user = users.find_user(username)
    if user is None:
        verify_password(password, _dummy_hash())
        return None
    if not verify_password(password, user.password_hash) or not user.is_active:
        return None
    return user
