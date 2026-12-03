"""Server settings, read only from the environment (or the git-ignored .env file).

The server refuses to start if a required secret is missing, still the
placeholder from .env.example, or too short: creating ``Settings()`` raises a
ValidationError that names the bad setting (never its value).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from db.session import PROJECT_ROOT

PLACEHOLDER = "CHANGE_ME"
MIN_SECRET_BYTES = 32
LOG_DIR = PROJECT_ROOT / "logs"  # log files are only ever written inside this folder

StrategyName = Literal["naive", "smart"]
PolicyName = Literal["fcfs", "priority", "priority_ageing"]


class Settings(BaseSettings):
    """Every setting of the server, with safe defaults where a default makes sense."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- network
    env: Literal["dev", "test", "prod"] = "prod"  # Swagger (/docs) only when "dev"
    host: str = "127.0.0.1"  # this machine only; 0.0.0.0 must be chosen on purpose
    port: int = Field(8000, ge=1, le=65535)
    cors_origins: str = ""  # comma-separated allowlist, never "*"
    max_body_bytes: int = Field(16 * 1024, ge=1024, le=1024 * 1024)

    # --- secrets (required)
    database_url: SecretStr
    jwt_secret: SecretStr
    jwt_expire_minutes: int = Field(30, ge=1, le=30)

    # --- rate limits (slowapi syntax, per client IP)
    login_rate_limit: str = "5/minute"
    write_rate_limit: str = "60/minute"

    # --- logging
    log_file: str = "server.log"

    # --- simulation
    map_bbox: str = "12.94,12.89,77.51,77.46"  # north,south,east,west (Kengeri)
    seed: int = Field(42, ge=0)
    sim_hours: float = Field(24.0, gt=0, le=24 * 30)
    strategy: StrategyName = "smart"
    policy: PolicyName = "priority_ageing"
    ageing_rate: float = Field(1.0 / 600.0, ge=0, le=1.0)  # severity points per waiting second
    sim_seconds_per_tick: float = Field(15.0, gt=0, le=3600)
    real_tick_s: float = Field(1.0, gt=0, le=60)

    # --- WebSocket
    ws_queue_size: int = Field(10, ge=1, le=1000)  # snapshots kept per client
    ws_max_dropped: int = Field(50, ge=1)  # a client this far behind is disconnected

    @field_validator("jwt_secret")
    @classmethod
    def _strong_secret(cls, value: SecretStr) -> SecretStr:
        """Refuse a placeholder or a secret shorter than 32 bytes."""
        secret = value.get_secret_value()
        if PLACEHOLDER in secret:
            raise ValueError("is still the placeholder from .env.example")
        if len(secret.encode("utf-8")) < MIN_SECRET_BYTES:
            raise ValueError(f"must be at least {MIN_SECRET_BYTES} bytes")
        return value

    @field_validator("database_url")
    @classmethod
    def _real_database_url(cls, value: SecretStr) -> SecretStr:
        """Refuse an empty URL or one still containing the placeholder password."""
        url = value.get_secret_value()
        if not url or PLACEHOLDER in url:
            raise ValueError("is missing or still the placeholder from .env.example")
        return value

    @field_validator("cors_origins")
    @classmethod
    def _no_wildcard(cls, value: str) -> str:
        """Refuse "*": only listed origins may call the API from a browser."""
        if "*" in value:
            raise ValueError('must list origins explicitly, "*" is not allowed')
        return value

    @field_validator("log_file")
    @classmethod
    def _plain_file_name(cls, value: str) -> str:
        """Allow only a plain file name, so the log always stays inside logs/."""
        if not value or Path(value).name != value or "\\" in value or ":" in value:
            raise ValueError("must be a plain file name such as server.log")
        return value

    @field_validator("map_bbox")
    @classmethod
    def _valid_bbox(cls, value: str) -> str:
        """Require four numbers north,south,east,west with north > south and east > west."""
        _parse_bbox(value)
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        """The allowed origins as a list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """The map area as (north, south, east, west)."""
        return _parse_bbox(self.map_bbox)

    @property
    def log_path(self) -> Path:
        """Full path of the log file (always inside the project's logs/ folder)."""
        return LOG_DIR / self.log_file

    def in_map_area(self, lat: float, lon: float) -> bool:
        """Return True if the point lies inside the configured map area."""
        north, south, east, west = self.bbox
        return south <= lat <= north and west <= lon <= east


def _parse_bbox(text: str) -> tuple[float, float, float, float]:
    """Turn "north,south,east,west" into numbers, or raise ValueError."""
    parts = text.split(",")
    if len(parts) != 4:
        raise ValueError("must be four numbers: north,south,east,west")
    try:
        north, south, east, west = (float(part) for part in parts)
    except ValueError as error:
        raise ValueError("must be four numbers: north,south,east,west") from error
    if not all(math.isfinite(x) for x in (north, south, east, west)):
        raise ValueError("must be finite numbers")
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        raise ValueError("needs -90 <= south < north <= 90 and -180 <= west < east <= 180")
    return north, south, east, west
