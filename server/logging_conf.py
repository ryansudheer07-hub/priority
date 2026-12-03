"""Logging: a size-limited rotating file (logs/server.log) plus the console.

Every line shows time, level, thread name and the request ID, for example:

    2026-12-03 10:15:02,113 INFO [AnyIO worker thread] [3f2a...] server.main: ...

The request ID is kept in a ContextVar, which is private to each request even
when many requests run at once.

Never log passwords, tokens or request bodies.
"""

from __future__ import annotations

import contextvars
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)s [%(threadName)s] [%(request_id)s] %(name)s: %(message)s"
MAX_LOG_BYTES = 1_000_000  # rotate after about 1 MB
BACKUP_COUNT = 5  # keep server.log.1 ... server.log.5

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_HANDLER_NAME = "dispatch-server"


class RequestIdFilter(logging.Filter):
    """Adds the current request ID to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Attach ``request_id``; never drops a record."""
        record.request_id = request_id_var.get()
        return True


def configure_logging(log_path: Path, level: int = logging.INFO) -> None:
    """Send log lines to ``log_path`` (rotating) and to the console.

    Safe to call more than once: earlier handlers of this module are replaced.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT)
    root = logging.getLogger()
    for handler in list(root.handlers):
        if (handler.get_name() or "").startswith(_HANDLER_NAME):  # unnamed: None
            root.removeHandler(handler)
            handler.close()

    file_handler = RotatingFileHandler(
        log_path, maxBytes=MAX_LOG_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
    )
    console_handler = logging.StreamHandler()
    for suffix, handler in (("file", file_handler), ("console", console_handler)):
        handler.set_name(f"{_HANDLER_NAME}-{suffix}")
        handler.setFormatter(formatter)
        handler.addFilter(RequestIdFilter())
        root.addHandler(handler)
    root.setLevel(level)
