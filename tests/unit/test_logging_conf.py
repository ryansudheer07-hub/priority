"""Tests for server/logging_conf.py."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from server.logging_conf import configure_logging, request_id_var


@pytest.fixture
def clean_root() -> Iterator[logging.Logger]:
    """Restore the root logger's handlers and level after the test."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield root
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


def ours(root: logging.Logger) -> list[logging.Handler]:
    return [h for h in root.handlers if (h.get_name() or "").startswith("dispatch-server")]


def test_other_handlers_without_a_name_are_left_alone(
    clean_root: logging.Logger, tmp_path: Path
) -> None:
    """Regression: an unnamed handler (pytest adds one) made configure_logging crash."""
    stranger = logging.NullHandler()  # get_name() is None
    clean_root.addHandler(stranger)
    try:
        configure_logging(tmp_path / "server.log")
        assert stranger in clean_root.handlers
    finally:
        clean_root.removeHandler(stranger)


def test_configuring_twice_does_not_double_the_lines(
    clean_root: logging.Logger, tmp_path: Path
) -> None:
    configure_logging(tmp_path / "a.log")
    configure_logging(tmp_path / "b.log")
    assert len(ours(clean_root)) == 2  # one file handler, one console handler


def test_lines_carry_thread_and_request_id(clean_root: logging.Logger, tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "server.log"
    configure_logging(log_file)
    token = request_id_var.set("req-123")
    try:
        logging.getLogger("test").info("hello")
    finally:
        request_id_var.reset(token)
    logging.getLogger("test").info("outside")
    for handler in ours(clean_root):
        handler.flush()
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert "INFO [MainThread] [req-123] test: hello" in lines[0]
    assert "[-] test: outside" in lines[1]
