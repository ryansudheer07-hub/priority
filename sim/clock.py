"""SimulationClock: a background thread that moves simulated time forward.

Every ``real_tick_s`` real seconds it calls ``tick(sim_seconds_per_tick)`` (in
practice ``SimulationEngine.tick``). The defaults, one tick of 15 simulated
seconds per real second, run the simulation 15 times faster than real time.

Threading tools used (operating systems):

* ``threading.Event`` objects instead of busy loops: ``_resumed`` is cleared
  to pause, ``_stop_requested`` asks the thread to finish, ``_wake`` ends a
  wait early (on stop or a new tick interval).
* Health: if a tick raises, the thread logs the full error, keeps it in
  ``error`` and stops. A crashed clock is visible (``is_running`` is False and
  ``error`` is set) instead of silently freezing the simulation.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

# While paused, the thread checks this often (real seconds) whether to stop.
_PAUSE_POLL_S = 0.05


def _check_positive(name: str, value: float) -> None:
    """Raise ValueError unless ``value`` is a positive, finite number."""
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be a positive number")


class SimulationClock:
    """Calls a tick function again and again on its own thread."""

    def __init__(
        self,
        tick: Callable[[float], object],
        sim_seconds_per_tick: float = 15.0,
        real_tick_s: float = 1.0,
    ) -> None:
        """Prepare a stopped clock.

        Each tick advances simulated time by ``sim_seconds_per_tick`` and ticks
        start ``real_tick_s`` real seconds apart.
        """
        _check_positive("sim_seconds_per_tick", sim_seconds_per_tick)
        _check_positive("real_tick_s", real_tick_s)
        self._tick = tick
        self.sim_seconds_per_tick = sim_seconds_per_tick
        self._real_tick_s = real_tick_s
        self._ticks = 0
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._resumed = threading.Event()
        self._resumed.set()
        self._stop_requested = threading.Event()
        self._wake = threading.Event()

    # ---------------------------------------------------------------- state

    @property
    def real_tick_s(self) -> float:
        """Real seconds between the starts of two ticks."""
        return self._real_tick_s

    @property
    def ticks(self) -> int:
        """Number of ticks that finished."""
        return self._ticks

    @property
    def is_running(self) -> bool:
        """True while the clock thread is alive (also while paused)."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        """True after ``pause`` until ``resume``."""
        return not self._resumed.is_set()

    @property
    def error(self) -> BaseException | None:
        """The error that stopped the clock, or None."""
        return self._error

    # ---------------------------------------------------------------- control

    def start(self) -> None:
        """Start the clock thread (only once)."""
        if self._thread is not None:
            raise RuntimeError("the clock was already started")
        # daemon=True: a forgotten clock does not keep the program alive.
        self._thread = threading.Thread(target=self._run, name="simulation-clock", daemon=True)
        self._thread.start()

    def pause(self) -> None:
        """Stop ticking after the current tick; the thread stays alive."""
        self._resumed.clear()

    def resume(self) -> None:
        """Continue ticking after ``pause``."""
        self._resumed.set()

    def set_real_tick(self, real_tick_s: float) -> None:
        """Change the real time between ticks; takes effect at once."""
        _check_positive("real_tick_s", real_tick_s)
        self._real_tick_s = real_tick_s
        self._wake.set()

    def stop(self, timeout_s: float = 5.0) -> None:
        """Ask the thread to finish and wait up to ``timeout_s`` for it."""
        self._stop_requested.set()
        self._wake.set()
        self.join(timeout_s)

    def join(self, timeout_s: float) -> None:
        """Wait up to ``timeout_s`` for the thread to end."""
        if self._thread is not None:
            self._thread.join(timeout_s)

    # ---------------------------------------------------------------- thread

    def _run(self) -> None:
        """Body of the clock thread."""
        try:
            while not self._stop_requested.is_set():
                if not self._resumed.wait(timeout=_PAUSE_POLL_S):
                    continue  # paused: check again whether we should stop
                started = time.monotonic()
                self._tick(self.sim_seconds_per_tick)
                self._ticks += 1
                self._wait_for_next_tick(started)
        except Exception as error:
            self._error = error
            logger.exception("simulation clock stopped because a tick failed")

    def _wait_for_next_tick(self, started: float) -> None:
        """Sleep until the next tick is due, waking early on stop or a new interval."""
        while not self._stop_requested.is_set():
            # Recomputed each time, so a new interval counts immediately.
            remaining = started + self._real_tick_s - time.monotonic()
            if remaining <= 0.0:
                return
            self._wake.wait(remaining)
            self._wake.clear()
