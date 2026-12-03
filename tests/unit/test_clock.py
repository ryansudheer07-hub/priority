"""Tests for sim/clock.py: the thread that drives the simulation."""

import threading
import time

import pytest

from sim.clock import SimulationClock

WAIT_S = 5.0  # generous upper limit, so a slow CI machine does not fail the test


class CountingTick:
    """Counts ticks; can be told to fail or to signal after some ticks."""

    def __init__(self, fail_on: int | None = None) -> None:
        self.calls: list[float] = []
        self.threads: set[str] = set()
        self.fail_on = fail_on
        self.reached = threading.Event()
        self.target = 3

    def __call__(self, dt_s: float) -> None:
        self.calls.append(dt_s)
        self.threads.add(threading.current_thread().name)
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise RuntimeError("tick failed")
        if len(self.calls) >= self.target:
            self.reached.set()


def fast_clock(tick: CountingTick, **changes: float) -> SimulationClock:
    settings = {"sim_seconds_per_tick": 1.0, "real_tick_s": 0.001}  # one tick per real ms
    settings.update(changes)
    return SimulationClock(tick, **settings)


def test_clock_ticks_on_its_own_thread_with_the_tick_length() -> None:
    tick = CountingTick()
    clock = fast_clock(tick, sim_seconds_per_tick=2.5)
    clock.start()
    try:
        assert tick.reached.wait(WAIT_S)
        assert clock.is_running
    finally:
        clock.stop()
    assert set(tick.calls) == {2.5}
    assert tick.threads == {"simulation-clock"}
    assert clock.ticks == len(tick.calls)
    assert not clock.is_running


def test_pause_stops_ticks_and_resume_restarts_them() -> None:
    tick = CountingTick()
    clock = fast_clock(tick)
    clock.start()
    try:
        assert tick.reached.wait(WAIT_S)
        clock.pause()
        assert clock.is_paused
        time.sleep(0.05)  # let a tick that had already started finish
        count = len(tick.calls)
        time.sleep(0.1)
        assert len(tick.calls) == count
        tick.reached.clear()
        tick.target = count + 3
        clock.resume()
        assert not clock.is_paused
        assert tick.reached.wait(WAIT_S)
    finally:
        clock.stop()


def test_stop_returns_quickly_even_with_a_long_tick_interval() -> None:
    tick = CountingTick()
    tick.target = 1
    clock = SimulationClock(tick, real_tick_s=100.0)
    clock.start()
    assert tick.reached.wait(WAIT_S)
    started = time.monotonic()
    clock.stop()
    assert time.monotonic() - started < 2.0
    assert not clock.is_running


def test_stop_also_works_while_paused() -> None:
    clock = fast_clock(CountingTick())
    clock.start()
    clock.pause()
    clock.stop()
    assert not clock.is_running


def test_a_failing_tick_stops_the_clock_and_is_reported() -> None:
    tick = CountingTick(fail_on=2)
    clock = fast_clock(tick)
    clock.start()
    clock.join(WAIT_S)
    assert not clock.is_running
    assert isinstance(clock.error, RuntimeError)
    assert len(tick.calls) == 2
    assert clock.ticks == 1  # only finished ticks count


def test_healthy_clock_has_no_error() -> None:
    clock = fast_clock(CountingTick())
    assert clock.error is None
    assert not clock.is_running


def test_clock_cannot_be_started_twice() -> None:
    clock = fast_clock(CountingTick())
    clock.start()
    try:
        with pytest.raises(RuntimeError, match="already"):
            clock.start()
    finally:
        clock.stop()


def test_stopping_a_clock_that_never_started_is_harmless() -> None:
    fast_clock(CountingTick()).stop()


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_tick_lengths_must_be_positive(bad: float) -> None:
    with pytest.raises(ValueError, match="sim_seconds_per_tick"):
        SimulationClock(CountingTick(), sim_seconds_per_tick=bad)
    with pytest.raises(ValueError, match="real_tick_s"):
        SimulationClock(CountingTick(), real_tick_s=bad)
    with pytest.raises(ValueError, match="real_tick_s"):
        fast_clock(CountingTick()).set_real_tick(bad)


def test_defaults_follow_the_spec() -> None:
    clock = SimulationClock(CountingTick())
    assert clock.sim_seconds_per_tick == 15.0
    assert clock.real_tick_s == 1.0


def test_tick_interval_can_change_while_running() -> None:
    tick = CountingTick()
    tick.target = 1
    clock = SimulationClock(tick, real_tick_s=100.0)
    clock.start()
    try:
        assert tick.reached.wait(WAIT_S)  # first tick is immediate, then 100 s wait
        tick.reached.clear()
        tick.target = 4
        clock.set_real_tick(0.001)  # wakes the waiting thread
        assert clock.real_tick_s == 0.001
        assert tick.reached.wait(WAIT_S)
    finally:
        clock.stop()
