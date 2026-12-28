"""Tests for the deadline ticker (limitation L12.13, ADR-145): a thread waking once per deadline.

Two kinds: with a pretend clock, whose sleeps move time forward by exactly the amount asked, the
thread's decisions are checked step by step; with the real clock, only what holds on any machine
under load (never early, never twice for one deadline, nothing while there is no deadline).
"""

import threading
import time

import pytest

from neurodrive.server.clock import MARGIN_S, MIN_GAP_S, SLICE_S, DeadlineTicker


class PretendClock:
    """A clock that moves only when the ticker sleeps; every sleep is recorded."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []
        self.lock = threading.Lock()

    def clock(self) -> float:
        with self.lock:
            return self.now

    def sleep(self, seconds: float) -> None:
        with self.lock:
            self.sleeps.append(seconds)
            self.now += seconds
        time.sleep(0)  # let the test thread run


def pretend_ticker(pretend: PretendClock, woken: list[float]) -> DeadlineTicker:
    """A ticker on the pretend clock that records the pretend time of every wake."""
    return DeadlineTicker(
        lambda: woken.append(pretend.clock()), clock=pretend.clock, sleep=pretend.sleep
    )


def wait_for(condition, seconds: float = 2.0) -> None:
    end = time.perf_counter() + seconds
    while not condition():
        assert time.perf_counter() < end, "timed out"
        time.sleep(0.001)


def test_it_wakes_once_just_after_the_deadline_and_then_waits_for_the_next():
    pretend = PretendClock()
    woken: list[float] = []
    ticker = pretend_ticker(pretend, woken)
    try:
        ticker.set(100.0333)
        wait_for(lambda: len(woken) == 1)
        # Never before the deadline plus the margin; the sleeps were no longer than a slice.
        assert woken[0] == pytest.approx(100.0333 + MARGIN_S, abs=1e-9)
        assert max(pretend.sleeps) <= SLICE_S + 1e-12
        time.sleep(0.05)
        assert len(woken) == 1  # the deadline is served: no second wake without a new one
        ticker.set(100.0667)
        wait_for(lambda: len(woken) == 2)
        assert woken[1] == pytest.approx(100.0667 + MARGIN_S, abs=1e-9)
    finally:
        ticker.close()
    assert not ticker.alive


def test_without_a_deadline_it_never_wakes_and_never_sleeps():
    pretend = PretendClock()
    woken: list[float] = []
    ticker = DeadlineTicker(lambda: woken.append(1.0), clock=pretend.clock, sleep=pretend.sleep)
    time.sleep(0.05)
    ticker.set(None)
    time.sleep(0.05)
    assert woken == [] and pretend.sleeps == []  # paused: no timer at all, not even a slow one
    ticker.close()
    assert not ticker.alive


def test_a_deadline_moved_earlier_is_kept_within_one_slice():
    pretend = PretendClock()
    woken: list[float] = []
    moved = threading.Event()

    def sleep(seconds: float) -> None:
        pretend.sleep(seconds)
        if not moved.is_set():  # after the first slice of a long wait, a faster speed is chosen
            moved.set()
            ticker.set(100.002)

    ticker = DeadlineTicker(lambda: woken.append(pretend.clock()), clock=pretend.clock, sleep=sleep)
    try:
        ticker.set(100.5)
        wait_for(lambda: len(woken) == 1)
        # It woke at the end of that first slice (the new deadline had passed), not at 100.5.
        assert woken[0] == pytest.approx(100.0 + SLICE_S, abs=1e-9)
    finally:
        ticker.close()


def test_deadlines_in_the_past_wake_at_most_once_per_min_gap():
    pretend = PretendClock()
    woken: list[float] = []
    ticker = pretend_ticker(pretend, woken)
    try:
        for k in range(5):  # a loop that hands it "now" again and again cannot make it spin
            ticker.set(float("-inf") if k % 2 == 0 else 0.0)
            wait_for(lambda k=k: len(woken) == k + 1)
        gaps = [b - a for a, b in zip(woken, woken[1:], strict=False)]
        assert all(gap >= MIN_GAP_S - 1e-9 for gap in gaps)
    finally:
        ticker.close()


def test_the_same_deadline_set_twice_wakes_once():
    pretend = PretendClock()
    woken: list[float] = []
    ticker = pretend_ticker(pretend, woken)
    try:
        ticker.set(100.01)
        ticker.set(100.01)
        wait_for(lambda: len(woken) == 1)
        time.sleep(0.05)
        assert len(woken) == 1
    finally:
        ticker.close()


def test_close_ends_a_thread_that_waits_or_sleeps():
    for deadline in (None, time.perf_counter() + 60.0):
        ticker = DeadlineTicker(lambda: None)
        ticker.set(deadline)
        time.sleep(0.02)
        began = time.perf_counter()
        ticker.close()
        assert not ticker.alive and time.perf_counter() - began < 0.5


def test_with_the_real_clock_it_is_never_early_and_wakes_once_per_deadline():
    woken: list[float] = []
    ticker = DeadlineTicker(lambda: woken.append(time.perf_counter()))
    try:
        deadlines = []
        for _ in range(10):
            deadline = time.perf_counter() + 1 / 30
            deadlines.append(deadline)
            ticker.set(deadline)
            count = len(deadlines)
            wait_for(lambda count=count: len(woken) == count)
        lateness = [w - d for w, d in zip(woken, deadlines, strict=True)]
        assert min(lateness) >= MARGIN_S - 1e-6  # never before the deadline and its margin
        # Late by a few ms at most on an idle machine; a loaded test machine may be slower.
        assert sorted(lateness)[len(lateness) // 2] < 0.015
    finally:
        ticker.close()
