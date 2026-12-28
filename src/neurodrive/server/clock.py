"""A thread that wakes the event loop at a deadline, with a 1 ms timer (limitation L12.13, ADR-145).

Why a thread. A live session must send a frame every 33.3 ms. asyncio's own sleeps on Windows can
only end on the system clock's steps of 15.625 ms, so a ticker that sleeps there wakes every
31.25 ms: one wake in 16 finds no frame due, and every half second one wait between frames is
62.5 ms. Since Python 3.11, ``time.sleep`` on Windows uses a high-resolution timer (about 1 ms),
but only outside asyncio. So the waiting is done here, in a thread, and only the wake-up is handed
to the event loop. The thread never touches the session: the event loop alone runs it, so commands
and simulation steps still never interleave.

How it is used. The event loop sets a deadline (a ``time.perf_counter()`` time, or None for "no
frame is coming", e.g. while paused). The thread sleeps until the deadline plus ``margin``, calls
``wake`` once and forgets the deadline: it waits for the next one. So it wakes once per deadline,
never by itself, and never twice within ``min_gap``; it cannot spin. It sleeps in pieces of at most
``slice_s``, so a deadline moved earlier (a faster speed) is noticed within that time.
"""

import threading
import time
from collections.abc import Callable

MARGIN_S = 0.0005  # sleep this much past the deadline, so the session surely owes the frame
SLICE_S = 0.010  # the longest single sleep: how soon a deadline moved earlier is noticed
MIN_GAP_S = 0.001  # never wake twice within this time, whatever deadlines are set


class DeadlineTicker:
    """Call ``wake`` (from this thread) once at each deadline handed to :meth:`set`.

    ``wake`` must be safe to call from another thread, e.g. ``loop.call_soon_threadsafe(...)``.
    ``clock`` and ``sleep`` are ``time.perf_counter`` and ``time.sleep``; tests may replace them.
    """

    def __init__(
        self,
        wake: Callable[[], None],
        *,
        margin: float = MARGIN_S,
        slice_s: float = SLICE_S,
        min_gap: float = MIN_GAP_S,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        name: str = "live-ticker",
    ) -> None:
        self._wake = wake
        self._margin = margin
        self._slice = slice_s
        self._min_gap = min_gap
        self._clock = clock
        self._sleep = sleep
        self._changed = threading.Condition()
        self._deadline: float | None = None
        self._closed = False
        self._last_wake = float("-inf")
        self.wakes = 0  # how many times ``wake`` was called (for tests and checks)
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def set(self, deadline: float | None) -> None:
        """Wake at ``deadline`` (``clock`` seconds; one in the past: now); None: not at all."""
        with self._changed:
            if deadline == self._deadline:
                return
            self._deadline = deadline
            self._changed.notify()

    def close(self, timeout: float = 1.0) -> None:
        """Stop the thread (it ends within one sleep slice) and wait for it."""
        with self._changed:
            self._closed = True
            self._changed.notify()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def _run(self) -> None:
        while True:
            with self._changed:
                # No deadline: wait for one without any timer (nothing is due while paused).
                while self._deadline is None and not self._closed:
                    self._changed.wait()
                if self._closed:
                    return
                target = max(self._deadline + self._margin, self._last_wake + self._min_gap)
                left = target - self._clock()
                if left <= 0:
                    self._deadline = None  # this deadline is served: wait for the next one
                    self._last_wake = self._clock()
            if left > 0:
                self._sleep(min(left, self._slice))  # then look again: the deadline may have moved
                continue
            self.wakes += 1
            self._wake()
