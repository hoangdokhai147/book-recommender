"""The sliding window itself, with time passed in rather than slept through."""

import threading
import time
from collections import OrderedDict, deque

import pytest

from backend.core.rate_limit import SlidingWindowLimiter


def limiter(**kwargs) -> SlidingWindowLimiter:
    return SlidingWindowLimiter(**{"limit": 3, "window_seconds": 60.0, **kwargs})


def test_hits_up_to_the_limit_are_allowed():
    rl = limiter()

    assert [rl.hit("a", 0.0) for _ in range(3)] == [None, None, None]


def test_the_next_hit_is_refused_with_the_wait_until_the_window_opens():
    rl = limiter()
    for _ in range(3):
        rl.hit("a", 10.0)

    # The oldest hit was at t=10, so the window frees up at t=70.
    assert rl.hit("a", 40.0) == pytest.approx(30.0)


def test_a_refused_hit_does_not_push_the_window_forward():
    """Otherwise a client that keeps hammering never gets back in."""
    rl = limiter()
    for _ in range(3):
        rl.hit("a", 0.0)

    rl.hit("a", 30.0)  # refused
    rl.hit("a", 50.0)  # refused

    # Still measured from the original hits, so it opens at t=60, not later.
    assert rl.hit("a", 59.0) == pytest.approx(1.0)
    assert rl.hit("a", 61.0) is None


def test_the_window_slides():
    rl = limiter()
    for _ in range(3):
        rl.hit("a", 0.0)

    assert rl.hit("a", 60.1) is None


def test_a_hit_exactly_one_window_old_has_expired():
    rl = limiter(limit=1)
    rl.hit("a", 0.0)

    assert rl.hit("a", 60.0) is None


def test_keys_are_counted_separately():
    rl = limiter(limit=1)
    rl.hit("a", 0.0)

    assert rl.hit("b", 0.0) is None
    assert rl.hit("a", 0.0) is not None


def test_stale_keys_are_dropped_so_memory_stays_bounded():
    rl = limiter(limit=1, max_keys=2)

    for i in range(50):
        rl.hit(f"ip-{i}", float(i) * 100)  # each one window apart

    assert rl.tracked_keys <= 2


def test_the_active_key_survives_eviction():
    """Evicting whoever is hammering us would reset their count."""
    rl = limiter(limit=5, max_keys=2)
    rl.hit("busy", 0.0)
    rl.hit("busy", 1.0)
    for i in range(10):
        rl.hit(f"passing-{i}", 2.0)

    # Its two hits are still counted, so it has 3 of 5 left, not 5.
    assert [rl.hit("busy", 3.0) for _ in range(3)] == [None, None, None]
    assert rl.hit("busy", 3.0) is not None


@pytest.mark.parametrize(
    "kwargs",
    [{"limit": 0}, {"window_seconds": 0}, {"window_seconds": -1}, {"max_keys": 0}],
)
def test_a_nonsense_configuration_is_refused_at_construction(kwargs):
    with pytest.raises(ValueError):
        limiter(**kwargs)


def test_reset_forgets_everything():
    rl = limiter(limit=1)
    rl.hit("a", 0.0)
    rl.reset()

    assert rl.hit("a", 0.0) is None
    assert rl.tracked_keys == 1


class PausingHits(deque):
    """One key's hit history, made to pause at `hit`'s decision point.

    `hit` decides with `len(hits) >= self.limit` and then appends. Pausing
    inside `__len__` holds every thread at exactly that comparison, which
    turns a race the GIL usually hides into a certainty: without the lock each
    thread reads a count below the limit and appends anyway. That is how 20
    simultaneous searches got 17 through a limit of 15 on production.
    """

    def __len__(self) -> int:
        # Read first, then pause: the count a thread decides on must be the
        # one it read *before* the others appended. Pausing first would only
        # delay a fresh read, which races no more than the real code does.
        count = super().__len__()
        time.sleep(0.005)
        return count


def test_threads_arriving_together_cannot_overshoot_the_limit():
    """The endpoints are sync `def`, so FastAPI calls this from a threadpool.

    Single-threaded tests cannot see this: every one of them calls `hit` to
    completion before the next call starts, which is the one scenario where
    the missing lock did not matter.
    """
    limiter = SlidingWindowLimiter(limit=5, window_seconds=60.0)
    limiter._hits = OrderedDict({"one-caller": PausingHits()})
    threads_n = 15
    barrier = threading.Barrier(threads_n)
    allowed: list[int] = []

    def attempt() -> None:
        barrier.wait()
        if limiter.hit("one-caller", time.monotonic()) is None:
            allowed.append(1)  # list.append is atomic; the limiter is the subject

    threads = [threading.Thread(target=attempt) for _ in range(threads_n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(allowed) == 5
    assert limiter.tracked_keys == 1
