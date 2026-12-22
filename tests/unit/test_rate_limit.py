"""The sliding window itself, with time passed in rather than slept through."""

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
