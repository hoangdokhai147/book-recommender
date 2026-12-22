"""A per-key sliding window, held in this process's memory.

No Redis: Render Free runs exactly one instance, so a shared store would add a
service, another free tier to watch and another way to fail, to protect roughly
a hundred users. The cost of that choice is explicit -- a second instance would
each keep their own counts, so the effective limit would double.
"""

import threading
from collections import OrderedDict, deque

# A flood from many addresses evicts entries faster than they expire. Per-key
# limiting cannot survive that by design; the cap is here so the limiter cannot
# become the memory leak that takes the 512 MB instance down on its own.
DEFAULT_MAX_KEYS = 10_000


class SlidingWindowLimiter:
    """Allow `limit` hits per `window_seconds` for each key."""

    def __init__(
        self,
        *,
        limit: int,
        window_seconds: float,
        max_keys: int = DEFAULT_MAX_KEYS,
    ) -> None:
        if limit < 1 or window_seconds <= 0 or max_keys < 1:
            raise ValueError("limit, window_seconds and max_keys must be positive")
        self.limit = limit
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        # The endpoints are sync `def`, so FastAPI runs them in a threadpool
        # and several threads call hit() at once. Read-then-write on _hits is
        # not atomic across those threads: measured on production without this
        # lock, 20 simultaneous searches got 17 through a limit of 15, because
        # two threads each saw a count below the limit before either appended.
        # Uncontended it costs microseconds, which is nothing beside the
        # embedding this guards.
        self._lock = threading.Lock()

    def hit(self, key: str, now: float) -> float | None:
        """Record one hit. Return None when allowed, else seconds to wait.

        The returned wait is until the oldest hit in the window expires, so a
        caller that obeys it is let straight back in rather than guessing.
        """
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                hits = deque()
                self._hits[key] = hits
            self._hits.move_to_end(key)

            cutoff = now - self.window_seconds
            while hits and hits[0] <= cutoff:
                hits.popleft()

            if len(hits) >= self.limit:
                # Refusing does not count as a hit: a client hammering a closed
                # door would otherwise push its own window forward forever.
                return max(0.0, hits[0] + self.window_seconds - now)

            hits.append(now)
            self._evict(now)
            return None

    def _evict(self, now: float) -> None:
        """Make room, losing as little enforcement as possible. Call holding
        the lock: it both reads and deletes while iterating `_hits`.

        Plain LRU would be wrong here: the key nearest its limit is the one
        whose count matters most, and dropping it hands that caller a free
        reset. So keys are dropped cheapest-first -- fewest hits, then least
        recently seen -- which means a caller must fill the table with keys
        that are *themselves* at the limit before they can displace anyone.
        """
        if len(self._hits) <= self.max_keys:
            return
        cutoff = now - self.window_seconds
        for key in [
            k for k, hits in self._hits.items() if not hits or hits[-1] <= cutoff
        ]:
            del self._hits[key]

        over = len(self._hits) - self.max_keys
        if over <= 0:
            return
        # The dict is in least-recently-seen order, and sorted() is stable, so
        # equal counts keep that order.
        for key in sorted(self._hits, key=lambda k: len(self._hits[k]))[:over]:
            del self._hits[key]

    def reset(self) -> None:
        """Forget every key. For tests, and for nothing else."""
        with self._lock:
            self._hits.clear()

    @property
    def tracked_keys(self) -> int:
        return len(self._hits)
