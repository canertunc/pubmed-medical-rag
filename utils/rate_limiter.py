"""
Token-bucket rate limiter.
Single Responsibility: throttles outgoing requests, nothing else.
"""
import time
from threading import Lock


class RateLimiter:
    """
    Ensures at most `requests_per_second` calls proceed per second.
    Thread-safe via a lock — safe for concurrent use if needed later.
    """

    def __init__(self, requests_per_second: float) -> None:
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")
        self._min_interval: float = 1.0 / requests_per_second
        self._last_call: float = 0.0
        self._lock = Lock()

    def acquire(self) -> None:
        """Block until the next request slot is available."""
        with self._lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    # Convenience: use as context manager
    def __enter__(self) -> "RateLimiter":
        self.acquire()
        return self

    def __exit__(self, *_) -> None:
        pass
