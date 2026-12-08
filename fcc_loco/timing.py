"""Exclusive wall-clock time per named stage, collected by wrapping functions."""

import functools
import time
from collections import Counter, defaultdict
from contextlib import contextmanager


class Stopwatch:
    """A stage nested in another is not counted twice, so the stages add up to at most the total."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = defaultdict(float)
        self.calls: Counter[str] = Counter()
        self._children: list[float] = []

    @contextmanager
    def stage(self, name: str):
        self._children.append(0.0)
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.seconds[name] += elapsed - self._children.pop()
            self.calls[name] += 1
            if self._children:
                self._children[-1] += elapsed

    def wrap(self, name: str, func):
        @functools.wraps(func)
        def timed(*args, **kwargs):
            with self.stage(name):
                return func(*args, **kwargs)

        return timed


@contextmanager
def patched(obj, attribute: str, value):
    original = getattr(obj, attribute)
    setattr(obj, attribute, value)
    try:
        yield
    finally:
        setattr(obj, attribute, original)
