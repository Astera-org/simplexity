"""Loop instrumentation independent of the model, objective and logging backend."""

import math
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from time import perf_counter


class TrainingProgress:
    """Accumulate resource increments and exclusive elapsed time for named phases."""

    def __init__(self, clock: Callable[[], float] = perf_counter, synchronize: Callable[[], None] | None = None):
        self._clock = clock
        self._synchronize = synchronize
        self._start = clock()
        self._active = False
        self.seconds: dict[str, float] = defaultdict(float)
        self.counters: dict[str, float] = {}

    @property
    def elapsed(self) -> float:
        """Return elapsed wall seconds since construction, including unmeasured phases."""
        return self._clock() - self._start

    def advance(self, name: str, increment: float) -> None:
        """Record completed work. The caller defines the counter's units."""
        if not math.isfinite(increment) or increment < 0:
            raise ValueError("A resource increment must be finite and nonnegative")
        self.counters[name] = self.counters.get(name, 0) + increment

    @contextmanager
    def measure(self, phase: str) -> Iterator[None]:
        """Time a phase, optionally waiting for outstanding device work at its boundaries."""
        if self._active:
            raise RuntimeError("Timed phases must not overlap")
        if self._synchronize is not None:
            self._synchronize()
        start = self._clock()
        self._active = True
        try:
            yield
        finally:
            self._active = False
            if self._synchronize is not None:
                self._synchronize()
            self.seconds[phase] += self._clock() - start


class WindowedSlope:
    """Least-squares slope of the last full window against increasing resource use."""

    def __init__(self, window: int):
        if window < 2:
            raise ValueError("Slope requires at least two points")
        self._window = window
        self._points: deque[tuple[float, float]] = deque(maxlen=window)

    def reset(self) -> None:
        """Discard observations when the comparison regime changes."""
        self._points.clear()

    def observe(self, resource: float, value: float) -> float | None:
        """Add a finite observation and return its rolling slope when the window is full."""
        if not math.isfinite(resource) or not math.isfinite(value):
            raise ValueError("Slope observations must be finite")
        if self._points and resource <= self._points[-1][0]:
            raise ValueError("Resource coordinates must increase")
        self._points.append((resource, value))
        if len(self._points) < self._window:
            return None
        xs, ys = zip(*self._points, strict=True)
        x_mean = sum(xs) / len(xs)
        y_mean = sum(ys) / len(ys)
        xx = sum((x - x_mean) ** 2 for x in xs)
        return sum((x - x_mean) * (y - y_mean) for x, y in self._points) / xx


def learning_rate_changes(before: Mapping[str, float], after: Mapping[str, float]) -> dict[str, tuple[float, float]]:
    """Report parameter groups whose effective LR changed at this scheduler call."""
    if before.keys() != after.keys():
        raise ValueError("Learning-rate groups changed during a scheduler call")
    return {name: (previous, after[name]) for name, previous in before.items() if previous != after[name]}
