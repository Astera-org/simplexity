"""Tests for opt-in training-loop instrumentation."""

import math

import pytest

from simplexity.metrics.training_progress import TrainingProgress, WindowedSlope, learning_rate_changes


def test_phase_clock_and_counters() -> None:
    """Exclude inter-phase time from phase totals and include it in elapsed time."""
    now = [0.0]
    sync_at = []
    progress = TrainingProgress(lambda: now[0], lambda: sync_at.append(now[0]))
    for _step in range(2):
        with progress.measure("train"):
            now[0] += 2
            with pytest.raises(RuntimeError), progress.measure("nested"):
                pass
        progress.advance("examples", 4)
        now[0] += 1

    def fail_checkpoint() -> None:
        now[0] += 3
        raise LookupError

    with pytest.raises(LookupError), progress.measure("checkpoint"):
        fail_checkpoint()
    assert progress.elapsed == 9
    assert progress.seconds == {"train": 4.0, "checkpoint": 3.0}
    assert progress.counters == {"examples": 8}
    assert sync_at == [0, 2, 3, 5, 6, 9]
    for value in (-1.0, math.nan):
        with pytest.raises(ValueError, match="increment"):
            progress.advance("examples", value)


def test_slope_window_and_reset() -> None:
    """Regress against actual resource spacing and require a new window after reset."""
    with pytest.raises(ValueError, match="two points"):
        WindowedSlope(1)
    trend = WindowedSlope(3)
    assert trend.observe(100, 9) is None
    assert trend.observe(110, 7) is None
    assert trend.observe(135, 2) == pytest.approx(-0.2)
    assert trend.observe(150, -1) == pytest.approx(-0.2)
    with pytest.raises(ValueError, match="increase"):
        trend.observe(150, -2)
    with pytest.raises(ValueError, match="finite"):
        trend.observe(160, math.inf)
    trend.reset()
    assert trend.observe(200, 1) is None


def test_scheduler_events_include_only_changed_groups() -> None:
    """Compare effective rates around a call independently of scheduler internals."""
    before = {"group_0": 0.01, "group_1": 0.02}
    assert not learning_rate_changes(before, before)
    assert learning_rate_changes(before, {**before, "group_1": 0.01}) == {"group_1": (0.02, 0.01)}
    with pytest.raises(ValueError, match="groups"):
        learning_rate_changes(before, {"group_1": 0.02})
