from __future__ import annotations

import math
from collections import deque


class SpatialProgressMonitor:
    """Track continuous time spent within a radius of an accepted position.

    Callers own game-specific telemetry trust, movement intent and safety.
    Missing samples and discontinuous time break the observation window.
    Movement is measured relative to an anchor, not the previous frame, so
    slow legitimate travel accumulates and small coordinate jitter does not.
    """

    def __init__(self, *, radius: float, max_gap_seconds: float) -> None:
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive")
        if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be finite and positive")
        self.radius = radius
        self.max_gap_seconds = max_gap_seconds
        self.reset()

    def reset(self) -> None:
        self.anchor: tuple[float, float, float] | None = None
        self.since: float | None = None
        self.last_at: float | None = None

    def observe(
        self, position: tuple[float, float, float] | None, now: float
    ) -> float | None:
        if position is None or not math.isfinite(now) or not all(
            math.isfinite(value) for value in position
        ):
            self.reset()
            return None
        if (
            self.anchor is None
            or self.last_at is None
            or now <= self.last_at
            or now - self.last_at > self.max_gap_seconds
            or math.dist(self.anchor, position) >= self.radius
        ):
            self.anchor = position
            self.since = now
        self.last_at = now
        return self.since


class SpatialRouteCycleMonitor:
    """Detect repeated short spatial routes with bounded history.

    Only meaningful cell transitions count; stationary observations and
    boundary jitter cannot manufacture a route. The caller decides whether
    a repeated route is undesirable in the current objective.
    """

    def __init__(self, *, cell_size: float, max_gap_seconds: float, max_period: int = 6) -> None:
        if not math.isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be finite and positive")
        if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be finite and positive")
        if max_period < 2:
            raise ValueError("max_period must be at least two")
        self.cell_size = cell_size
        self.max_gap_seconds = max_gap_seconds
        self.max_period = max_period
        self.cells: deque[tuple[int, int, int]] = deque(maxlen=2 * max_period)
        self.reset()

    def reset(self) -> None:
        self.cells.clear()
        self.anchor: tuple[float, float, float] | None = None
        self.last_at: float | None = None
        self.period = 0

    def observe(self, position: tuple[float, float, float] | None, now: float) -> int:
        if position is None or not math.isfinite(now) or not all(
            math.isfinite(value) for value in position
        ):
            self.reset()
            return 0
        if self.last_at is not None and (
            now <= self.last_at or now - self.last_at > self.max_gap_seconds
        ):
            self.reset()
        self.last_at = now
        cell = tuple(math.floor(value / self.cell_size) for value in position)
        if self.cells and (
            cell == self.cells[-1]
            or math.dist(self.anchor, position) < self.cell_size * 0.5
        ):
            return self.period
        self.cells.append(cell)
        self.anchor = position
        self.period = 0
        history = list(self.cells)
        for period in range(2, min(self.max_period, len(history) // 2) + 1):
            if history[-period:] == history[-2 * period:-period]:
                self.period = period
                break
        return self.period
