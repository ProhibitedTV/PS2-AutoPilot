from __future__ import annotations

import math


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
