from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .spatial_calibration import MovementCalibration, MovementSample


@dataclass(frozen=True)
class MovementOrientation:
    radians: float
    max_relative_error: float
    observations: int
    sampled_at: float


class MovementOrientationTracker:
    """Estimate a local rotation of a reviewed reference movement transform.

    This is an effective movement frame, not a measured camera yaw. Callers
    must supply grounded, unobstructed, input-aligned observations and invalidate
    the continuity token on any context change. Never grants controller authority.
    """

    def __init__(
        self, reference: MovementCalibration, *, window_seconds: float = 4.0,
        max_age: float = 1.0, max_relative_error: float = 0.25,
        max_angle_difference: float = math.radians(15),
    ) -> None:
        if (
            not all(math.isfinite(v) and v > 0 for v in (
                window_seconds, max_age, max_relative_error, max_angle_difference,
            ))
            or max_age > window_seconds or max_relative_error >= 1
            or max_angle_difference >= math.pi / 2
        ):
            raise ValueError("invalid orientation limits")
        matrix = np.asarray(reference.matrix, dtype=float)
        if matrix.shape != (2, 2) or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 4:
            raise ValueError("invalid reference transform")
        self.reference = matrix.copy()
        self.window_seconds = window_seconds
        self.max_age = max_age
        self.max_relative_error = max_relative_error
        self.max_angle_difference = max_angle_difference
        self.samples: deque = deque(maxlen=8)
        self.reset()

    def reset(self) -> None:
        self.samples.clear()
        self.token: tuple[str, int] | None = None
        self.last_end: float | None = None
        self.estimate: MovementOrientation | None = None

    @staticmethod
    def _rotation(angle: float) -> np.ndarray:
        c, s = math.cos(angle), math.sin(angle)
        return np.array(((c, -s), (s, c)))

    def observe(
        self, sample: MovementSample, *, ended_at: float, token: tuple[str, int],
    ) -> MovementOrientation | None:
        try:
            stick, velocity = sample.vectors()
            if not math.isfinite(ended_at):
                raise ValueError("invalid time")
        except (ValueError, TypeError, OverflowError):
            self.reset()
            return None
        start = ended_at - sample.seconds
        if self.token != token or (
            self.last_end is not None and (
                start < self.last_end - 1e-9 or start - self.last_end > self.max_age
            )
        ):
            self.reset()
        self.token = token
        self.last_end = ended_at
        expected = self.reference @ np.asarray(stick)
        observed = np.asarray(velocity)
        a, b = float(np.linalg.norm(expected)), float(np.linalg.norm(observed))
        if min(a, b) < 1e-6 or abs(a - b) / b > self.max_relative_error:
            self.reset()
            return None
        angle = math.atan2(
            float(expected[0] * observed[1] - expected[1] * observed[0]),
            float(expected @ observed),
        )
        # A disagreement invalidates the previous rotation immediately. Start
        # collecting a new orientation; a single sample never establishes one.
        if self.samples and any(
            abs(math.remainder(angle - row[3], 2 * math.pi)) > self.max_angle_difference
            for row in self.samples
            if ended_at - row[0] <= self.window_seconds
        ):
            self.samples.clear()
            self.estimate = None
        self.samples.append((ended_at, expected, observed, angle))
        while self.samples and ended_at - self.samples[0][0] > self.window_seconds:
            self.samples.popleft()
        self.estimate = None
        if len(self.samples) < 2:
            return None
        expected_rows = np.asarray([row[1] for row in self.samples])
        observed_rows = np.asarray([row[2] for row in self.samples])
        # Two independent directions are necessary: a wall or slope can
        # redirect a single movement direction without any camera rotation.
        unit_expected = expected_rows / np.linalg.norm(expected_rows, axis=1)[:, None]
        if np.linalg.matrix_rank(unit_expected) != 2 or np.linalg.cond(unit_expected) > 4:
            return None
        cross = np.sum(expected_rows[:, 0] * observed_rows[:, 1] - expected_rows[:, 1] * observed_rows[:, 0])
        dot = np.sum(expected_rows * observed_rows)
        fitted = math.atan2(float(cross), float(dot))
        predicted = expected_rows @ self._rotation(fitted).T
        errors = np.linalg.norm(predicted - observed_rows, axis=1) / np.linalg.norm(observed_rows, axis=1)
        worst = float(errors.max())
        if worst > self.max_relative_error:
            return None
        self.estimate = MovementOrientation(fitted, worst, len(self.samples), ended_at)
        return self.estimate

    def current(self, now: float, *, token: tuple[str, int]) -> MovementOrientation | None:
        if (
            self.estimate is None or token != self.token or not math.isfinite(now)
            or not 0 <= now - self.estimate.sampled_at <= self.max_age
        ):
            return None
        return self.estimate

    def suggest(
        self, direction: tuple[float, float], *, now: float, token: tuple[str, int],
        magnitude: float = 0.6,
    ) -> tuple[float, float] | None:
        estimate = self.current(now, token=token)
        if estimate is None:
            return None
        transform = self._rotation(estimate.radians) @ self.reference
        calibration = MovementCalibration(
            tuple(tuple(float(v) for v in row) for row in transform),
            float(np.linalg.cond(transform)), 0.0,
            estimate.max_relative_error, estimate.max_relative_error,
        )
        return calibration.suggest(direction, magnitude=magnitude)
