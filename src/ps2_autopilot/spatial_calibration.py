from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class MovementSample:
    """One controlled, fixed-camera, grounded movement interval.

    Coordinates are world X/Z displacements, not screen pixels. Stick inputs
    and elapsed time must describe the same interval. The caller is responsible
    for verifying game identity, camera continuity, contact and input ownership.
    """

    stick: tuple[float, float]
    displacement: tuple[float, float]
    seconds: float

    def vectors(self) -> tuple[tuple[float, float], tuple[float, float]]:
        if (
            len(self.stick) != 2 or len(self.displacement) != 2
            or not all(math.isfinite(v) for v in (*self.stick, *self.displacement, self.seconds))
            or not 0.1 <= self.seconds <= 2.0
            or not 0.25 <= math.hypot(*self.stick) <= 1.000001
        ):
            raise ValueError("invalid movement interval")
        return self.stick, tuple(v / self.seconds for v in self.displacement)


@dataclass(frozen=True)
class MovementCalibration:
    """Local linear velocity transform; never valid across arbitrary camera turns."""

    matrix: tuple[tuple[float, float], tuple[float, float]]
    condition: float
    training_error: float
    validation_error: float
    max_validation_error: float

    def suggest(self, direction: tuple[float, float], *, magnitude: float = 0.6) -> tuple[float, float]:
        """Return bounded advisory stick coordinates for a desired world X/Z direction."""
        if (
            len(direction) != 2 or not all(math.isfinite(v) for v in direction)
            or not math.isfinite(magnitude) or not 0 <= magnitude <= 1
        ):
            raise ValueError("invalid steering request")
        if math.hypot(*direction) <= 1e-9 or magnitude == 0:
            return (0.0, 0.0)
        vector = np.linalg.solve(np.asarray(self.matrix), np.asarray(direction))
        vector *= magnitude / np.linalg.norm(vector)
        return float(vector[0]), float(vector[1])


def _arrays(samples: list[MovementSample]) -> tuple[np.ndarray, np.ndarray]:
    values = [sample.vectors() for sample in samples]
    return (
        np.asarray([v[0] for v in values], dtype=float),
        np.asarray([v[1] for v in values], dtype=float),
    )


def _errors(inputs: np.ndarray, outputs: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    predicted = inputs @ matrix.T
    # Per-interval relative velocity error rejects stationary/blocked trials
    # rather than averaging away one bad directional prediction.
    return np.linalg.norm(predicted - outputs, axis=1) / np.maximum(
        np.linalg.norm(outputs, axis=1), 1e-6,
    )


def fit_movement_calibration(
    training: list[MovementSample], validation: list[MovementSample],
    *, max_condition: float = 4.0, max_relative_error: float = 0.25,
) -> MovementCalibration:
    """Fit two axes and reject ill-conditioned or poorly predicted observations.

    Separate training and validation intervals are required. This is a local
    fixed-camera model, not proof that a game's controls are globally linear.
    """
    if (
        not math.isfinite(max_condition) or max_condition < 1.0
        or not math.isfinite(max_relative_error) or not 0 < max_relative_error < 1
        or len(training) < 4 or len(validation) < 2
        or any(sample in training for sample in validation)
    ):
        raise ValueError("independent training and validation intervals required")
    x, y = _arrays(training)
    vx, vy = _arrays(validation)
    # Both sets must exercise independent stick axes; repeated forward samples
    # cannot establish how lateral input maps into the world.
    if any(np.linalg.matrix_rank(a) != 2 or np.linalg.cond(a) > max_condition for a in (x, vx)):
        raise ValueError("movement samples do not span both stick axes")
    matrix = np.linalg.lstsq(x, y, rcond=None)[0].T
    condition = float(np.linalg.cond(matrix))
    if not np.isfinite(condition) or condition > max_condition:
        raise ValueError("movement transform is singular or ill-conditioned")
    training_errors = _errors(x, y, matrix)
    validation_errors = _errors(vx, vy, matrix)
    if max(float(training_errors.max()), float(validation_errors.max())) > max_relative_error:
        raise ValueError("movement prediction exceeds error budget")
    return MovementCalibration(
        matrix=tuple(tuple(float(v) for v in row) for row in matrix),
        condition=condition,
        training_error=float(training_errors.mean()),
        validation_error=float(validation_errors.mean()),
        max_validation_error=float(validation_errors.max()),
    )
