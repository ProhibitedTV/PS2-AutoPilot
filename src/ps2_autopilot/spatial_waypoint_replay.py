from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

from .spatial_calibration import MovementCalibration, MovementSample
from .spatial_orientation import MovementOrientationTracker


@dataclass(frozen=True)
class WaypointInterval:
    """Reviewed grounded movement with a target chosen before the interval.

    All positions use world X/Z. The waypoint must be a recorded location,
    not an inferred cell center or an unvalidated traversal instruction.
    """

    start_at: float
    end_at: float
    start: tuple[float, float]
    end: tuple[float, float]
    stick: tuple[float, float]
    waypoint: tuple[float, float]
    context: str
    reviewed: bool


def replay_waypoints(
    reference: MovementCalibration, intervals: Iterable[WaypointInterval],
    *, arrival_radius: float = 0.25, max_magnitude: float = 0.6,
    max_rows: int = 10000,
) -> dict:
    """Evaluate prior-only predictions; never simulate unissued stick commands."""
    if (
        not math.isfinite(arrival_radius) or arrival_radius <= 0
        or not math.isfinite(max_magnitude) or not 0 < max_magnitude <= 1
        or max_rows < 1
    ):
        raise ValueError("invalid replay limits")
    tracker = MovementOrientationTracker(reference)
    results = []
    previous = None
    epoch = 0
    for index, row in enumerate(intervals):
        if index >= max_rows:
            raise ValueError("replay exceeds row limit")
        try:
            if (
                row.reviewed is not True or not isinstance(row.context, str) or not row.context.strip()
                or any(len(v) != 2 for v in (row.start, row.end, row.stick, row.waypoint))
                or not all(math.isfinite(v) for v in (
                    row.start_at, row.end_at, *row.start, *row.end, *row.stick, *row.waypoint,
                ))
                or any(abs(v) > 100000 for v in (*row.start, *row.end, *row.waypoint))
            ):
                raise ValueError("invalid or unreviewed interval")
            delta = tuple(b - a for a, b in zip(row.start, row.end))
            sample = MovementSample(row.stick, delta, row.end_at - row.start_at)
            _, velocity = sample.vectors()
        except (ValueError, TypeError, OverflowError):
            tracker.reset()
            previous = None
            epoch += 1
            results.append({"index": index, "status": "invalid-interval"})
            continue
        if previous is None or (
            row.context != previous.context
            or row.start_at < previous.end_at - 1e-9
            or row.start_at - previous.end_at > tracker.max_age
            or math.dist(row.start, previous.end) > arrival_radius
        ):
            tracker.reset()
            epoch += 1
        token = (row.context, epoch)
        # Critically, ask for advice and predict actual recorded input BEFORE
        # ingesting the end position or movement from this interval.
        estimate = tracker.current(row.start_at, token=token)
        direction = tuple(b - a for a, b in zip(row.start, row.waypoint))
        distance = math.hypot(*direction)
        suggestion = None
        prediction_error = None
        if estimate is not None:
            predicted = tracker._rotation(estimate.radians) @ tracker.reference @ np.asarray(row.stick)
            prediction_error = float(np.linalg.norm(predicted - velocity) / max(np.linalg.norm(velocity), 1e-6))
            if distance <= arrival_radius:
                suggestion = (0.0, 0.0)
            else:
                suggestion = tracker.suggest(direction, now=row.start_at, token=token, magnitude=max_magnitude)
        end_distance = math.dist(row.end, row.waypoint)
        results.append({
            "index": index, "status": "advice" if suggestion is not None else "no-orientation",
            "suggested_stick": suggestion, "recorded_stick": row.stick,
            "prior_orientation_radians": estimate.radians if estimate else None,
            "recorded_input_prediction_error": prediction_error,
            "recorded_progress": distance - end_distance,
            "recorded_endpoint_in_radius": end_distance <= arrival_radius,
        })
        tracker.observe(sample, ended_at=row.end_at, token=token)
        previous = row
    errors = [r["recorded_input_prediction_error"] for r in results
              if r.get("recorded_input_prediction_error") is not None]
    return {
        "schema": "spatial-waypoint-replay-v1", "advisory_only": True,
        "intervals": len(results), "advice_intervals": len(errors),
        "prediction_within_budget": sum(e <= tracker.max_relative_error for e in errors),
        "mean_recorded_input_prediction_error": sum(errors) / len(errors) if errors else None,
        "rows": results,
        "counterfactual_motion_validated": False,
    }
