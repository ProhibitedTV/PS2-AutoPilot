from __future__ import annotations

from dataclasses import asdict
import math

from .spatial_calibration import MovementSample
from .spatial_execution import ExecutionObservation, SupervisedWaypointExecution


def review_orientation_interval(
    execution: SupervisedWaypointExecution, start: ExecutionObservation,
    end: ExecutionObservation, *, now: float, interval_reviewed: bool,
    max_read_uncertainty: float = 0.10,
) -> dict:
    """Feed independently reviewed, stable-command movement into the estimator.

    The supervisor must confirm clear grounded travel, no automatic camera
    transition and exclusive input ownership throughout the interval. The
    function never issues commands. Use only between traversal attempts.
    """
    tracker = execution.policy.orientation

    def reject(reason: str) -> dict:
        tracker.reset()
        return {"accepted_interval": False, "reason": reason, "orientation": None}

    if execution.active or execution.policy.active:
        return {"accepted_interval": False, "reason": "attempt-active", "orientation": None}
    if interval_reviewed is not True:
        return reject("review-required")
    if (
        not math.isfinite(max_read_uncertainty) or not 0 < max_read_uncertainty <= 0.15
        or not math.isfinite(now)
    ):
        return reject("invalid-limits")
    if (
        start.safe is not True or end.safe is not True or start.token != end.token
        or end.token[0] != execution.graph.scope
        or start.commands != end.commands
        or start.command_revision != end.command_revision
        or end.command_revision != execution.controller.command_revision
        or end.commands != execution.controller.command_snapshot()
        or end.commands.get("known") is not True
        or end.commands.get("held") != [] or end.commands.get("right") != [0.0, 0.0]
    ):
        return reject("context-or-command-change")
    try:
        stick = tuple(end.commands["left"])
        if len(stick) != 2 or not 0.25 <= math.hypot(*stick) <= 1.000001:
            return reject("invalid-stick")
        if any(
            len(o.position) != 3 or not all(
                type(v) in (int, float) and math.isfinite(v) and abs(v) <= 100000
                for v in o.position
            )
            or o.read_ended_at is None
            or not all(math.isfinite(v) for v in (o.sampled_at, o.read_ended_at))
            or not 0 <= o.read_ended_at - o.sampled_at <= execution.max_sample_age
            for o in (start, end)
        ):
            return reject("invalid-observation")
        # Endpoints are multi-read time bounds, not exact physical sample times.
        lower = end.sampled_at - start.read_ended_at
        upper = end.read_ended_at - start.sampled_at
        if (
            lower < 0.1 or upper > 2.0 or upper - lower > max_read_uncertainty
            or not end.read_ended_at <= now <= end.sampled_at + execution.max_sample_age
        ):
            return reject("interval-timing")
        delta = tuple(b - a for a, b in zip(start.position, end.position))
        if abs(delta[1]) > 0.15 or not 0.05 <= math.hypot(delta[0], delta[2]) <= 4.0:
            return reject("displacement")
        seconds = (lower + upper) / 2.0
        sample = MovementSample(stick, (delta[0], delta[2]), seconds)
        sample.vectors()
    except (KeyError, TypeError, ValueError, OverflowError):
        return reject("malformed-observation")
    # Use the earliest possible end time for expiry. Non-overlapping midpoint
    # durations are approximations; callers retain original bounds for review.
    estimate = tracker.observe(sample, ended_at=end.sampled_at, token=end.token)
    return {
        "accepted_interval": True, "reason": "corroborated" if estimate else "not-corroborated",
        "orientation": asdict(estimate) if estimate else None,
        "movement_sample": asdict(sample), "duration_bounds": [lower, upper],
        "start": asdict(start), "end": asdict(end), "native_validation_claimed": False,
    }
