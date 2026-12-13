from __future__ import annotations

import math

import numpy as np
import pytest

from ps2_autopilot.spatial_calibration import MovementCalibration, MovementSample
from ps2_autopilot.spatial_orientation import MovementOrientationTracker


TOKEN = ("build:area:session", 1)


def tracker(matrix=((2., 0.), (0., 1.5))):
    return MovementOrientationTracker(MovementCalibration(matrix, 1.34, 0., 0., 0.))


def sample(t, angle, stick, scale=1.0):
    velocity = t._rotation(angle) @ t.reference @ np.asarray(stick)
    return MovementSample(stick, tuple(velocity * .5 * scale), .5)


@pytest.mark.parametrize("angle", [0., math.pi / 2, -math.pi / 2, math.pi - .02])
def test_rotation_and_bounded_steering(angle):
    t = tracker()
    assert t.observe(sample(t, angle, (.6, 0.)), ended_at=1., token=TOKEN) is None
    estimate = t.observe(sample(t, angle, (0., .6)), ended_at=1.5, token=TOKEN)
    assert estimate is not None
    assert math.remainder(estimate.radians - angle, 2 * math.pi) == pytest.approx(0., abs=1e-9)
    stick = t.suggest((1., -2.), now=1.6, token=TOKEN)
    assert math.hypot(*stick) == pytest.approx(.6)
    predicted = t._rotation(angle) @ t.reference @ stick
    assert predicted[0] > 0
    assert predicted[1] / predicted[0] == pytest.approx(-2.)


def test_mirrored_reference_and_angle_wraparound():
    t = tracker(((-2., 0.), (0., 1.5)))
    t.observe(sample(t, math.pi - .02, (.6, 0.)), ended_at=1., token=TOKEN)
    estimate = t.observe(sample(t, -math.pi + .02, (0., .6)), ended_at=1.5, token=TOKEN)
    assert estimate is not None
    assert abs(abs(estimate.radians) - math.pi) < .02


def test_parallel_observations_never_establish_orientation():
    t = tracker()
    for i in range(6):
        assert t.observe(sample(t, .5, (.6, 0.)), ended_at=1. + i * .5, token=TOKEN) is None
    assert t.suggest((1., 0.), now=3.6, token=TOKEN) is None


def establish(t):
    t.observe(sample(t, .1, (.6, 0.)), ended_at=1., token=TOKEN)
    assert t.observe(sample(t, .1, (0., .6)), ended_at=1.5, token=TOKEN)


def test_turn_invalidates_previous_orientation_until_corroborated():
    t = tracker()
    establish(t)
    assert t.observe(sample(t, 1.2, (.6, 0.)), ended_at=2., token=TOKEN) is None
    assert t.current(2., token=TOKEN) is None
    assert t.observe(sample(t, 1.2, (0., .6)), ended_at=2.5, token=TOKEN)
    assert t.current(2.5, token=TOKEN).radians == pytest.approx(1.2)


@pytest.mark.parametrize("mode", ["blocked", "scaled", "gap", "overlap", "context", "invalid"])
def test_bad_evidence_clears_previous_estimate(mode):
    t = tracker()
    establish(t)
    token = ("new-context", 1) if mode == "context" else TOKEN
    now = {"gap": 4., "overlap": 1.7}.get(mode, 2.)
    s = sample(t, .1, (.6, 0.), scale={"blocked": 0., "scaled": .3}.get(mode, 1.))
    if mode == "invalid":
        s = MovementSample((float("nan"), 0.), (1., 0.), .5)
    assert t.observe(s, ended_at=now, token=token) is None
    assert t.current(now, token=token) is None


def test_stale_or_wrong_context_suggestions_unavailable():
    t = tracker()
    establish(t)
    assert t.suggest((1., 0.), now=2.6, token=TOKEN) is None
    assert t.suggest((1., 0.), now=1.6, token=("other", 1)) is None
    assert t.suggest((1., 0.), now=1.4, token=TOKEN) is None
    t.reset()
    assert t.suggest((1., 0.), now=1.6, token=TOKEN) is None
