from __future__ import annotations

import math

import pytest

from ps2_autopilot.spatial_calibration import MovementCalibration, MovementSample
from ps2_autopilot.spatial_orientation import MovementOrientationTracker
from ps2_autopilot.spatial_waypoint_policy import BoundedWaypointPolicy


TOKEN = ("build:area:camera", 1)


def policy(**kwargs):
    orientation = MovementOrientationTracker(
        MovementCalibration(((1., 0.), (0., 1.)), 1., 0., 0., 0.),
    )
    orientation.observe(MovementSample((.6, 0.), (.3, 0.), .5), ended_at=1., token=TOKEN)
    orientation.observe(MovementSample((0., .6), (0., .3), .5), ended_at=1.5, token=TOKEN)
    return BoundedWaypointPolicy(orientation, **kwargs)


def start(p, target=(2., 0.)):
    assert p.start(target, position=(0., 0.), now=1.5, token=TOKEN, safe=True)


def step(p, position, now, **kwargs):
    options = {"token": TOKEN, "safe": True, "prior_command_owned": True}
    options.update(kwargs)
    return p.step(position, now=now, **options)


def test_steering_slowdown_and_dwell_confirmed_arrival():
    p = policy()
    start(p)
    assert step(p, (0., 0.), 1.5).stick == pytest.approx((.6, 0.))
    slow = step(p, (1.5, 0.), 1.7)
    assert slow.status == "moving"
    assert .25 < math.hypot(*slow.stick) < .6
    settling = step(p, (1.8, 0.), 1.9)
    assert settling.status == "settling"
    assert settling.stick == (0., 0.)
    assert step(p, (1.8, 0.), 2.0).status == "settling"
    arrived = step(p, (1.9, 0.), 2.2)
    assert arrived.status == "arrived"
    assert arrived.stick == (0., 0.)
    assert step(p, (0., 0.), 3.).status == "arrived"


def test_arrival_flicker_resets_dwell():
    p = policy()
    start(p, target=(.4, 0.))
    assert step(p, (.2, 0.), 1.6).status == "settling"
    assert step(p, (0., 0.), 1.7).status == "moving"
    assert step(p, (.2, 0.), 1.8).status == "settling"
    assert step(p, (.2, 0.), 1.9).status == "settling"
    assert step(p, (.2, 0.), 2.1).status == "arrived"


@pytest.mark.parametrize("position,now,kwargs,status", [
    ((.1, 0.), 1.7, {"safe": False}, "unsafe"),
    (None, 1.7, {}, "untrusted"),
    ((.1, 0.), 1.7, {"token": ("other", 1)}, "untrusted"),
    ((.1, 0.), 2.1, {}, "untrusted"),
    ((.1, 0.), 1.5, {}, "untrusted"),
    ((4., 0.), 1.7, {}, "untrusted"),
    ((.1, 0.), 1.7, {"prior_command_owned": False}, "ownership-lost"),
])
def test_interruptions_neutralize_and_remain_terminal(position, now, kwargs, status):
    p = policy()
    start(p)
    assert step(p, (0., 0.), 1.5).status == "moving"
    decision = step(p, position, now, **kwargs)
    assert decision.status == status
    assert decision.stick == (0., 0.)
    assert not p.active
    assert step(p, (.2, 0.), 2.2).stick == (0., 0.)


def test_stall_requires_owned_movement_and_accumulated_progress():
    p = policy(stall_timeout=.3)
    start(p)
    step(p, (0., 0.), 1.5)
    step(p, (.04, 0.), 1.6)
    step(p, (.09, 0.), 1.7)
    assert step(p, (.1, 0.), 1.9).status == "moving"
    result = step(p, (.1, 0.), 2.1)
    assert result.status == "stalled"
    assert result.stick == (0., 0.)


def test_deadline_is_not_extended_by_progress():
    p = policy(timeout=.6, stall_timeout=.4)
    start(p)
    step(p, (0., 0.), 1.5)
    step(p, (.2, 0.), 1.8)
    assert step(p, (.4, 0.), 2.1).status == "timed-out"


def test_stale_orientation_stops_even_when_progressing():
    p = policy(stall_timeout=2.)
    start(p)
    for t, x in ((1.5, 0.), (1.8, .1), (2.2, .2), (2.5, .3)):
        assert step(p, (x, 0.), t).status == "moving"
    assert step(p, (.4, 0.), 2.6).status == "orientation-lost"


def test_cannot_start_without_safety_or_fresh_orientation():
    p = policy()
    assert not p.start((2., 0.), position=(0., 0.), now=1.5, token=TOKEN, safe=False)
    assert not p.start((2., 0.), position=(0., 0.), now=3., token=TOKEN, safe=True)
    start(p)
    assert not p.start((3., 0.), position=(0., 0.), now=1.5, token=TOKEN, safe=True)
    assert p.stop().status == "interrupted"
    start(p)


def test_delayed_first_command_does_not_claim_stall_or_arrival():
    p = policy(stall_timeout=.2)
    start(p)
    assert step(p, (0., 0.), 1.8).status == "moving"
    assert p.stop("arrived").status == "interrupted"
