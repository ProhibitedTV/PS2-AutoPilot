from __future__ import annotations

from dataclasses import replace

import pytest

from ps2_autopilot.controllers.base import Controller
from ps2_autopilot.observability import TracingController
from ps2_autopilot.spatial_calibration import MovementCalibration, MovementSample
from ps2_autopilot.spatial_orientation import MovementOrientationTracker
from ps2_autopilot.spatial_execution import ExecutionObservation, SupervisedWaypointExecution
from ps2_autopilot.spatial_waypoint_policy import BoundedWaypointPolicy
from ps2_autopilot.spatial_world import SpatialWorldGraph


A, B = "0:0:0", "1:0:0"
TOKEN = ("build:area", 1)


class Pad(Controller):
    def __init__(self):
        self.calls = []

    def tap(self, action, duration=.08):
        self.calls.append(("tap", action))

    def hold(self, action):
        self.calls.append(("hold", action))

    def release(self, action):
        self.calls.append(("release", action))

    def release_all(self):
        self.calls.append(("reset",))

    def set_left_stick(self, x, y):
        self.calls.append(("left", x, y))


def setup(tmp_path, allowed=True, **kwargs):
    pad = Pad()
    controller = TracingController(pad, lambda event: None)
    controller.release_all()
    graph = SpatialWorldGraph(tmp_path / "graph.json", scope=TOKEN[0], cell_size=1.)
    graph.nodes = {A: 3, B: 2}
    graph.edges = {(A, B): 2}
    orientation = MovementOrientationTracker(
        MovementCalibration(((1., 0.), (0., 1.)), 1., 0., 0., 0.),
    )
    orientation.observe(MovementSample((.6, 0.), (.3, 0.), .5), ended_at=1., token=TOKEN)
    orientation.observe(MovementSample((0., .6), (0., .3), .5), ended_at=1.5, token=TOKEN)
    policy = BoundedWaypointPolicy(orientation, **kwargs)
    e = SupervisedWaypointExecution(controller, graph, policy, allow_execution=allowed)
    return e, pad


def obs(e, t=1.5, xyz=(.2, 0., .2), safe=True):
    return ExecutionObservation(
        xyz, t, TOKEN, e.controller.command_snapshot(), e.controller.command_revision, safe,
    )


def begin(e, **kwargs):
    params = dict(target_position=(1.2, 0., .2), observation=obs(e), now=1.5, edge_reviewed=True)
    params.update(kwargs)
    return e.begin(A, B, **params)


def test_reviewed_attempt_issues_stick_and_releases_after_dwell(tmp_path):
    e, pad = setup(tmp_path)
    assert begin(e)
    assert e.step(obs(e), now=1.5).status == "moving"
    assert pad.calls[-1][0] == "left"
    assert pad.calls[-1][1] > 0
    assert e.step(obs(e, 1.7, (1.1, 0., .2)), now=1.7).status == "settling"
    assert pad.calls[-1] == ("left", 0., 0.)
    assert e.step(obs(e, 2., (1.2, 0., .2)), now=2.).status == "arrived"
    assert pad.calls[-1] == ("reset",)
    result = e.outcome()
    assert result["eligible_for_review"]
    assert result["execution_verified"] is False
    assert not e.graph.edge_attempts
    e.close()
    assert pad.calls.count(("reset",)) == 2


@pytest.mark.parametrize("gate", ["disabled", "unreviewed", "wrong-cell", "blocked", "stale", "busy", "height"])
def test_begin_gates_never_send_controller_input(tmp_path, gate):
    e, pad = setup(tmp_path, allowed=gate != "disabled")
    kwargs = {}
    if gate == "unreviewed":
        kwargs["edge_reviewed"] = False
    elif gate == "wrong-cell":
        kwargs["target_position"] = (2.2, 0., .2)
    elif gate == "height":
        kwargs["target_position"] = (1.2, .3, .2)
    elif gate == "blocked":
        e.graph.edge_failures[(A, B)] = 2
    elif gate == "stale":
        kwargs["now"] = 1.8
    elif gate == "busy":
        e.controller.hold("cross")
    before = list(pad.calls)
    assert not begin(e, **kwargs)
    assert pad.calls == before
    assert not e.active


@pytest.mark.parametrize("reason", ["unsafe", "duplicate", "stale", "height", "off-edge", "revision"])
def test_invalid_observations_release_owned_controller(tmp_path, reason):
    e, pad = setup(tmp_path)
    assert begin(e)
    e.step(obs(e), now=1.5)
    o = obs(e, 1.7, (.3, 0., .2))
    now = 1.7
    if reason == "unsafe":
        o = replace(o, safe=False)
    elif reason == "duplicate":
        o = replace(o, sampled_at=1.5)
        now = 1.5
    elif reason == "stale":
        now = 2.
    elif reason == "height":
        o = replace(o, position=(.3, .3, .2))
    elif reason == "off-edge":
        o = replace(o, position=(.3, 0., 1.2))
    else:
        o = replace(o, command_revision=o.command_revision - 1)
    assert e.step(o, now=now).status in {"unsafe", "untrusted"}
    assert pad.calls[-1] == ("reset",)
    assert not e.outcome()["eligible_for_review"]


def test_competing_identical_command_revokes_ownership_without_overwrite(tmp_path):
    e, pad = setup(tmp_path)
    assert begin(e)
    d = e.step(obs(e), now=1.5)
    e.controller.set_left_stick(*d.stick)
    before = list(pad.calls)
    assert e.step(obs(e, 1.7), now=1.7).status == "ownership-lost"
    assert pad.calls == before
    assert e.outcome()["release_status"] == "ownership-lost"
    assert not e.outcome()["eligible_for_review"]


def test_context_manager_releases_on_exception(tmp_path):
    e, pad = setup(tmp_path)
    with pytest.raises(RuntimeError, match="caller"):
        with e:
            assert begin(e)
            e.step(obs(e), now=1.5)
            raise RuntimeError("caller")
    assert pad.calls[-1] == ("reset",)
    assert e.status == "interrupted"


def test_backend_failure_releases_and_cannot_poison_graph(tmp_path, monkeypatch):
    e, pad = setup(tmp_path)
    assert begin(e)
    def fail(*args):
        raise RuntimeError("write failed")
    monkeypatch.setattr(pad, "set_left_stick", fail)
    with pytest.raises(RuntimeError, match="write failed"):
        e.step(obs(e), now=1.5)
    assert pad.calls[-1] == ("reset",)
    assert e.status == "backend-error"
    assert not e.outcome()["eligible_for_review"]
    assert not e.graph.edge_attempts


def test_stalled_attempt_is_reviewable_but_never_updates_graph(tmp_path):
    e, pad = setup(tmp_path, stall_timeout=.2)
    assert begin(e)
    e.step(obs(e), now=1.5)
    assert e.step(obs(e, 1.8), now=1.8).status == "stalled"
    assert pad.calls[-1] == ("reset",)
    assert e.outcome()["eligible_for_review"]
    assert not e.graph.edge_attempts


def test_release_failure_is_visible_and_never_reviewable(tmp_path, monkeypatch):
    e, pad = setup(tmp_path)
    assert begin(e)
    e.step(obs(e), now=1.5)
    def fail():
        raise RuntimeError("reset failed")
    monkeypatch.setattr(pad, "release_all", fail)
    with pytest.raises(RuntimeError, match="reset failed"):
        e.close()
    assert e.status == "release-failed"
    assert e.outcome()["release_status"] == "failed"
    assert not e.outcome()["eligible_for_review"]
    assert not e.controller.command_snapshot()["known"]


class LabClock:
    def __init__(self):
        self.now = 1.5

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def contact_row():
    from ps2_autopilot.jak_contact_probe import CONTACT_SCHEMA, SEMANTIC_SCHEMA
    return {
        "pine_game_id": "TEST", "pine_game_crc": "ABCD", "pine_status": "running",
        "pine_available": True, "pine_verified": True, "pine_stale": False,
        "pine_schema_verified": True, "pine_semantic_schema": SEMANTIC_SCHEMA,
        "pine_contact_schema": CONTACT_SCHEMA, "pine_contact_verified": True,
        "jak_grounded": True, "jak_on_water": False,
        "jak_x": .2, "jak_y": 0., "jak_z": .2,
    }


@pytest.mark.parametrize("change", [
    {"pine_game_crc": "OTHER"}, {"pine_status": "paused"},
    {"pine_contact_verified": False}, {"jak_grounded": False},
    {"jak_on_water": True}, {"pine_stale": True}, {"jak_x": float("nan")},
])
def test_lab_contact_source_rejects_invalid_native_evidence(tmp_path, change):
    from ps2_autopilot.jak_waypoint_lab import read_observation, WaypointLabError
    e, pad = setup(tmp_path)
    before = list(pad.calls)
    with pytest.raises(WaypointLabError):
        read_observation(e, None, game_id="TEST", game_crc="ABCD", token=TOKEN,
                         scene_safe=lambda: True, clock=LabClock(),
                         read_contact=lambda *a, **k: {**contact_row(), **change})
    assert pad.calls == before


def test_lab_contact_source_records_start_time_and_revision(tmp_path):
    from ps2_autopilot.jak_waypoint_lab import read_observation
    e, pad = setup(tmp_path)
    clock = LabClock()
    def read(*args, **kwargs):
        assert kwargs == {"expected_game_id": "TEST", "expected_crc": "ABCD"}
        clock.sleep(.05)
        return contact_row()
    observation = read_observation(
        e, None, game_id="TEST", game_crc="ABCD", token=TOKEN,
        scene_safe=lambda: True, clock=clock, read_contact=read,
    )
    assert observation.sampled_at == 1.5
    assert observation.command_revision == e.controller.command_revision
    assert observation.position == (.2, 0., .2)


@pytest.mark.parametrize("mode", ["slow", "competing", "unsafe"])
def test_lab_contact_source_detects_interrupted_read(tmp_path, mode):
    from ps2_autopilot.jak_waypoint_lab import read_observation, WaypointLabError
    e, pad = setup(tmp_path)
    clock = LabClock()
    safe = True
    def read(*args, **kwargs):
        nonlocal safe
        if mode == "slow":
            clock.sleep(.2)
        elif mode == "competing":
            e.controller.set_left_stick(0., 0.)
        else:
            safe = False
        return contact_row()
    with pytest.raises(WaypointLabError):
        read_observation(e, None, game_id="TEST", game_crc="ABCD", token=TOKEN,
                         scene_safe=lambda: safe, clock=clock, read_contact=read)


def run_lab(e, clock, observe, **kwargs):
    from ps2_autopilot.jak_waypoint_lab import run_single_edge
    return run_single_edge(e, source=A, target=B, target_position=(1.2, 0., .2),
                           observe=observe, edge_reviewed=True, clock=clock,
                           sleep=clock.sleep, **kwargs)


def test_lab_loop_retains_review_record_and_releases_on_arrival(tmp_path):
    e, pad = setup(tmp_path)
    clock = LabClock()
    positions = iter([(.2, 0., .2), (1.1, 0., .2), (1.2, 0., .2), (1.2, 0., .2)])
    report = run_lab(e, clock, lambda: obs(e, clock(), next(positions)), interval=.2)
    assert report["reason"] == "arrived"
    assert report["outcome"]["eligible_for_review"]
    assert report["native_validation_claimed"] is False
    assert report["records"][0]["decision"]["status"] == "moving"
    assert pad.calls[-1] == ("reset",)
    assert not e.graph.edge_attempts


@pytest.mark.parametrize("limit", ["samples", "deadline"])
def test_lab_bounds_release_owned_controller(tmp_path, limit):
    e, pad = setup(tmp_path)
    clock = LabClock()
    bounds = {"max_samples": 1} if limit == "samples" else {"max_seconds": .15}
    report = run_lab(e, clock, lambda: obs(e, clock()), **bounds)
    assert report["reason"] == ("sample-limit" if limit == "samples" else "lab-deadline")
    assert report["outcome"]["status"] == "interrupted"
    assert pad.calls[-1] == ("reset",)


def test_lab_sampler_exception_releases_controller(tmp_path):
    e, pad = setup(tmp_path)
    clock = LabClock()
    def observe():
        if clock() > 1.5:
            raise RuntimeError("contact lost")
        return obs(e, clock())
    with pytest.raises(RuntimeError, match="contact lost"):
        run_lab(e, clock, observe)
    assert pad.calls[-1] == ("reset",)
    assert not e.active


def orientation_interval(e, t, stick, start, end):
    e.controller.set_left_stick(*stick)
    return (
        replace(obs(e, t, start), read_ended_at=t + .01),
        replace(obs(e, t + .5, end), read_ended_at=t + .51),
    )


def review_interval(e, a, b, **kwargs):
    from ps2_autopilot.jak_orientation_lab import review_orientation_interval
    options = {"now": b.sampled_at + .02, "interval_reviewed": True}
    options.update(kwargs)
    return review_orientation_interval(e, a, b, **options)


def test_supervised_orientation_recalibrates_from_independent_rotated_intervals(tmp_path):
    e, pad = setup(tmp_path)
    e.policy.orientation.reset()
    a, b = orientation_interval(e, 2., (.6, 0.), (.2, 0., .2), (.2, 0., .5))
    first = review_interval(e, a, b)
    assert first["accepted_interval"]
    assert first["orientation"] is None
    a, b = orientation_interval(e, 2.6, (0., .6), (.2, 0., .5), (-.1, 0., .5))
    before = list(pad.calls)
    second = review_interval(e, a, b)
    assert second["accepted_interval"]
    assert second["orientation"]["radians"] == pytest.approx(1.57079632679)
    assert second["duration_bounds"] == pytest.approx([.49, .51])
    assert second["native_validation_claimed"] is False
    assert pad.calls == before
    e.controller.release_all()
    assert e.policy.orientation.current(3.2, token=TOKEN) is not None
    assert e.policy.orientation.current(4.2, token=TOKEN) is None


@pytest.mark.parametrize("failure", [
    "unreviewed", "competing", "unsafe", "stale", "missing-bounds",
    "slow-read", "vertical", "stationary", "different-context", "held-button",
])
def test_orientation_rejection_invalidates_prior_estimate(tmp_path, failure):
    e, pad = setup(tmp_path)
    if failure == "held-button":
        e.controller.hold("cross")
    a, b = orientation_interval(e, 1.6, (.6, 0.), (.2, 0., .2), (.5, 0., .2))
    options = {}
    if failure == "unreviewed":
        options["interval_reviewed"] = False
    elif failure == "competing":
        e.controller.set_left_stick(.6, 0.)
    elif failure == "unsafe":
        b = replace(b, safe=False)
    elif failure == "stale":
        options["now"] = 3.
    elif failure == "missing-bounds":
        a = replace(a, read_ended_at=None)
    elif failure == "slow-read":
        a = replace(a, read_ended_at=a.sampled_at + .12)
    elif failure == "vertical":
        b = replace(b, position=(.5, .3, .2))
    elif failure == "stationary":
        b = replace(b, position=a.position)
    elif failure == "different-context":
        b = replace(b, token=(TOKEN[0], 2))
    before = list(pad.calls)
    result = review_interval(e, a, b, **options)
    assert not result["accepted_interval"]
    assert e.policy.orientation.estimate is None
    assert pad.calls == before


def test_orientation_review_cannot_mutate_an_active_attempt(tmp_path):
    e, pad = setup(tmp_path)
    assert begin(e)
    estimate = e.policy.orientation.estimate
    a = obs(e)
    result = review_interval(e, a, a)
    assert result["reason"] == "attempt-active"
    assert e.policy.orientation.estimate == estimate
    e.close()
