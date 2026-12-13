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
