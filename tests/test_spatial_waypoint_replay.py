from __future__ import annotations

import math

import numpy as np
import pytest

from ps2_autopilot.spatial_calibration import MovementCalibration
from ps2_autopilot.spatial_waypoint_replay import WaypointInterval, replay_waypoints


REFERENCE = MovementCalibration(((1., 0.), (0., 1.)), 1., 0., 0., 0.)


def interval(t, start, stick, *, angle=0., waypoint=(3., 3.), context="area:camera",
             reviewed=True):
    c, s = math.cos(angle), math.sin(angle)
    delta = np.asarray(((c, -s), (s, c))) @ np.asarray(stick) * .5
    end = tuple(np.asarray(start) + delta)
    return WaypointInterval(t, t + .5, start, end, stick, waypoint, context, reviewed)


def sequence(angle=0.):
    a = interval(1., (0., 0.), (.6, 0.), angle=angle)
    b = interval(1.5, a.end, (0., .6), angle=angle)
    c = interval(2., b.end, (.6, 0.), angle=angle)
    return [a, b, c]


@pytest.mark.parametrize("angle", [0., math.pi / 2, -math.pi / 2])
def test_advice_uses_only_preceding_independent_intervals(angle):
    report = replay_waypoints(REFERENCE, sequence(angle))
    assert report["advisory_only"] is True
    assert report["counterfactual_motion_validated"] is False
    assert [r["status"] for r in report["rows"]] == ["no-orientation", "no-orientation", "advice"]
    assert report["advice_intervals"] == 1
    assert report["prediction_within_budget"] == 1
    assert report["mean_recorded_input_prediction_error"] == pytest.approx(0., abs=1e-9)
    assert report["rows"][2]["prior_orientation_radians"] == pytest.approx(angle)
    assert math.hypot(*report["rows"][2]["suggested_stick"]) == pytest.approx(.6)


def test_camera_turn_is_scored_against_old_estimate_before_relearning():
    a, b, _ = sequence()
    c = interval(2., b.end, (.6, 0.), angle=math.pi / 2)
    d = interval(2.5, c.end, (0., .6), angle=math.pi / 2)
    e = interval(3., d.end, (.6, 0.), angle=math.pi / 2)
    report = replay_waypoints(REFERENCE, [a, b, c, d, e])
    assert report["rows"][2]["recorded_input_prediction_error"] == pytest.approx(math.sqrt(2))
    assert report["rows"][3]["status"] == "no-orientation"
    assert report["rows"][4]["recorded_input_prediction_error"] == pytest.approx(0., abs=1e-9)
    assert report["prediction_within_budget"] == 1


@pytest.mark.parametrize("break_type", ["context", "gap", "teleport", "overlap", "unreviewed"])
def test_discontinuity_prevents_old_orientation_advice(break_type):
    a, b, _ = sequence()
    c = interval(
        {"gap": 4., "overlap": 1.75}.get(break_type, 2.),
        (10., 10.) if break_type == "teleport" else b.end,
        (.6, 0.), context="another" if break_type == "context" else b.context,
        reviewed=break_type != "unreviewed",
    )
    report = replay_waypoints(REFERENCE, [a, b, c])
    assert report["advice_intervals"] == 0
    if break_type == "unreviewed":
        assert report["rows"][-1]["status"] == "invalid-interval"
    else:
        assert report["rows"][-1]["suggested_stick"] is None


def test_endpoint_progress_is_recorded_not_attributed_to_suggestion():
    a, b, _ = sequence()
    c = interval(2., b.end, (-.6, 0.), waypoint=b.end)
    report = replay_waypoints(REFERENCE, [a, b, c])
    result = report["rows"][-1]
    assert result["suggested_stick"] == (0., 0.)
    assert result["recorded_progress"] == pytest.approx(-.3)
    assert result["recorded_endpoint_in_radius"] is False


def test_replay_limit_is_enforced():
    with pytest.raises(ValueError, match="row limit"):
        replay_waypoints(REFERENCE, sequence(), max_rows=2)


def test_cli_requires_review_and_matching_scope(tmp_path, capsys):
    import json
    from dataclasses import asdict
    from ps2_autopilot.spatial_waypoint_replay_cli import main

    def sample(stick, seconds):
        return {"stick": stick, "seconds": seconds,
                "displacement": [v * seconds for v in stick]}

    reference = {
        "schema": "spatial-movement-capture-v1",
        "game_id": "TEST", "game_crc": "ABCD", "area": "test-area",
        "camera_context": "reference", "fixed_camera_grounded_intervals_reviewed": True,
        "training": [sample(v, .5) for v in ((.6, 0.), (-.6, 0.), (0., .6), (0., -.6))],
        "validation": [sample(v, .75) for v in ((.4, .4), (-.4, .4))],
    }
    replay = {
        "schema": "spatial-waypoint-capture-v1",
        "game_id": "TEST", "game_crc": "ABCD", "area": "test-area",
        "independent_replay_reviewed": True,
        "intervals": [asdict(row) for row in sequence()],
    }
    a, b = tmp_path / "reference.json", tmp_path / "replay.json"
    a.write_text(json.dumps(reference))
    b.write_text(json.dumps(replay))
    original = b.read_bytes()
    assert main([str(a), str(b)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["prediction_within_budget"] == 1
    assert b.read_bytes() == original
    replay["game_crc"] = "OTHER"
    b.write_text(json.dumps(replay))
    with pytest.raises(SystemExit):
        main([str(a), str(b)])
