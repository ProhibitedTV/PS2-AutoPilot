from __future__ import annotations

from copy import deepcopy
import json

import pytest

from ps2_autopilot.spatial_calibration_extract import extract_candidates, main


def row(t=1.0, x=0.0, decision=1):
    return {
        "pine_game_id": "TEST", "pine_game_crc": "ABCD",
        "pine_available": True, "pine_verified": True, "pine_stale": False,
        "pine_schema_verified": True, "pine_semantic_schema": "jak1-goal-symbols-v2",
        "jak_phase": "gameplay", "jak_control_mode": "on_foot",
        "watchdog_recovery": False, "savestate_reload": False,
        "jak_grounded": True, "jak_x": x, "jak_y": 0.0, "jak_z": 0.0,
        "pine_sampled_at": t, "decision_id": decision,
        "controller_semantic_evidence": {
            "schema": "semantic-command-evidence-v1", "backend": "virtual_gamepad",
            "pine_sampled_at": t, "poll_begin_monotonic": t + .01,
            "poll_end_monotonic": t + .02,
            "commands": {
                "known": True, "session": "session", "epoch": 7,
                "left": [.6, 0.0], "right": [0.0, 0.0], "held": [],
            },
        },
    }


def extract(rows, **kwargs):
    return extract_candidates(
        rows, game_id="TEST", game_crc="ABCD", area="geyser",
        camera_context="review-pending", **kwargs,
    )


def test_extracts_nonoverlapping_intervals_with_provenance():
    rows = [{"state": row(1.0 + i * .5, i * .3, i + 1)} for i in range(4)]
    report = extract(rows)
    assert report["fixed_camera_grounded_intervals_reviewed"] is False
    assert report["review_required"] is True
    assert [c["source_lines"] for c in report["candidates"]] == [[1, 2], [3, 4]]
    assert report["candidates"][0]["displacement"] == [.3, 0.0]
    assert report["candidates"][0]["seconds"] == pytest.approx(.5)
    assert report["candidates"][0]["decision_ids"] == [1, 2]


@pytest.mark.parametrize("field,value,reason", [
    ("pine_stale", True, "semantic-trust"),
    ("jak_grounded", 2, "ground-contact"),
    ("jak_phase", "menu", "gameplay-context"),
    ("watchdog_recovery", True, "gameplay-context"),
    ("pine_game_crc", "OTHER", "identity"),
    ("jak_x", float("nan"), "malformed-evidence"),
    ("controller_semantic_evidence", None, "command-evidence"),
])
def test_invalid_row_breaks_continuity(field, value, reason):
    bad = row(1.5, .3, 2)
    bad[field] = value
    report = extract([row(), bad, row(2.0, .6, 3)])
    assert not report["candidates"]
    assert report["rejected"][reason] == 1


@pytest.mark.parametrize("field,value,reason", [
    ("epoch", 8, "command-change"),
    ("session", "new", "command-change"),
    ("left", [.61, 0.0], "command-change"),
    ("right", [.1, 0.0], "stick-context"),
    ("held", ["cross"], "command-state"),
    ("known", False, "command-state"),
])
def test_rejects_changed_or_unsuitable_commands(field, value, reason):
    end = row(1.5, .3, 2)
    end["controller_semantic_evidence"]["commands"][field] = value
    report = extract([row(), end])
    assert not report["candidates"]
    assert report["rejected"][reason] == 1


@pytest.mark.parametrize("end,reason", [
    (row(4.0, .3, 2), "interval-timing"),
    (row(1.5, 9.0, 2), "displacement"),
    (row(1.5, 0.0, 2), "displacement"),
    (row(1.5, .3, 1), "interval-timing"),
])
def test_rejects_invalid_traversal_intervals(end, reason):
    report = extract([row(), end])
    assert not report["candidates"]
    assert report["rejected"][reason] == 1


def test_poll_alignment_and_vertical_displacement():
    end = row(1.5, .3, 2)
    end["controller_semantic_evidence"]["pine_sampled_at"] = 1.4
    assert extract([row(), end])["rejected"] == {"sample-alignment": 1}
    end = row(1.5, .3, 2)
    end["jak_y"] = .3
    assert extract([row(), end])["rejected"] == {"displacement": 1}


def test_capacity_and_malformed_rows():
    report = extract([row(1.0 + i * .5, i * .3, i + 1) for i in range(6)], max_candidates=1)
    assert len(report["candidates"]) == 1
    assert report["rejected"]["capacity"] > 0
    assert extract([row(), None, row(2.0, .6, 3)])["candidates"] == []


def test_cli_preserves_original_trace_and_reports_bad_line(tmp_path, capsys):
    path = tmp_path / "verbose.jsonl"
    path.write_text(json.dumps(row()) + "\nINVALID\n" + json.dumps(row(2.0, .6, 3)) + "\n")
    before = path.read_bytes()
    assert main([str(path), "--game-id", "TEST", "--game-crc", "ABCD",
                 "--area", "geyser", "--camera-context", "review-pending"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["rejected"] == {"malformed-row": 1}
    assert not result["candidates"]
    assert path.read_bytes() == before
