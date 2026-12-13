import json
import time

import numpy as np
import pytest

from ps2_autopilot.controllers.base import Controller
from ps2_autopilot.observability import (
    RuntimeObserver, TracingController, semantic_command_evidence, summarize_runtime,
)


class FakeController(Controller):
    def __init__(self):
        self.calls = []

    def tap(self, action: str, duration: float = 0.08) -> None:
        self.calls.append(("tap", action, duration))

    def hold(self, action: str) -> None:
        self.calls.append(("hold", action))

    def release(self, action: str) -> None:
        self.calls.append(("release", action))

    def release_all(self) -> None:
        self.calls.append(("release_all",))

    def set_left_stick(self, x: float, y: float) -> None:
        self.calls.append(("left_stick", x, y))

    def set_right_stick(self, x: float, y: float) -> None:
        self.calls.append(("right_stick", x, y))


def test_tracing_controller_correlates_inputs_with_decision(tmp_path):
    observer = RuntimeObserver({"console": False}, tmp_path)
    inner = FakeController()
    controller = TracingController(inner, observer.record_input, stick_interval_seconds=99.0)
    controller.set_decision_id(42)

    controller.tap("cross", 0.07)
    controller.set_left_stick(0.4, 0.9)
    controller.set_left_stick(0.41, 0.91)  # sampled out as near-identical

    rows = [json.loads(line) for line in (tmp_path / "input.jsonl").read_text().splitlines()]
    assert rows[0]["decision_id"] == 42
    assert rows[0]["kind"] == "tap"
    assert rows[0]["action"] == "cross"
    assert sum(1 for row in rows if row["kind"] == "left_stick") == 1
    assert inner.calls[-1][0] == "left_stick"


def test_observer_logs_changed_decisions_and_heartbeats(tmp_path):
    observer = RuntimeObserver(
        {"console": False, "heartbeat_seconds": 1.0},
        tmp_path,
    )
    frame = np.zeros((64, 96, 3), dtype=np.uint8)
    now = time.monotonic()
    state = {
        "status": "running",
        "phase": "playcall",
        "menu_screen": "playcall",
        "menu_confidence": 0.94,
        "possession": "defense",
        "plays_started": 1,
        "plays_completed": 0,
    }

    observer.record_cycle(1, frame, None, state, "playcall: cross", now)
    observer.record_cycle(2, frame, frame, state, "playcall: cross", now + 0.2)
    observer.record_cycle(3, frame, frame, state, "playcall: square", now + 1.2)

    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    heartbeats = [
        json.loads(line) for line in (tmp_path / "heartbeat.jsonl").read_text().splitlines()
    ]
    decisions = [row for row in events if row["kind"] == "decision"]
    assert len(decisions) == 2
    assert decisions[-1]["decision_id"] == 3
    assert len(heartbeats) == 2


def test_recovery_counter_creates_failure_bundle(tmp_path):
    observer = RuntimeObserver(
        {"console": False, "failure_bundle_cooldown_seconds": 1.0},
        tmp_path,
    )
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    now = time.monotonic()
    base = {
        "phase": "menu",
        "menu_screen": "main_menu",
        "recoveries": 0,
        "session_progress_recoveries": 0,
        "menu_transaction_failures": 0,
        "session_unknown_captures": 0,
    }
    observer.record_cycle(1, frame, None, base, "menu: observing", now)
    failed = dict(base)
    failed["menu_transaction_failures"] = 1
    observer.record_cycle(2, frame, frame, failed, "menu: safe backout", now + 2.0)

    bundles = [path for path in (tmp_path / "failures").iterdir() if path.is_dir()]
    assert len(bundles) == 1
    bundle = bundles[0]
    assert (bundle / "frame.png").exists()
    assert (bundle / "frame-before.png").exists()
    assert (bundle / "state.json").exists()
    assert (bundle / "recent-events.json").exists()
    assert (bundle / "recent-inputs.json").exists()
    payload = json.loads((bundle / "state.json").read_text())
    assert "menu-transition-failure" in payload["reason"]


def test_nfs_recovery_storm_creates_rich_failure_bundle(tmp_path):
    observer = RuntimeObserver(
        {"console": False, "failure_bundle_cooldown_seconds": 1.0},
        tmp_path,
    )
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    now = time.monotonic()
    base = {
        "nfs_policy_version": 10,
        "nfs_phase": "racing",
        "nfs_race_entries": 1,
        "nfs_verified_race_entries": 1,
        "nfs_gameplay_reacquisitions": 12,
        "nfs_recovery_storm_count": 7,
        "nfs_recovery_storm_limit": 8,
        "nfs_recovery_storm_triggers": 0,
        "nfs_hard_restart_attempts": 0,
        "nfs_hard_quit_attempts": 0,
        "loop_p95_ms": 89.4,
        "template_scan_ms": 1180.0,
    }
    observer.record_cycle(1, frame, None, base, "racing: recover", now)
    failed = dict(base)
    failed.update(
        {
            "nfs_recovery_storm_count": 8,
            "nfs_recovery_storm_triggers": 1,
            "nfs_hard_restart_attempts": 1,
        }
    )
    observer.record_cycle(2, frame, frame, failed, "hard restart: pause", now + 2.0)

    bundles = [path for path in (tmp_path / "failures").iterdir() if path.is_dir()]
    assert len(bundles) == 1
    payload = json.loads((bundles[0] / "state.json").read_text())
    assert "nfs-recovery-storm" in payload["reason"]
    assert "nfs-hard-restart" in payload["reason"]
    assert payload["state"]["nfs_gameplay_reacquisitions"] == 12
    assert payload["state"]["loop_p95_ms"] == 89.4


def test_nfs_v11_blind_restart_captures_road_rejection_geometry(tmp_path):
    observer = RuntimeObserver(
        {"console": False, "failure_bundle_cooldown_seconds": 1.0},
        tmp_path,
    )
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    now = time.monotonic()
    base = {
        "nfs_policy_version": 11,
        "nfs_blind_moving_restarts": 0,
        "nfs_wrong_way_restarts": 0,
        "nfs_road_confidence": 0.0,
        "nfs_road_rejection_reason": "reverse-perspective",
        "nfs_road_width": 0.31,
        "nfs_road_coverage": 0.54,
        "nfs_road_center_contact": 0.42,
    }
    observer.record_cycle(1, frame, None, base, "moving-blind", now)
    failed = dict(base)
    failed["nfs_blind_moving_restarts"] = 1
    observer.record_cycle(2, frame, frame, failed, "hard restart", now + 2.0)

    bundles = [path for path in (tmp_path / "failures").iterdir() if path.is_dir()]
    assert len(bundles) == 1
    payload = json.loads((bundles[0] / "state.json").read_text())
    assert "nfs-moving-blind-restart" in payload["reason"]
    assert payload["state"]["nfs_road_rejection_reason"] == "reverse-perspective"
    assert payload["state"]["nfs_road_width"] == 0.31


def test_summary_reads_session_and_runtime_logs(tmp_path):
    (tmp_path / "session.json").write_text(
        json.dumps(
            {
                "games_started": 4,
                "games_completed": 3,
                "progress_recoveries": 2,
                "hard_recoveries": 1,
                "unknown_captures": 5,
            }
        )
    )
    (tmp_path / "events.jsonl").write_text(
        json.dumps({"kind": "decision", "action": "snap ball"}) + "\n"
    )
    (tmp_path / "heartbeat.jsonl").write_text(
        json.dumps({"kind": "heartbeat", "uptime_seconds": 3661}) + "\n"
    )
    (tmp_path / "input.jsonl").write_text(
        json.dumps({"kind": "tap", "action": "cross"}) + "\n"
    )
    (tmp_path / "failures").mkdir()
    (tmp_path / "failures" / "one").mkdir()

    summary = summarize_runtime(tmp_path)
    assert summary["games_started"] == 4
    assert summary["games_completed"] == 3
    assert summary["uptime_seconds"] == 3661
    assert summary["failure_bundles"] == 1
    assert summary["input_kinds"]["tap"] == 1


def test_command_snapshot_tracks_subthreshold_changes_without_extra_logs():
    events = []
    c = TracingController(FakeController(), events.append, stick_interval_seconds=99.0)
    assert c.command_snapshot()["known"] is False
    c.release_all()
    c.set_left_stick(.4, .5)
    before = c.command_snapshot()
    c.set_left_stick(.41, .51)
    after = c.command_snapshot()
    assert after["known"]
    assert after["left"] == [.41, .51]
    assert after["epoch"] == before["epoch"] + 1
    assert before["left"] == [.4, .5]
    assert sum(event.kind == "left_stick" for event in events) == 1
    c.set_left_stick(.41, .51)
    assert c.command_snapshot() == after
    c.tap("cross")
    assert c.command_snapshot()["epoch"] == after["epoch"] + 1
    c.hold("r2")
    assert c.command_snapshot()["held"] == ["r2"]
    c.release("r2")
    assert c.command_snapshot()["held"] == []
    c.release_all()
    assert c.command_snapshot()["left"] == [0.0, 0.0]
    assert c.command_snapshot()["right"] == [0.0, 0.0]
    assert c.command_snapshot()["session"] != TracingController(FakeController(), events.append).command_snapshot()["session"]


def test_failed_controller_operation_invalidates_snapshot_until_reset(monkeypatch):
    inner = FakeController()
    c = TracingController(inner, lambda event: None)
    c.release_all()
    def fail(*args):
        raise RuntimeError("backend failure")
    monkeypatch.setattr(inner, "set_left_stick", fail)
    with pytest.raises(RuntimeError):
        c.set_left_stick(.5, .5)
    assert not c.command_snapshot()["known"]
    c.release_all()
    assert c.command_snapshot()["known"]
    c.set_right_stick(0.0, 0.0)


def test_release_all_resets_stick_sampling_baseline():
    events = []
    c = TracingController(FakeController(), events.append, stick_interval_seconds=99.0)
    c.set_left_stick(.5, .5)
    c.release_all()
    c.set_left_stick(.5, .5)
    assert sum(event.kind == "left_stick" for event in events) == 2


def _fresh_semantic():
    return {
        "pine_available": True, "pine_verified": True, "pine_stale": False,
        "pine_sampled_at": 10.0,
    }


def _associate(before, after, semantic):
    return semantic_command_evidence(
        before, after, semantic, decision_time=10.0, poll_begin=10.01, poll_end=10.02,
    )


def test_fresh_read_is_associated_with_pre_policy_snapshot():
    c = TracingController(FakeController(), lambda event: None)
    c.release_all()
    c.set_left_stick(0.0, .6)
    snap = c.command_snapshot()
    result = _associate(snap, c.command_snapshot(), _fresh_semantic())
    c.set_left_stick(.6, 0.0)
    assert result["commands"]["left"] == [0.0, .6]
    assert result["pine_sampled_at"] == 10.0
    assert result["poll_begin_monotonic"] == 10.01
    assert result["poll_end_monotonic"] == 10.02
    assert _associate(snap, c.command_snapshot(), _fresh_semantic()) is None


@pytest.mark.parametrize("change", [
    {"pine_sampled_at": 9.5}, {"pine_stale": True}, {"pine_verified": False},
    {"pine_available": False},
])
def test_cached_or_untrusted_semantics_cannot_claim_current_commands(change):
    c = TracingController(FakeController(), lambda event: None)
    c.release_all()
    snap = c.command_snapshot()
    assert _associate(snap, snap, {**_fresh_semantic(), **change}) is None
    c.set_left_stick(2.0, 0.0)
    invalid = c.command_snapshot()
    assert _associate(invalid, invalid, _fresh_semantic()) is None
