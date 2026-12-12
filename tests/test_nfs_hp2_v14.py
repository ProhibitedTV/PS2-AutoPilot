from __future__ import annotations

import numpy as np
import pytest

from ps2_autopilot.controllers.base import Controller
from ps2_autopilot.nfs_hp2_hud import GameplayHudObservation
from ps2_autopilot.nfs_hp2_vision import RoadObservation
from ps2_autopilot.profiles.base import ProfileContext
from ps2_autopilot.profiles.nfs_hot_pursuit_2 import NfsPhase
from ps2_autopilot.profiles.nfs_hot_pursuit_2_v14 import NfsHotPursuit2V14Profile
from ps2_autopilot.vision import TemplateMatch


class FakeController(Controller):
    def __init__(self) -> None:
        self.events: list[tuple] = []

    def tap(self, action: str, duration: float = 0.08) -> None:
        self.events.append(("tap", action, duration))

    def hold(self, action: str) -> None:
        self.events.append(("hold", action))

    def release(self, action: str) -> None:
        self.events.append(("release", action))

    def release_all(self) -> None:
        self.events.append(("release_all",))

    def set_left_stick(self, x: float, y: float) -> None:
        self.events.append(("left_stick", x, y))

    def set_right_stick(self, x: float, y: float) -> None:
        self.events.append(("right_stick", x, y))


def _ctx(
    *,
    now: float,
    name: str | None = None,
    score: float = 0.0,
    motion: float = 0.0,
) -> ProfileContext:
    template = None if name is None else TemplateMatch(name, score)
    return ProfileContext(
        frame=np.zeros((360, 640, 3), dtype=np.uint8),
        motion=motion,
        template=template,
        now=now,
    )


def test_pending_semantic_confirm_interlocks_generic_bootstrap():
    profile = NfsHotPursuit2V14Profile(
        {
            "replay_visual_enabled": False,
            "semantic_hint_hold_seconds": 0.5,
            "semantic_hint_min_score": 0.24,
            "menu_action_seconds": 0.05,
            "menu_progress_timeout_seconds": 1.0,
            "bootstrap_stable_seconds": 0.35,
        }
    )
    controller = FakeController()

    # First weak frame starts the semantic hold; second earns World Racing and
    # emits the evidence-backed Confirm transaction.
    profile.tick(
        controller,
        _ctx(
            now=10.0,
            name="nfs_main_menu_world_racing_selected_02",
            score=0.30,
        ),
    )
    profile.tick(
        controller,
        _ctx(
            now=10.6,
            name="nfs_main_menu_world_racing_selected_03",
            score=0.30,
        ),
    )

    taps = [event for event in controller.events if event[0] == "tap"]
    assert [event[1] for event in taps] == ["confirm"]
    assert profile.pending_menu_action == "confirm"

    # The selected-row template disappears during transition. V3 keeps the pending
    # transaction alive; V14 must prevent V6 from injecting Start/Down/Confirm.
    controller.events.clear()
    action = profile.tick(controller, _ctx(now=10.8))

    assert "bootstrap interlocked" in action
    assert profile.pending_menu_action == "confirm"
    assert not any(event[0] == "tap" for event in controller.events)
    assert profile.bootstrap_actions == 0
    assert profile.menu_bootstrap_interlock_ticks == 1
    assert profile.menu_bootstrap_interlock_events == 1


def test_interlock_releases_after_ambiguous_transaction_timeout():
    profile = NfsHotPursuit2V14Profile(
        {
            "replay_visual_enabled": False,
            "semantic_hint_hold_seconds": 0.5,
            "menu_action_seconds": 0.05,
            "menu_progress_timeout_seconds": 1.0,
            "bootstrap_stable_seconds": 0.35,
        }
    )
    controller = FakeController()

    profile.tick(
        controller,
        _ctx(
            now=20.0,
            name="nfs_main_menu_world_racing_selected_02",
            score=0.30,
        ),
    )
    profile.tick(
        controller,
        _ctx(
            now=20.6,
            name="nfs_main_menu_world_racing_selected_03",
            score=0.30,
        ),
    )
    assert profile.pending_menu_action == "confirm"

    profile.tick(controller, _ctx(now=20.8))
    assert profile.menu_bootstrap_interlock_ticks >= 1

    # V3 clears an unresolved ambiguous transition after 2x the menu progress
    # timeout. Bootstrap may resume only after that owner has released the transaction.
    controller.events.clear()
    action = profile.tick(controller, _ctx(now=22.8))
    assert profile.pending_menu_action is None
    assert "bootstrap interlocked" not in action
    assert not profile._menu_bootstrap_interlock_active


def test_bootstrap_still_operates_when_no_menu_transaction_exists():
    profile = NfsHotPursuit2V14Profile(
        {
            "replay_visual_enabled": False,
            "bootstrap_stable_seconds": 0.35,
            "menu_action_seconds": 0.05,
        }
    )
    controller = FakeController()

    profile.tick(controller, _ctx(now=30.0))
    profile.tick(controller, _ctx(now=30.4))

    taps = [event for event in controller.events if event[0] == "tap"]
    assert [event[1] for event in taps] == ["start"]
    assert profile.bootstrap_actions == 1
    assert profile.menu_bootstrap_interlock_ticks == 0


def test_v14_telemetry_exposes_interlock_state():
    profile = NfsHotPursuit2V14Profile({"replay_visual_enabled": False})
    ctx = _ctx(now=40.0)
    profile.pending_menu_action = "confirm"
    profile.pending_menu_screen = profile._screen_from_template(
        "nfs_main_menu_world_racing_selected_02"
    )
    profile.pending_menu_since = 39.0
    controller = FakeController()

    profile._bootstrap_tick(controller, ctx)
    state = profile.telemetry(ctx)

    assert state["nfs_policy_version"] == 14
    assert state["nfs_menu_bootstrap_interlock_active"] is True
    assert state["nfs_menu_bootstrap_interlock_ticks"] == 1
    assert state["nfs_menu_bootstrap_interlock_events"] == 1
    assert state["nfs_menu_bootstrap_interlock_pending_action"] == "confirm"
    assert state["nfs_menu_bootstrap_interlock_pending_age"] == 1.0


@pytest.mark.parametrize("next_time", [12.0, 10.0, 9.9])
def test_steering_prediction_reseeds_after_gap_or_nonadvancing_clock(next_time):
    profile = NfsHotPursuit2V14Profile({})
    profile.last_prediction_at = 10.0
    profile.previous_center_x = -0.65
    profile.previous_curvature = -0.4
    profile.center_rate = 2.0
    profile.curvature_rate = -2.0
    profile.road = RoadObservation(0.9, 0.25, 0.15, 0.55, 0.35, 0.4)

    ctx = _ctx(now=next_time)
    profile._update_prediction(ctx)

    assert profile.center_rate == 0.0
    assert profile.curvature_rate == 0.0
    assert profile.predicted_center_x == pytest.approx(0.25)
    assert profile.predicted_curvature == pytest.approx(0.15)
    assert profile.last_prediction_at == next_time
    assert profile.telemetry(ctx)["nfs_steering_prediction_resets"] == 1


def test_steering_prediction_keeps_lead_for_contiguous_road_samples():
    profile = NfsHotPursuit2V14Profile(
        {"steering_prediction_seconds": 0.15, "center_rate_gain": 1.0}
    )
    profile.road = RoadObservation(0.9, 0.0, 0.0, 0.55, 0.35, 0.4)
    profile._update_prediction(_ctx(now=10.0))
    profile.road = RoadObservation(0.9, 0.1, 0.05, 0.55, 0.35, 0.4)
    profile._update_prediction(_ctx(now=10.1))

    assert profile.center_rate > 0.0
    assert profile.predicted_center_x > profile.road.center_x
    assert profile.steering_prediction_resets == 0


def test_moving_blind_breaks_old_stall_evidence_before_road_reacquisition():
    profile = NfsHotPursuit2V14Profile(
        {"launch_guard_seconds": 1.0, "stall_seconds": 1.8}
    )
    controller = FakeController()
    profile.phase = NfsPhase.RACING
    profile.phase_since = 0.0
    profile.hud = GameplayHudObservation(0.95, 0.95, 0.95, 0.95, 0.80)
    good_road = RoadObservation(0.9, 0.0, 0.0, 0.55, 0.35, 0.4)

    profile.road = good_road
    profile._drive(controller, _ctx(now=10.0, motion=0.0))
    assert profile.low_motion_since == 10.0

    profile.road = RoadObservation.unavailable("no-corridor")
    action = profile._drive(controller, _ctx(now=11.0, motion=0.03))
    assert action.startswith("v11 moving-blind")
    assert profile.low_motion_since is None

    profile.road = good_road
    profile._drive(controller, _ctx(now=12.0, motion=0.0))
    assert profile.low_motion_since == 12.0
    assert profile.stall_recoveries == 0
    assert profile.telemetry(_ctx(now=12.0))["nfs_stall_evidence_resets"] == 1

    # Continuous fresh low-motion evidence still earns a genuine recovery.
    profile._drive(controller, _ctx(now=14.0, motion=0.0))
    assert profile.stall_recoveries == 1


def test_launch_guard_clears_previous_race_stall_timer():
    profile = NfsHotPursuit2V14Profile({"launch_guard_seconds": 4.0})
    profile.phase = NfsPhase.RACING
    profile.phase_since = 20.0
    profile.low_motion_since = 10.0
    profile.road = RoadObservation(0.9, 0.0, 0.0, 0.55, 0.35, 0.4)
    action = profile._drive(FakeController(), _ctx(now=20.2, motion=0.0))

    assert action.startswith("v11 launch guard")
    assert profile.low_motion_since is None
    assert profile.stall_evidence_resets == 1
    assert profile.stall_recoveries == 0


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_every_corner_steering_output_respects_cap_without_losing_braking(direction):
    profile = NfsHotPursuit2V14Profile(
        {
            "launch_guard_seconds": 1.0,
            "racing_max_steer": 0.62,
            "steering_smoothing": 0.0,
            "corner_brake_threshold": 0.86,
        }
    )
    controller = FakeController()
    profile.phase = NfsPhase.RACING
    profile.phase_since = 0.0
    profile.road = RoadObservation(
        0.9, direction * 0.9, direction * 0.6, 0.55, 0.35, 0.4
    )

    profile._drive(controller, _ctx(now=10.0, motion=0.03))

    outputs = [event[1] for event in controller.events if event[0] == "left_stick"]
    assert outputs
    assert all(abs(value) <= 0.62 for value in outputs)
    assert outputs[-1] == pytest.approx(direction * 0.62)
    assert profile.turn_demand >= profile.corner_brake_threshold
    assert ("release", profile.accelerate_action) in controller.events
    assert any(event[:2] == ("tap", profile.brake_action) for event in controller.events)


@pytest.mark.parametrize("layer", ["hazard", "shortcut"])
def test_layered_racing_bias_never_sends_uncapped_stick(layer, monkeypatch):
    profile = NfsHotPursuit2V14Profile(
        {
            "launch_guard_seconds": 1.0,
            "racing_max_steer": 0.40,
            "steering_smoothing": 0.0,
            "hazard_steer_blend": 1.0,
            "shortcut_strength": 0.90,
            "shortcut_blend": 1.0,
        }
    )
    controller = FakeController()
    profile.phase = NfsPhase.RACING
    profile.phase_since = 0.0
    profile.road = RoadObservation(0.9, 0.0, 0.0, 0.55, 0.35, 0.4)
    if layer == "hazard":
        monkeypatch.setattr(profile, "_hazard_bias", lambda now: (1.0, 0.9, "roadblock"))
    else:
        monkeypatch.setattr(profile, "_hazard_bias", lambda now: (0.0, 0.0, None))
        monkeypatch.setattr(profile, "_shortcut_active", lambda now: True)
        profile.shortcut_bias = 1.0

    profile._drive(controller, _ctx(now=10.0, motion=0.03))

    outputs = [event[1] for event in controller.events if event[0] == "left_stick"]
    assert len(outputs) >= 3
    assert all(abs(value) <= 0.40 for value in outputs)
    assert outputs[-1] == pytest.approx(0.40)
    assert profile.last_steer == pytest.approx(0.40)
    if layer == "hazard":
        assert profile.hazard_avoid_ticks == 1
        assert ("release", profile.accelerate_action) in controller.events
    else:
        assert profile.shortcut_ticks == 1
