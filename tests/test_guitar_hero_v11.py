from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from ps2_autopilot.controllers.base import Controller
from ps2_autopilot.guitar_hero_vision_v11 import GuitarHeroVisionV11
from ps2_autopilot.profiles.base import ProfileContext
from ps2_autopilot.profiles.guitar_hero_types import GuitarHeroPhase, GuitarHeroScreen
from ps2_autopilot.profiles.guitar_hero_v11 import GuitarHeroV11Profile


COLORS = (
    (0, 255, 0),
    (0, 0, 255),
    (0, 255, 255),
    (255, 0, 0),
    (0, 128, 255),
)
RECEPTOR_X = (200, 260, 320, 380, 440)
RECEPTOR_Y = 400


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


def _ctx(frame: np.ndarray, now: float, motion: float = 0.0) -> ProfileContext:
    return ProfileContext(frame=frame, motion=motion, template=None, now=now)


def _cfg(**overrides) -> dict:
    cfg = {
        "difficulty": "easy",
        "menu_stable_seconds": 0.0,
        "failed_menu_settle_seconds": 0.0,
        "failed_confirm_retry_seconds": 0.5,
        "failure_transition_seconds": 5.0,
        "receptor_x_min": 0.20,
        "receptor_x_max": 0.85,
        "receptor_lock_threshold": 0.78,
        "receptor_lock_frames": 3,
        "receptor_candidate_limit": 4,
        "note_trigger_gap": 0.030,
        "note_receptor_exclusion": 0.024,
        "note_lane_half_width": 0.032,
        "hit_threshold": 0.50,
        "hit_reset_threshold": 0.10,
    }
    cfg.update(overrides)
    return cfg


def _highway() -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (28, 24, 22)
    for x, color in zip(RECEPTOR_X, COLORS, strict=True):
        cv2.circle(frame, (x, RECEPTOR_Y), 11, color, -1)
        cv2.circle(frame, (x, RECEPTOR_Y), 5, (35, 35, 35), -1)
    return frame


def _failed_card(selected: int = 1) -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (38, 22, 26)
    cv2.rectangle(frame, (120, 55), (520, 400), (22, 28, 31), -1)
    for y, x0, x1 in (
        (95, 185, 455),
        (130, 170, 470),
        (165, 225, 415),
        (205, 225, 415),
        (245, 225, 415),
    ):
        cv2.rectangle(frame, (x0, y), (x1, y + 22), (238, 238, 238), -1)
    rows = ((282, 210, 440), (326, 220, 430), (360, 220, 430))
    for index, (y, x0, x1) in enumerate(rows):
        color = (0, 235, 245) if index == selected else (238, 238, 238)
        cv2.rectangle(frame, (x0, y), (x1, y + 24), color, -1)
    cv2.rectangle(frame, (70, 430), (185, 478), (30, 145, 35), -1)
    cv2.rectangle(frame, (390, 430), (520, 478), (145, 145, 145), -1)
    return frame


def _title_like_transition() -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (30, 25, 35)
    # Deliberately satisfy V4's broad image-only title topology. The old policy would
    # reset to BOOT here; V11 may instead conservatively wait or legitimately claim a
    # downstream route, but it must never treat this image-only collision as TITLE.
    cv2.rectangle(frame, (150, 80), (490, 320), (210, 210, 210), -1)
    cv2.rectangle(frame, (180, 355), (460, 390), (225, 225, 225), -1)
    return frame


def test_locked_highway_uses_fast_local_support_after_initial_geometry_lock():
    vision = GuitarHeroVisionV11(_cfg())
    for _ in range(3):
        vision.analyze(_highway())
    assert vision.layout_locked is True
    full_before = vision.full_layout_frames

    obs = vision.analyze(_highway())

    assert obs.gameplay_confidence >= 0.64
    assert vision.fast_layout_frames >= 1
    assert vision.full_layout_frames == full_before
    assert vision.lock_support >= 3


def test_gameplay_mode_can_skip_unneeded_menu_morphology():
    vision = GuitarHeroVisionV11(_cfg())
    vision.skip_menu_scores = True
    obs = vision.analyze(_highway())

    assert vision.menu_score_frames_skipped == 1
    assert obs.main_menu_score == 0.0
    assert obs.setlist_score == 0.0
    assert obs.difficulty_score == 0.0


def test_failed_new_song_transition_cannot_be_reset_to_boot_by_title_false_positive():
    profile = GuitarHeroV11Profile(_cfg(failed_song_action="new_song"))
    controller = FakeController()

    first = profile.tick(controller, _ctx(_failed_card(1), 10.0))
    assert first == "song failed: confirm new_song"
    assert profile.route_stage == "setlist"
    assert profile.phase is GuitarHeroPhase.MENU

    transition = _title_like_transition()
    assert profile._title_splash_score(transition) >= profile.title_splash_threshold
    profile.tick(controller, _ctx(transition, 10.2, motion=0.0))

    # The retained bug was specifically an image-only TITLE claim resetting the whole
    # lifecycle to BOOT. A frame with strong setlist evidence is allowed to advance to
    # difficulty, but the route must stay downstream and must never emit Start.
    assert profile.route_stage in {"setlist", "difficulty"}
    assert profile.phase is GuitarHeroPhase.MENU
    assert profile.screen is not GuitarHeroScreen.TITLE
    taps = [event[1] for event in controller.events if event[0] == "tap"]
    assert "start" not in taps


def test_v11_telemetry_exposes_route_guard_and_fast_path_counters():
    profile = GuitarHeroV11Profile(_cfg())
    controller = FakeController()
    ctx = _ctx(_highway(), 1.0, motion=0.02)
    profile.tick(controller, ctx)
    state = profile.telemetry(ctx)

    assert state["gh_policy_version"] == 11
    assert "gh_fast_layout_frames" in state
    assert "gh_full_layout_frames" in state
    assert "gh_menu_score_frames_skipped" in state
    assert "gh_title_guard_suppressions" in state


def test_full_reacquisition_extracts_each_lane_once_per_frame(monkeypatch):
    from ps2_autopilot.guitar_hero_vision_v8 import GuitarHeroVisionV8

    calls = []
    original = GuitarHeroVisionV8._lane_candidates

    def count_candidates(self, mask):
        calls.append(mask)
        return original(self, mask)

    vision = GuitarHeroVisionV11(_cfg())
    for _ in range(3):
        vision.analyze(_highway())
    assert vision.layout_locked
    monkeypatch.setattr(GuitarHeroVisionV8, "_lane_candidates", count_candidates)

    blank = np.zeros_like(_highway())
    for _ in range(2):
        calls.clear()
        obs = vision.analyze(blank)
        assert len(calls) == 5
        assert len({id(mask) for mask in calls}) == 5
        assert vision.lock_support == 0
        assert obs.hit_strengths == (0.0,) * 5
        assert vision._candidate_cache is None


def test_reacquisition_cache_preserves_uncached_observations():
    from ps2_autopilot.guitar_hero_vision_v8 import GuitarHeroVisionV8

    class UncachedVision(GuitarHeroVisionV11):
        def _lane_candidates(self, mask):
            return GuitarHeroVisionV8._lane_candidates(self, mask)

    cached = GuitarHeroVisionV11(_cfg())
    reference = UncachedVision(_cfg())
    highway = _highway()
    shifted = np.roll(highway, 70, axis=1)
    blank = np.zeros_like(highway)
    frames = [highway] * 4 + [blank, shifted, shifted, shifted, highway]
    for frame in frames:
        observed = cached.analyze(frame)
        expected = reference.analyze(frame)
        assert observed.receptor_centers == expected.receptor_centers
        assert observed.receptor_confidence == expected.receptor_confidence
        assert observed.gameplay_confidence == expected.gameplay_confidence
        assert observed.hit_strengths == expected.hit_strengths
        assert observed.sustains == expected.sustains
        assert cached.note_gaps == reference.note_gaps
        assert cached.lock_support == reference.lock_support
        assert cached.layout_locked == reference.layout_locked


def test_note_velocity_after_single_missing_frame_matches_continuous_motion():
    continuous = GuitarHeroVisionV11(_cfg(approach_missing_grace_frames=1))
    dropout = GuitarHeroVisionV11(_cfg(approach_missing_grace_frames=1))

    continuous._update_lane(0, 0.060)
    continuous._update_lane(0, 0.050)
    expected = continuous._update_lane(0, 0.040)

    dropout._update_lane(0, 0.060)
    assert dropout._update_lane(0, None)[0] is False
    observed = dropout._update_lane(0, 0.040)

    assert expected[0] and observed[0]
    assert observed[1] == pytest.approx(expected[1])
    assert observed[2] == pytest.approx(expected[2])
    assert observed[2] < 0.040  # No early trigger from inflated velocity.


def test_note_velocity_clears_after_missing_grace_and_new_note_backtrack():
    vision = GuitarHeroVisionV11(_cfg(approach_missing_grace_frames=1))
    vision._update_lane(0, 0.060)
    vision._update_lane(0, None)
    vision._update_lane(0, None)
    assert vision._update_lane(0, 0.040) == (False, 0.0, vision.note_trigger_gap)
    assert vision._update_lane(0, 0.030)[0]
    assert vision._update_lane(0, 0.090) == (False, 0.0, vision.note_trigger_gap)
    # Other lanes never inherit a prior note's velocity.
    assert vision._update_lane(1, 0.030) == (False, 0.0, vision.note_trigger_gap)


def test_temporal_reset_reseeds_frame_indices_and_note_history():
    vision = GuitarHeroVisionV11(_cfg())
    vision._update_lane(0, 0.060)
    vision._update_lane(0, 0.040)
    vision._reset_temporal()

    assert vision._update_lane(0, 0.030) == (False, 0.0, vision.note_trigger_gap)
    confirmed, velocity, _ = vision._update_lane(0, 0.020)
    assert confirmed
    assert velocity == pytest.approx(0.010)


def test_repeat_note_gap_inside_cooldown_rearms_for_next_arrival():
    profile = GuitarHeroV11Profile(_cfg(rearm_seconds=0.025, tap_hold_seconds=0.040))
    controller = FakeController()
    blank = replace(
        profile.vision.analyze(_highway()),
        hit_strengths=(0.0,) * 5,
        sustains=(False,) * 5,
    )
    note = replace(blank, hit_strengths=(1.0, 0.0, 0.0, 0.0, 0.0))

    profile._play_tick(controller, note, 10.0)
    profile._play_tick(controller, blank, 10.016)
    profile._play_tick(controller, note, 10.020)
    assert profile.notes_attempted == 1  # Cooldown remains enforced.
    profile._play_tick(controller, note, 10.033)
    assert profile.notes_attempted == 2
    profile._play_tick(controller, note, 10.066)
    assert profile.notes_attempted == 2  # No repeat without a new gap.
    assert [event for event in controller.events if event[:2] == ("hold", "l2")] == [
        ("hold", "l2"),
        ("hold", "l2"),
    ]


def test_rearmed_lane_does_not_retrigger_other_lane_in_chord():
    profile = GuitarHeroV11Profile(_cfg(rearm_seconds=0.025))
    controller = FakeController()
    blank = replace(
        profile.vision.analyze(_highway()),
        hit_strengths=(0.0,) * 5,
        sustains=(False,) * 5,
    )
    chord = replace(blank, hit_strengths=(1.0, 1.0, 0.0, 0.0, 0.0))
    red_only = replace(blank, hit_strengths=(0.0, 1.0, 0.0, 0.0, 0.0))

    profile._play_tick(controller, chord, 10.0)
    profile._play_tick(controller, red_only, 10.016)
    profile._play_tick(controller, chord, 10.033)
    assert profile.notes_attempted == 3
    assert profile.chords_attempted == 1
    assert sum(event[:2] == ("hold", "l2") for event in controller.events) == 2
    assert sum(event[:2] == ("hold", "l1") for event in controller.events) == 1
