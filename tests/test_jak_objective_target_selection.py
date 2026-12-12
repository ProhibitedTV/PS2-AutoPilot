from __future__ import annotations

import numpy as np
import pytest

from ps2_autopilot.jak_objectives import GeyserObjective, PlannerSnapshot
from ps2_autopilot.profiles.jak_and_daxter_v15 import VisualGoal
from ps2_autopilot.profiles.jak_and_daxter_v22_hardened import JakAndDaxterV22Profile


def _profile(stage, flies):
    profile = JakAndDaxterV22Profile({"learning_enabled": False, "ocr_enabled": False})
    profile.objective = PlannerSnapshot(stage=stage, flies_delta=flies)
    return profile


def _goal(kind, score):
    return VisualGoal(kind, 0.0, 0.85, 0.005, 1.0, score)


def _select(profile, monkeypatch, candidates):
    monkeypatch.setattr(profile, "_raw_goal_candidates", lambda frame: candidates)
    return profile._best_visual_goal(np.zeros((32, 32, 3), dtype=np.uint8))


def test_blue_eco_authority_wins_over_higher_scoring_advisory_cell(monkeypatch):
    profile = _profile(GeyserObjective.BLUE_ECO_DOOR, 7)
    cell = _goal("power_cell", 2.5)
    eco = _goal("blue_eco", 2.0)
    assert profile._goal_has_navigation_authority(eco)
    assert not profile._goal_has_navigation_authority(cell)
    assert _select(profile, monkeypatch, [cell, eco]) == eco


@pytest.mark.parametrize("stage", [
    GeyserObjective.BLUE_ECO_DOOR, GeyserObjective.CLIFF_CELL, GeyserObjective.RETURN_WARP,
])
def test_completed_scout_target_is_not_selected_or_given_authority(stage, monkeypatch):
    profile = _profile(stage, 7)
    scout = _goal("scout_box", 2.5)
    orb = _goal("orb", 1.8)
    assert not profile._goal_has_navigation_authority(scout, ignore_cooldown=True)
    assert _select(profile, monkeypatch, [scout, orb]) == orb
    assert _select(profile, monkeypatch, [scout]).kind == "none"


@pytest.mark.parametrize("flies", [None, 6])
def test_unfinished_scouts_remain_eligible(flies, monkeypatch):
    profile = _profile(GeyserObjective.SCOUT_FLIES, flies)
    scout = _goal("scout_box", 2.0)
    assert profile._goal_has_navigation_authority(scout)
    assert _select(profile, monkeypatch, [scout]) == scout


def test_selection_does_not_bypass_navigation_cooldown(monkeypatch):
    profile = _profile(GeyserObjective.BLUE_ECO_DOOR, 7)
    profile._v16_now = 10.0
    profile.reward_control_suppressed_until = 20.0
    eco = _goal("blue_eco", 2.0)
    assert _select(profile, monkeypatch, [eco]) == eco
    assert not profile._goal_has_navigation_authority(eco)
    profile.visual_goal = eco
    profile.visual_goal_stable_frames = profile.goal_stable_frames_required
    assert not profile._visual_goal_actionable()


def test_advisory_candidates_remain_when_no_authorized_target_exists(monkeypatch):
    profile = _profile(GeyserObjective.RETURN_WARP, 7)
    orb = _goal("orb", 1.8)
    assert _select(profile, monkeypatch, [orb]) == orb
    assert not profile._goal_has_navigation_authority(orb)
