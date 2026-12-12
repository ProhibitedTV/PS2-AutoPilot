from __future__ import annotations

import numpy as np
import pytest

from ps2_autopilot.jak_skill_engine import ActiveSkill
from ps2_autopilot.profiles.base import ProfileContext
from ps2_autopilot.profiles.jak_and_daxter_v22_hardened import JakAndDaxterV22Profile


def _context(*, x=0.0, grounded=True, stale=False, motion=0.05, now=2.0):
    return ProfileContext(
        frame=np.zeros((240, 320, 3), dtype=np.uint8),
        motion=motion,
        template=None,
        now=now,
        semantic={
            "pine_available": True,
            "pine_verified": True,
            "pine_schema_verified": True,
            "pine_stale": stale,
            "jak_x": x,
            "jak_y": 0.0,
            "jak_z": 0.0,
            "jak_grounded": grounded,
        },
    )


def _skill():
    return ActiveSkill(
        name="platform_chain",
        phase="verify",
        started_at=1.0,
        phase_started_at=1.8,
        phase_until=2.2,
        timeout_at=3.8,
        start_position=(0.0, 0.0, 0.0),
        payload={"min_displacement": 0.28},
    )


@pytest.mark.parametrize("x", [0.0, 0.10, 0.27])
def test_camera_motion_cannot_override_verified_position_shortfall(x):
    profile = JakAndDaxterV22Profile({"learning_enabled": False})
    profile.learning_position_validated = True
    profile.learning_current_position = (x, 0.0, 0.0)

    assert not profile._verify_atomic_skill(_skill(), _context(x=x))
    assert profile.v22_semantic_shortfall_rejections == 1
    assert profile.v22_motion_verifications == 0
    assert profile.v22_semantic_verifications == 0


def test_fresh_position_and_landing_verify_platform_chain():
    profile = JakAndDaxterV22Profile({"learning_enabled": False})
    profile.learning_position_validated = True
    assert not profile._verify_atomic_skill(_skill(), _context(x=0.50, grounded=False))
    assert profile._verify_atomic_skill(_skill(), _context(x=0.50, motion=0.0))
    assert profile.v22_semantic_verifications == 1
    assert profile.v22_grounded_verifications == 1


@pytest.mark.parametrize("validated, stale", [(False, False), (True, True)])
def test_motion_fallback_remains_available_without_trusted_displacement(validated, stale):
    profile = JakAndDaxterV22Profile({"learning_enabled": False})
    profile.learning_position_validated = validated
    profile.learning_current_position = None

    assert profile._verify_atomic_skill(_skill(), _context(stale=stale))
    assert profile.v22_motion_verifications == 1
    assert profile.v22_semantic_shortfall_rejections == 0


@pytest.mark.parametrize("stale", [False, True])
def test_retry_commit_reseeds_position_after_recovery(stale):
    profile = JakAndDaxterV22Profile({"learning_enabled": False})
    profile.learning_position_validated = True
    profile.learning_current_position = (0.0, 0.0, 0.0)
    profile._begin_atomic(
        "platform_chain",
        _context(now=1.0),
        heading=0.0,
        forward=0.5,
        reason="retry-baseline-test",
        payload={"min_displacement": 0.28, "max_retries": 1},
    )
    skill = profile.atomic_skills.active
    assert skill is not None
    deadline = skill.timeout_at
    profile.atomic_skills.transition("verify", now=1.5)
    profile._retry_or_fail(None, _context(now=1.6), skill)
    assert skill.phase == "recover"
    profile._service_atomic_skill(None, _context(x=0.5, now=1.9))
    assert skill.phase == "align"
    assert skill.start_position == (0.0, 0.0, 0.0)

    profile._service_atomic_skill(None, _context(x=0.6, stale=stale, now=2.1))
    assert skill.phase == "first-air"
    assert skill.timeout_at == deadline
    assert skill.retries == 1
    assert profile.v22_retry_baseline_resets == 1
    if stale:
        assert skill.start_position is None
    else:
        assert skill.start_position == (0.6, 0.0, 0.0)
        # Recovery moved 0.6 units, but the actual retry only moved 0.1.
        assert not profile._verify_atomic_skill(skill, _context(x=0.7, now=2.5))
        assert profile._verify_atomic_skill(skill, _context(x=1.0, now=2.6))


def test_initial_commit_preserves_existing_displacement_baseline():
    profile = JakAndDaxterV22Profile({"learning_enabled": False})
    profile.learning_position_validated = True
    profile.learning_current_position = (0.0, 0.0, 0.0)
    profile._begin_atomic(
        "platform_chain",
        _context(now=1.0),
        heading=0.0,
        forward=0.5,
        reason="initial-baseline-test",
    )
    skill = profile.atomic_skills.active
    assert skill is not None
    profile._service_atomic_skill(None, _context(x=0.1, now=1.2))
    assert skill.start_position == (0.0, 0.0, 0.0)
    assert profile.v22_retry_baseline_resets == 0
