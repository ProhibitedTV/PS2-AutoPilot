from __future__ import annotations

import numpy as np
import pytest

from ps2_autopilot.profiles.base import ProfileContext
from ps2_autopilot.profiles.jak_and_daxter_v22_hardened import JakAndDaxterV22Profile
from ps2_autopilot.spatial_progress import SpatialProgressMonitor


def test_small_steps_accumulate_and_jitter_does_not_reset():
    monitor = SpatialProgressMonitor(radius=0.15, max_gap_seconds=1.0)
    assert monitor.observe((0.0, 0.0, 0.0), 0.0) == 0.0
    assert monitor.observe((0.05, 0.0, 0.0), 0.2) == 0.0
    assert monitor.observe((0.10, 0.0, 0.0), 0.4) == 0.0
    assert monitor.observe((0.16, 0.0, 0.0), 0.6) == 0.6


def test_missing_and_discontinuous_samples_restart_window():
    monitor = SpatialProgressMonitor(radius=0.15, max_gap_seconds=1.0)
    pos = (0.0, 0.0, 0.0)
    monitor.observe(pos, 1.0)
    assert monitor.observe(None, 1.2) is None
    assert monitor.observe(pos, 1.3) == 1.3
    assert monitor.observe(pos, 3.0) == 3.0
    assert monitor.observe(pos, 2.0) == 2.0
    assert monitor.observe((float("nan"), 0.0, 0.0), 2.1) is None


def _ctx(now, *, x=0.0, grounded=True, stale=False, motion=0.05):
    return ProfileContext(
        np.zeros((32, 32, 3), dtype=np.uint8), motion, None, now,
        semantic={
            "pine_available": True, "pine_verified": True,
            "pine_schema_verified": True, "pine_stale": stale,
            "jak_x": x, "jak_y": 0.0, "jak_z": 0.0,
            "jak_grounded": grounded,
        },
    )


def _profile(tmp_path):
    p = JakAndDaxterV22Profile({
        "ocr_enabled": False, "learning_enabled": False,
        "learning_memory_path": str(tmp_path / "experience.json"),
        "mobility_stall_seconds": 1.15,
    })
    p.learning_position_validated = True
    return p


def test_camera_motion_cannot_mask_stationary_grounded_jak(tmp_path):
    p = _profile(tmp_path)
    for now in (1.0, 1.5, 2.0, 2.2):
        p._refresh_mobility_stall(_ctx(now))
    assert p._mobility_due(_ctx(2.2))
    p._refresh_mobility_stall(_ctx(2.3, x=0.3))
    assert not p._mobility_due(_ctx(2.3))


@pytest.mark.parametrize("interruption", ["airborne", "stale", "navigation"])
def test_spatial_stall_does_not_cross_interrupted_windows(tmp_path, interruption):
    p = _profile(tmp_path)
    p._refresh_mobility_stall(_ctx(1.0))
    p._refresh_mobility_stall(_ctx(1.5))
    p.navigation_commit_active = interruption == "navigation"
    p._refresh_mobility_stall(_ctx(
        1.8, grounded=interruption != "airborne", stale=interruption == "stale",
    ))
    assert p.mobility_low_motion_since is None
    p.navigation_commit_active = False
    p._refresh_mobility_stall(_ctx(2.0))
    assert not p._mobility_due(_ctx(2.0))
    assert p.spatial_progress.since == 2.0


def test_unvalidated_position_preserves_optical_stall_fallback(tmp_path):
    p = _profile(tmp_path)
    p.learning_position_validated = False
    p._refresh_mobility_stall(_ctx(1.0, motion=0.0))
    p._refresh_mobility_stall(_ctx(2.2, motion=0.0))
    assert p._mobility_due(_ctx(2.2))
    assert p.spatial_progress.anchor is None
