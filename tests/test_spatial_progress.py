from __future__ import annotations

import numpy as np
import pytest

from ps2_autopilot.profiles.base import ProfileContext
from ps2_autopilot.profiles.jak_and_daxter_v22_hardened import JakAndDaxterV22Profile
from ps2_autopilot.spatial_progress import SpatialProgressMonitor, SpatialRouteCycleMonitor
from ps2_autopilot.jak_objectives import GeyserObjective, PlannerSnapshot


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


def test_route_cycle_requires_repeated_meaningful_transitions():
    monitor = SpatialRouteCycleMonitor(cell_size=3.0, max_gap_seconds=1.0)
    for i, x in enumerate((0.2, 3.2, 6.2, 0.2, 3.2)):
        assert monitor.observe((x, 0.0, 0.0), i * 0.2) == 0
    assert monitor.observe((6.2, 0.0, 0.0), 1.0) == 3
    assert monitor.observe((9.2, 0.0, 0.0), 1.2) == 0


def test_route_cycle_rejects_boundary_jitter_and_resets_on_gap():
    monitor = SpatialRouteCycleMonitor(cell_size=3.0, max_gap_seconds=1.0)
    for i, x in enumerate((2.99, 3.01) * 20):
        assert monitor.observe((x, 0.0, 0.0), i * 0.1) == 0
    assert len(monitor.cells) == 1
    for i, x in enumerate((0.1, 3.1, 0.1, 3.1)):
        period = monitor.observe((x, 0.0, 0.0), 5.0 + i * 0.2)
    assert period == 2
    assert monitor.observe((0.1, 0.0, 0.0), 7.0) == 0
    assert len(monitor.cells) == 1
    assert monitor.observe(None, 7.1) == 0
    assert not monitor.cells


def _feed_cycle(p):
    size = p.objective_planner.position_bucket_size
    for i, x in enumerate((0.1, size + 0.1, 0.1, size + 0.1)):
        p._refresh_mobility_stall(_ctx(10.0 + i * 0.2, x=x))
    return _ctx(10.6, x=size + 0.1)


@pytest.mark.parametrize("stage,replan_due,expected", [
    (GeyserObjective.FIRST_CELL, True, True),
    (GeyserObjective.FIRST_CELL, False, False),
    (GeyserObjective.RETURN_WARP, True, False),
    (GeyserObjective.COMPLETE, True, False),
])
def test_jak_route_cycle_requires_overdue_exploration(tmp_path, stage, replan_due, expected):
    p = _profile(tmp_path)
    p.objective = PlannerSnapshot(stage=stage, replan_due=replan_due)
    ctx = _feed_cycle(p)
    assert p.spatial_route.period == 2
    assert p._mobility_due(ctx) is expected


def test_jak_progress_breaks_cycle_and_relocation_respects_cooldown(tmp_path):
    p = _profile(tmp_path)
    p.objective = PlannerSnapshot(replan_due=True)
    ctx = _feed_cycle(p)
    assert p._spatial_route_due(ctx)
    p.next_stagnation_macro_at = 20.0
    assert not p._spatial_route_due(ctx)
    p.next_stagnation_macro_at = 0.0
    p.objective_planner.progress_events += 1
    p._refresh_mobility_stall(_ctx(10.8, x=0.1))
    assert p.spatial_route.period == 0
    assert not p._spatial_route_due(_ctx(10.8))


def test_overdue_cycle_dispatches_existing_relocation_macro(tmp_path, monkeypatch):
    p = _profile(tmp_path)
    p.objective = PlannerSnapshot(replan_due=True)
    ctx = _feed_cycle(p)
    calls = []
    controller = object()
    monkeypatch.setattr(p, "_service_navigation_commit", lambda c, t: calls.append((c, t)) or "relocate")
    assert p._start_mobility_probe(controller, ctx) == "relocate"
    assert calls == [(controller, ctx)]
    assert p.navigation_commit_active
    assert p.navigation_commit_reason == "spatial-route-cycle"
    assert p.v22_spatial_route_relocations == 1
    assert p.next_stagnation_macro_at > ctx.now
    assert p.spatial_route.period == 0
    assert not p.atomic_skills.is_active
