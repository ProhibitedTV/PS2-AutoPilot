from __future__ import annotations

from ps2_autopilot.jak_knowledge import JakProgression
from ps2_autopilot.jak_objectives import GeyserObjective, GeyserRockPlanner


def _planner():
    return GeyserRockPlanner({
        "geyser_baseline_power_cells": 0,
        "geyser_baseline_orbs": 0,
        "geyser_baseline_scout_flies": 0,
        "objective_replan_seconds": 12,
    })


def _pine(**counts):
    return {"pine_available": True, "pine_verified": True, **counts}


def test_hidden_hud_does_not_reset_objective_or_progress_timer():
    planner = _planner()
    planner.observe(JakProgression(0, 0, 0), {}, 0.0)
    first = planner.observe(JakProgression(3, 12, 7), {}, 2.0)
    assert first.stage is GeyserObjective.CLIFF_CELL
    events = planner.progress_events
    changes = planner.stage_changes

    missing = planner.observe(JakProgression(), {}, 15.0)
    assert missing.stage is GeyserObjective.CLIFF_CELL
    assert missing.cells_delta == 3
    assert missing.flies_delta == 7
    assert missing.orbs_delta == 12
    assert missing.progress_source == "cached"
    assert missing.replan_due
    assert missing.no_progress_age == 13.0
    assert planner.progress_events == events
    assert planner.stage_changes == changes

    returned = planner.observe(JakProgression(3, 12, 7), {}, 16.0)
    assert returned.replan_due
    assert planner.progress_events == events


def test_partial_pine_update_preserves_other_collectibles_and_counts_real_gain():
    planner = _planner()
    planner.observe(JakProgression(1, 5, 2), {}, 1.0)
    events = planner.progress_events
    missing = planner.observe(JakProgression(), _pine(precursor_orbs=6), 2.0)
    assert missing.stage is GeyserObjective.SCOUT_FLIES
    assert missing.cells_delta == 1
    assert missing.orbs_delta == 6
    assert missing.flies_delta == 2
    assert planner.progress_events == events + 1
    advanced = planner.observe(JakProgression(), _pine(power_cells=4), 3.0)
    assert advanced.stage is GeyserObjective.RETURN_WARP
    assert advanced.orbs_delta == 6


def test_observed_decrease_is_not_hidden_by_cache():
    planner = _planner()
    planner.observe(JakProgression(4, 12, 7), {}, 1.0)
    planner.observe(JakProgression(), {}, 2.0)
    reset = planner.observe(JakProgression(0, 0, 0), {}, 3.0)
    assert reset.stage is GeyserObjective.FIRST_CELL
    assert reset.cells_delta == 0
    assert reset.flies_delta == 0


def test_missing_counts_at_start_remain_unknown():
    planner = _planner()
    snapshot = planner.observe(JakProgression(), {}, 1.0)
    assert snapshot.cells_delta is None
    assert snapshot.flies_delta is None
    assert snapshot.progress_source == "unknown"
    assert planner.progress_events == 0
