from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ps2_autopilot.profiles.base import ProfileContext
from ps2_autopilot.profiles.jak_and_daxter_v22_hardened import JakAndDaxterV22Profile
from ps2_autopilot.spatial_world import SpatialWorldGraph


def graph(path, **extra):
    cfg = {"scope": "test-build:area", "cell_size": 1.0}
    cfg.update(extra)
    return SpatialWorldGraph(path, **cfg)


def test_directed_observations_persist_without_inventing_reverse_edges(tmp_path):
    path = tmp_path / "graph.json"
    g = graph(path)
    g.observe((0.1, 0., 0.), 1.)
    g.observe((0.2, 0., 0.), 1.1)
    g.observe((1.1, 0., 0.), 1.2)
    assert g.nodes == {"0:0:0": 1, "1:0:0": 1}
    assert g.edges == {("0:0:0", "1:0:0"): 1}
    assert g.maybe_save(1.2, force=True)
    restored = graph(path)
    assert restored.edges == g.edges
    restored.observe((2.1, 0., 0.), 2.)
    assert restored.edges == g.edges
    assert graph(path, scope="other-build:area").nodes == {}
    assert graph(path, cell_size=2.0).nodes == {}


@pytest.mark.parametrize("interruption", ["gap", "jump", "missing", "clock"])
def test_no_edge_across_interrupted_samples(tmp_path, interruption):
    g = graph(tmp_path / "graph.json")
    g.observe((0.1, 0., 0.), 1.)
    if interruption == "missing":
        g.observe(None, 1.1)
    g.observe(
        (9.1 if interruption == "jump" else 1.1, 0., 0.),
        {"gap": 3., "clock": 0.9}.get(interruption, 1.2),
    )
    assert len(g.nodes) == 2
    assert not g.edges


def test_capacity_does_not_bridge_unrecorded_nodes(tmp_path):
    g = graph(tmp_path / "graph.json", max_nodes=2, max_edges=1)
    for i, x in enumerate((0.1, 1.1, 2.1, 0.1)):
        g.observe((x, 0., 0.), 1. + i * .1)
    assert len(g.nodes) == 2
    assert g.edges == {("0:0:0", "1:0:0"): 1}


def test_jak_graph_requires_explicit_area_and_verified_build(tmp_path):
    cfg = {"learning_memory_path": str(tmp_path / "experience.json"), "ocr_enabled": False}
    ctx = ProfileContext(
        np.zeros((32, 32, 3), dtype=np.uint8), 0., None, 1.,
        semantic={
            "pine_available": True, "pine_verified": True,
            "pine_schema_verified": True, "pine_semantic_schema": "jak1-goal-symbols-v2",
            "pine_game_id": "TEST", "pine_game_crc": "ABCD",
            "jak_grounded": True, "jak_x": 0.1, "jak_y": 0., "jak_z": 0.,
        },
    )
    disabled = JakAndDaxterV22Profile(cfg)
    disabled.learning_position_validated = True
    disabled._refresh_mobility_stall(ctx)
    assert disabled.world_graph is None
    p = JakAndDaxterV22Profile({**cfg, "world_graph_area": "test-area"})
    p.learning_position_validated = True
    p._refresh_mobility_stall(ctx)
    assert p.world_graph is not None
    assert p.world_graph.nodes == {"0:0:0": 1}
    p._refresh_mobility_stall(replace(ctx, now=1.2, semantic={**ctx.semantic, "jak_x": 3.1}))
    assert len(p.world_graph.edges) == 1
    previous = p.world_graph
    p._refresh_mobility_stall(replace(ctx, now=1.4, semantic={**ctx.semantic, "pine_game_crc": "EFGH"}))
    assert p.world_graph is not previous
    assert p.world_graph.path != previous.path
    assert not p.world_graph.edges
    p._refresh_mobility_stall(replace(ctx, now=1.6, semantic={**ctx.semantic, "pine_game_crc": "EFGH", "pine_stale": True}))
    assert p.world_graph.previous_cell is None


def _route_graph(tmp_path):
    g = graph(tmp_path / "graph.json")
    g.nodes = {"0:0:0": 8, "1:0:0": 5, "2:0:0": 2, "3:0:0": 1, "4:0:0": 1}
    g.edges = {
        ("0:0:0", "1:0:0"): 4,
        ("1:0:0", "2:0:0"): 3,
        ("0:0:0", "3:0:0"): 1,
    }
    return g


def test_route_search_uses_only_observed_direction_and_repeated_edges(tmp_path):
    g = _route_graph(tmp_path)
    assert g.observed_route("0:0:0", "2:0:0") == ("0:0:0", "1:0:0", "2:0:0")
    assert g.observed_route("2:0:0", "0:0:0") is None
    assert g.observed_route("0:0:0", "3:0:0") is None
    assert g.observed_route("0:0:0", "3:0:0", min_observations=1) == ("0:0:0", "3:0:0")
    assert g.observed_route("0:0:0", "4:0:0") is None


def test_exploration_prefers_reachable_less_visited_cells(tmp_path):
    g = _route_graph(tmp_path)
    assert g.exploration_route("0:0:0") == ("0:0:0", "1:0:0", "2:0:0")
    assert g.exploration_route("0:0:0", max_hops=1) == ("0:0:0", "1:0:0")
    assert g.exploration_route("0:0:0", max_hops=0) is None
    assert g.exploration_route("2:0:0") is None
    g.nodes["0:0:0"] = 1
    assert g.exploration_route("0:0:0") is None


def test_blocked_cells_cannot_be_targets_or_intermediate_steps(tmp_path):
    g = _route_graph(tmp_path)
    blocked = frozenset({"1:0:0"})
    assert g.observed_route("0:0:0", "2:0:0", blocked=blocked) is None
    assert g.exploration_route("0:0:0", blocked=blocked) is None
    assert g.observed_route("1:0:0", "2:0:0", blocked=blocked) is None


def test_equal_length_routes_are_deterministic_and_prefer_stronger_edges(tmp_path):
    g = _route_graph(tmp_path)
    g.edges[("0:0:0", "3:0:0")] = 6
    g.edges[("3:0:0", "2:0:0")] = 2
    assert g.observed_route("0:0:0", "2:0:0") == ("0:0:0", "3:0:0", "2:0:0")


def test_jak_advisory_planning_is_gated_and_discards_interrupted_route(tmp_path):
    from ps2_autopilot.jak_objectives import GeyserObjective, PlannerSnapshot

    p = JakAndDaxterV22Profile({
        "ocr_enabled": False, "learning_memory_path": str(tmp_path / "experience.json"),
    })
    p.world_graph = _route_graph(tmp_path)
    p.world_graph.cell_size = p.experience.bucket_size
    p.world_graph.previous_cell = "0:0:0"
    ctx = ProfileContext(np.zeros((32, 32, 3), dtype=np.uint8), 0., None, 10.)
    p._refresh_world_graph_advice(ctx)
    assert p.world_graph_advisory_route is None
    p.objective = PlannerSnapshot(replan_due=True)
    p._refresh_world_graph_advice(ctx)
    assert p.world_graph_advisory_route == ("0:0:0", "1:0:0", "2:0:0")
    p.experience.mark(("xyz:v2:1:0:0",), now=11., event="danger", danger=10.)
    p._refresh_world_graph_advice(replace(ctx, now=16.))
    assert p.world_graph_advisory_route is None
    p.world_graph_advisory_route = ("0:0:0", "1:0:0")
    p.objective = PlannerSnapshot(stage=GeyserObjective.RETURN_WARP, replan_due=True)
    p._refresh_world_graph_advice(replace(ctx, now=22.))
    assert p.world_graph_advisory_route is None
    p.world_graph_advisory_route = ("0:0:0", "1:0:0")
    p._reset_world_graph_continuity()
    assert p.world_graph_advisory_route is None
    assert p.world_graph.previous_cell is None


def test_jak_shadow_route_tracks_ordered_cells_without_controller(tmp_path):
    from ps2_autopilot.jak_objectives import PlannerSnapshot

    p = JakAndDaxterV22Profile({
        "ocr_enabled": False, "learning_memory_path": str(tmp_path / "experience.json"),
    })
    p.objective = PlannerSnapshot(replan_due=True)
    p.world_graph = _route_graph(tmp_path)
    p.world_graph.previous_cell = "0:0:0"
    ctx = ProfileContext(np.zeros((32, 32, 3), dtype=np.uint8), 0., None, 10.)
    p._refresh_world_graph_advice(ctx)
    tracker = p.world_graph_route_tracker
    assert tracker.active
    assert tracker.next_cell == "1:0:0"
    for cell, now in (("1:0:0", 10.2), ("1:0:0", 10.4),
                      ("2:0:0", 10.6), ("2:0:0", 10.8)):
        p.world_graph.previous_cell = cell
        p._refresh_world_graph_advice(replace(ctx, now=now))
    assert tracker.status == "arrived"
    assert tracker.index == 2
    assert p.world_graph_advisory_route is None
    assert p.world_graph_next_plan_at > 10.8


def test_jak_shadow_route_interrupts_on_verified_blocked_edge(tmp_path):
    from ps2_autopilot.jak_objectives import PlannerSnapshot

    p = JakAndDaxterV22Profile({
        "ocr_enabled": False, "learning_memory_path": str(tmp_path / "experience.json"),
    })
    p.objective = PlannerSnapshot(replan_due=True)
    p.world_graph = _route_graph(tmp_path)
    graph = p.world_graph
    graph.previous_cell = "0:0:0"
    graph.edges[("0:0:0", "3:0:0")] = 2
    graph.nodes["3:0:0"] = 3
    ctx = ProfileContext(np.zeros((32, 32, 3), dtype=np.uint8), 0., None, 10.)
    p._refresh_world_graph_advice(ctx)
    assert p.world_graph_advisory_route == ("0:0:0", "1:0:0", "2:0:0")
    for attempt in ("first", "second"):
        assert graph.record_traversal_outcome(
            "0:0:0", "1:0:0", outcome="stalled",
            attempt_id=attempt, execution_verified=True,
        )
    p._refresh_world_graph_advice(replace(ctx, now=10.2))
    assert p.world_graph_route_tracker.status == "interrupted"
    assert p.world_graph_advisory_route is None
    p._refresh_world_graph_advice(replace(ctx, now=16.0))
    assert p.world_graph_advisory_route == ("0:0:0", "3:0:0")
