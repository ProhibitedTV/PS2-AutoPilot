from __future__ import annotations

import json

import pytest

from ps2_autopilot.spatial_world import SpatialWorldGraph


A, B, C, D = "0:0:0", "1:0:0", "0:0:1", "1:0:1"


def graph(tmp_path):
    g = SpatialWorldGraph(tmp_path / "graph.json", scope="build:area", cell_size=1.)
    g.nodes = {A: 10, B: 5, C: 4, D: 1}
    g.edges = {(A, B): 9, (B, D): 3, (A, C): 3, (C, D): 3, (B, A): 3}
    return g


def outcome(g, attempt, status="stalled", *, source=A, target=B, verified=True):
    return g.record_traversal_outcome(
        source, target, outcome=status, attempt_id=attempt, execution_verified=verified,
    )


def test_failure_redirects_equal_hop_route_and_success_restores_preference(tmp_path):
    g = graph(tmp_path)
    assert g.observed_route(A, D) == (A, B, D)
    assert outcome(g, "one")
    assert not g.edge_blocked(A, B)
    assert g.observed_route(A, D) == (A, C, D)
    assert outcome(g, "two", "timed-out")
    assert g.edge_blocked(A, B)
    assert g.observed_route(A, B) is None
    assert g.observed_route(B, A) == (B, A)
    assert outcome(g, "three", "arrived")
    assert not g.edge_blocked(A, B)
    assert g.observed_route(A, D) == (A, B, D)


@pytest.mark.parametrize("status", ["interrupted", "unsafe", "untrusted", "ownership-lost", "orientation-lost", "diverged"])
def test_nonexecution_outcomes_do_not_poison_edges(tmp_path, status):
    g = graph(tmp_path)
    assert not outcome(g, "attempt", status)
    assert not g.edge_failures
    assert not g.dirty


def test_shadow_outcomes_and_unknown_edges_are_ignored(tmp_path):
    g = graph(tmp_path)
    assert not outcome(g, "shadow", verified=False)
    assert not outcome(g, "unknown", source=D, target=A)
    assert not outcome(g, "")
    assert not g.edge_attempts
    assert len(g.edges) == 5


def test_duplicate_attempt_is_not_counted_twice_even_after_reload(tmp_path):
    g = graph(tmp_path)
    assert outcome(g, "one")
    assert not outcome(g, "one")
    assert g.maybe_save(1., force=True)
    loaded = SpatialWorldGraph(g.path, scope=g.scope, cell_size=1.)
    assert not outcome(loaded, "one", "arrived")
    assert loaded.edge_failures[(A, B)] == 1
    assert outcome(loaded, "two")
    assert loaded.edge_blocked(A, B)


def test_blocked_edges_survive_restart_and_passive_observation(tmp_path):
    g = graph(tmp_path)
    outcome(g, "one")
    outcome(g, "two")
    g.observe((.2, 0., .2), 1.)
    g.observe((1.2, 0., .2), 1.2)
    assert g.edge_blocked(A, B)
    assert g.maybe_save(2., force=True)
    loaded = SpatialWorldGraph(g.path, scope=g.scope, cell_size=1.)
    assert loaded.edge_blocked(A, B)
    assert loaded.observed_route(A, D) == (A, C, D)
    assert loaded.exploration_route(A) == (A, C, D)
    assert not SpatialWorldGraph(g.path, scope="different", cell_size=1.).edge_failures


def test_legacy_and_malformed_outcomes_do_not_create_unobserved_edges(tmp_path):
    g = graph(tmp_path)
    g.dirty = True
    g.maybe_save(1., force=True)
    raw = json.loads(g.path.read_text())
    raw.pop("traversal_outcomes")
    g.path.write_text(json.dumps(raw))
    assert SpatialWorldGraph(g.path, scope=g.scope, cell_size=1.).observed_route(A, D) == (A, B, D)
    raw["traversal_outcomes"] = [
        [A, B, 2, ["same", "same"]],
        [A, C, 99, ["a", "b"]],
        [D, A, 2, ["a", "b"]],
        [B, D, 1, ["valid"]],
        [A, B, 2, ["one"]],
    ]
    g.path.write_text(json.dumps(raw))
    loaded = SpatialWorldGraph(g.path, scope=g.scope, cell_size=1.)
    assert loaded.edge_failures == {(B, D): 1}
    assert len(loaded.edges) == 5


def test_attempt_history_is_bounded(tmp_path):
    g = graph(tmp_path)
    for i in range(20):
        assert outcome(g, str(i))
    assert g.edge_failures[(A, B)] == g.FAILURE_LIMIT
    assert len(g.edge_attempts[(A, B)]) == g.RECENT_ATTEMPTS
    assert not outcome(g, "19")
