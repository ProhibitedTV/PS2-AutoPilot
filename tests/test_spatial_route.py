from __future__ import annotations

import pytest

from ps2_autopilot.spatial_route import SpatialRouteTracker


TOKEN = ("test-build:area", 1)


def tracker():
    t = SpatialRouteTracker(hop_timeout=2.0, arrival_dwell=0.15)
    assert t.start(("a", "b", "c"), cell="a", now=1.0, token=TOKEN)
    return t


def test_ordered_dwell_confirmed_arrival_renews_only_hop_deadline():
    t = tracker()
    assert t.next_cell == "b"
    assert t.observe("b", 1.2, token=TOKEN) == "tracking"
    assert t.index == 0
    assert t.deadline == 3.0
    assert t.observe("b", 1.4, token=TOKEN) == "tracking"
    assert t.index == 1
    assert t.next_cell == "c"
    assert t.deadline == pytest.approx(3.4)
    t.observe("c", 1.6, token=TOKEN)
    assert t.observe("c", 1.8, token=TOKEN) == "arrived"
    assert t.index == 2
    assert t.next_cell is None


def test_boundary_flicker_cannot_confirm_arrival_or_extend_deadline():
    t = tracker()
    t.observe("b", 1.2, token=TOKEN)
    t.observe("a", 1.4, token=TOKEN)
    t.observe("b", 1.6, token=TOKEN)
    t.observe("a", 1.8, token=TOKEN)
    assert t.index == 0
    assert t.deadline == 3.0
    t.observe("a", 2.5, token=TOKEN)
    assert t.observe("b", 3.0, token=TOKEN) == "timed-out"


def test_skipped_waypoint_is_not_arrival():
    t = tracker()
    assert t.observe("c", 1.2, token=TOKEN) == "diverged"
    assert t.index == 0


@pytest.mark.parametrize("cell,now,token", [
    (None, 1.2, TOKEN),
    ("b", 2.1, TOKEN),
    ("b", 0.9, TOKEN),
    ("b", 1.2, ("test-build:area", 2)),
    ("b", 1.2, ("other-build:area", 1)),
])
def test_untrusted_continuity_interrupts_without_credit(cell, now, token):
    t = tracker()
    assert t.observe(cell, now, token=token) == "interrupted"
    assert t.index == 0
    assert t.observe("b", 1.4, token=TOKEN) == "interrupted"


def test_invalid_routes_and_active_replacement_rejected():
    t = SpatialRouteTracker()
    assert not t.start(("a",), cell="a", now=1.0, token=TOKEN)
    assert not t.start(("a", "b", "a"), cell="a", now=1.0, token=TOKEN)
    assert not t.start(("a", "b"), cell="x", now=1.0, token=TOKEN)
    assert t.start(("a", "b"), cell="a", now=1.0, token=TOKEN)
    assert not t.start(("a", "c"), cell="a", now=1.1, token=TOKEN)
    t.interrupt()
    assert t.start(("a", "c"), cell="a", now=2.0, token=TOKEN)
