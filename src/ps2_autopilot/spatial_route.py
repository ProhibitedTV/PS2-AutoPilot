from __future__ import annotations

import math


class SpatialRouteTracker:
    """Observe ordered waypoint arrival without owning game controls.

    The caller supplies trusted cell observations and a continuity token that
    changes across telemetry gaps, scope changes or non-traversal phases.
    Outcomes are advisory until an actual controller executes the route.
    """

    def __init__(self, *, hop_timeout: float = 8.0, arrival_dwell: float = 0.15,
                 max_gap: float = 1.0) -> None:
        if (
            not all(math.isfinite(v) and v > 0 for v in (hop_timeout, arrival_dwell, max_gap))
            or arrival_dwell >= hop_timeout
        ):
            raise ValueError("invalid route tracking timing")
        self.hop_timeout = hop_timeout
        self.arrival_dwell = arrival_dwell
        self.max_gap = max_gap
        self.route: tuple[str, ...] = ()
        self.status = "idle"
        self.index = 0
        self.deadline = 0.0
        self.last_at = 0.0
        self.token: tuple[str, int] | None = None
        self.candidate_since: float | None = None

    @property
    def active(self) -> bool:
        return self.status == "tracking"

    @property
    def next_cell(self) -> str | None:
        return self.route[self.index + 1] if self.active else None

    def start(self, route: tuple[str, ...], *, cell: str, now: float,
              token: tuple[str, int]) -> bool:
        if (
            self.active or len(route) < 2 or len(set(route)) != len(route)
            or route[0] != cell or not math.isfinite(now)
        ):
            return False
        self.route = route
        self.index = 0
        self.status = "tracking"
        self.deadline = now + self.hop_timeout
        self.last_at = now
        self.token = token
        self.candidate_since = None
        return True

    def interrupt(self) -> None:
        if self.active:
            self.status = "interrupted"
            self.candidate_since = None

    def observe(self, cell: str | None, now: float, *, token: tuple[str, int]) -> str:
        if not self.active:
            return self.status
        if (
            cell is None or token != self.token or not math.isfinite(now)
            or now < self.last_at or now - self.last_at > self.max_gap
        ):
            self.interrupt()
            return self.status
        if now >= self.deadline:
            self.status = "timed-out"
            return self.status
        self.last_at = now
        if cell == self.route[self.index]:
            self.candidate_since = None
        elif cell == self.next_cell:
            if self.candidate_since is None:
                self.candidate_since = now
            elif now - self.candidate_since >= self.arrival_dwell:
                self.index += 1
                self.candidate_since = None
                if self.index == len(self.route) - 1:
                    self.status = "arrived"
                else:
                    self.deadline = now + self.hop_timeout
        else:
            self.status = "diverged"
        return self.status
