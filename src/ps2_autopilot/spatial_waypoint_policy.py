from __future__ import annotations

from dataclasses import dataclass
import math

from .spatial_orientation import MovementOrientationTracker


@dataclass(frozen=True)
class WaypointDecision:
    status: str
    stick: tuple[float, float] = (0.0, 0.0)
    distance: float | None = None


class BoundedWaypointPolicy:
    """Pure waypoint policy; does not send inputs or certify traversability.

    Caller must select an observed, safe waypoint and supply fresh, trusted
    grounded positions, a continuity token, and confirmation that the prior
    recommendation owned the intervening movement. Neutral output means stop;
    terminal outcomes require explicit reinitialization.
    """

    def __init__(
        self, orientation: MovementOrientationTracker, *, arrival_radius: float = 0.25,
        arrival_dwell: float = 0.2, timeout: float = 8.0, stall_timeout: float = 1.5,
        max_gap: float = 0.5, progress_epsilon: float = 0.08,
        max_step: float = 2.0, slow_radius: float = 1.5,
        min_magnitude: float = 0.25, max_magnitude: float = 0.6,
    ) -> None:
        if (
            not all(math.isfinite(v) and v > 0 for v in (
                arrival_radius, arrival_dwell, timeout, stall_timeout, max_gap,
                progress_epsilon, max_step, slow_radius, min_magnitude, max_magnitude,
            ))
            or not arrival_radius < slow_radius
            or not arrival_dwell < timeout or not stall_timeout <= timeout
            or not min_magnitude <= max_magnitude <= 1.0
        ):
            raise ValueError("invalid waypoint policy limits")
        self.orientation = orientation
        self.arrival_radius = arrival_radius
        self.arrival_dwell = arrival_dwell
        self.timeout = timeout
        self.stall_timeout = stall_timeout
        self.max_gap = max_gap
        self.progress_epsilon = progress_epsilon
        self.max_step = max_step
        self.slow_radius = slow_radius
        self.min_magnitude = min_magnitude
        self.max_magnitude = max_magnitude
        self.status = "idle"
        self.target: tuple[float, float] | None = None

    @staticmethod
    def _valid(position: tuple[float, float] | None) -> bool:
        return position is not None and len(position) == 2 and all(
            math.isfinite(v) and abs(v) <= 100000 for v in position
        )

    @property
    def active(self) -> bool:
        return self.status in {"moving", "settling"}

    def start(
        self, target: tuple[float, float], *, position: tuple[float, float],
        now: float, token: tuple[str, int], safe: bool,
    ) -> bool:
        if (
            self.active or safe is not True or not self._valid(position)
            or not self._valid(target) or not math.isfinite(now)
            or self.orientation.current(now, token=token) is None
        ):
            return False
        self.target = target
        self.token = token
        self.last_position = position
        self.last_at = now
        self.deadline = now + self.timeout
        self.progress_at = now
        self.best_distance = math.dist(position, target)
        self.arrival_since: float | None = None
        self.issued = False
        self.status = "moving"
        return True

    def stop(self, reason: str = "interrupted") -> WaypointDecision:
        if self.active:
            self.status = reason if reason in {
                "interrupted", "unsafe", "untrusted", "ownership-lost",
                "orientation-lost", "timed-out", "stalled",
            } else "interrupted"
        return WaypointDecision(self.status)

    def step(
        self, position: tuple[float, float] | None, *, now: float,
        token: tuple[str, int], safe: bool, prior_command_owned: bool,
    ) -> WaypointDecision:
        if not self.active:
            return WaypointDecision(self.status)
        if safe is not True:
            return self.stop("unsafe")
        if (
            not self._valid(position) or not math.isfinite(now)
            or token != self.token or now < self.last_at
            or (self.issued and now == self.last_at)
            or now - self.last_at > self.max_gap
            or math.dist(position, self.last_position) > self.max_step
        ):
            return self.stop("untrusted")
        if self.issued and prior_command_owned is not True:
            return self.stop("ownership-lost")
        if now >= self.deadline:
            return self.stop("timed-out")
        self.last_at = now
        self.last_position = position
        distance = math.dist(position, self.target)
        if distance <= self.arrival_radius:
            if self.arrival_since is None:
                self.arrival_since = now
            elif now - self.arrival_since >= self.arrival_dwell:
                self.status = "arrived"
                return WaypointDecision(self.status, distance=distance)
            self.status = "settling"
            self.issued = True
            return WaypointDecision(self.status, distance=distance)
        if not self.issued or self.status == "settling":
            # No forward progress is expected before a command or while braking.
            # Reset the short stall window, never the total attempt deadline.
            self.progress_at = now
            self.best_distance = distance
        self.arrival_since = None
        if self.orientation.current(now, token=token) is None:
            return self.stop("orientation-lost")
        if self.best_distance - distance >= self.progress_epsilon:
            self.best_distance = distance
            self.progress_at = now
        elif now - self.progress_at >= self.stall_timeout:
            return self.stop("stalled")
        fraction = min(1.0, (distance - self.arrival_radius) / (self.slow_radius - self.arrival_radius))
        magnitude = self.min_magnitude + fraction * (self.max_magnitude - self.min_magnitude)
        direction = tuple(b - a for a, b in zip(position, self.target))
        stick = self.orientation.suggest(direction, now=now, token=token, magnitude=magnitude)
        if stick is None:
            return self.stop("orientation-lost")
        self.status = "moving"
        self.issued = True
        return WaypointDecision(self.status, stick, distance)
