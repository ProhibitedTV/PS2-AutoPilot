from __future__ import annotations

from dataclasses import dataclass
import math
import uuid

from .observability import TracingController
from .spatial_waypoint_policy import BoundedWaypointPolicy, WaypointDecision
from .spatial_world import SpatialWorldGraph


@dataclass(frozen=True)
class ExecutionObservation:
    position: tuple[float, float, float]
    sampled_at: float
    token: tuple[str, int]
    commands: dict
    command_revision: int
    safe: bool
    read_ended_at: float | None = None


class SupervisedWaypointExecution:
    """Single-threaded lab adapter, never invoked by the production profile.

    The lab caller must own all controller dispatch, supply independently
    reviewed edge/grounded/fresh semantic evidence and call close in finally.
    The proxy revision detects intervening forwarded calls, not physical input,
    emulator readback or simultaneous access from other processes.
    """

    def __init__(
        self, controller: TracingController, graph: SpatialWorldGraph,
        policy: BoundedWaypointPolicy, *, allow_execution: bool = False,
        max_sample_age: float = 0.15,
    ) -> None:
        if not math.isfinite(max_sample_age) or not 0 < max_sample_age <= policy.max_gap:
            raise ValueError("invalid semantic sample age")
        self.controller = controller
        self.graph = graph
        self.policy = policy
        self.allowed = allow_execution is True
        self.max_sample_age = max_sample_age
        self.active = False
        self.status = "idle"
        self.release_status = "not-needed"
        self.attempt_id: str | None = None
        self.source: str | None = None
        self.target: str | None = None
        self.revision: int | None = None
        self.last_sample = -math.inf
        self.nonzero_commands = 0

    def _fresh(self, obs: ExecutionObservation, now: float) -> bool:
        return (
            obs.safe is True and math.isfinite(now) and math.isfinite(obs.sampled_at)
            and 0 <= now - obs.sampled_at <= self.max_sample_age
            and len(obs.position) == 3
            and all(math.isfinite(v) and abs(v) <= 100000 for v in obs.position)
            and obs.token[0] == self.graph.scope
            and obs.command_revision == self.controller.command_revision
            and obs.commands == self.controller.command_snapshot()
            and obs.commands.get("known") is True
        )

    def begin(
        self, source: str, target: str, *, target_position: tuple[float, float, float],
        observation: ExecutionObservation, now: float, edge_reviewed: bool,
    ) -> bool:
        if self.active or self.policy.active or not self.allowed or edge_reviewed is not True:
            return False
        if (
            not self._fresh(observation, now)
            or self.graph.edges.get((source, target), 0) < 2
            or self.graph.edge_blocked(source, target)
            or self.graph._key(observation.position) != source
            or len(target_position) != 3
            or not all(math.isfinite(v) and abs(v) <= 100000 for v in target_position)
            or self.graph._key(target_position) != target
            or abs(target_position[1] - observation.position[1]) > 0.15
            or observation.commands.get("left") != [0.0, 0.0]
            or observation.commands.get("right") != [0.0, 0.0]
            or observation.commands.get("held") != []
        ):
            return False
        position = (observation.position[0], observation.position[2])
        destination = (target_position[0], target_position[2])
        if math.dist(position, destination) <= self.policy.arrival_radius:
            return False
        if not self.policy.start(destination, position=position, now=observation.sampled_at,
                                 token=observation.token, safe=True):
            return False
        self.source, self.target = source, target
        self.attempt_id = uuid.uuid4().hex
        self.token = observation.token
        self.source_height = observation.position[1]
        self.revision = self.controller.command_revision
        self.last_sample = -math.inf
        self.nonzero_commands = 0
        self.release_status = "pending"
        self.status = "moving"
        self.active = True
        return True

    def _finish(self, reason: str, *, release: bool) -> WaypointDecision:
        self.policy.stop(reason)
        self.status = reason
        self.active = False
        if release:
            try:
                self.controller.release_all()
                self.release_status = "released"
            except Exception:
                self.release_status = "failed"
                self.status = "release-failed"
                raise
        else:
            # Do not overwrite the next owner's commands. The outer lab owner
            # is responsible for emergency release if ownership is ambiguous.
            self.release_status = "ownership-lost"
        return WaypointDecision(self.status)

    def step(self, obs: ExecutionObservation, *, now: float) -> WaypointDecision:
        if not self.active:
            return WaypointDecision(self.status)
        if self.controller.command_revision != self.revision:
            return self._finish("ownership-lost", release=False)
        if (
            not self._fresh(obs, now) or obs.token != self.token
            or obs.sampled_at <= self.last_sample
        ):
            return self._finish("unsafe" if obs.safe is not True else "untrusted", release=True)
        if (
            abs(obs.position[1] - self.source_height) > 0.15
            or self.graph._key(obs.position) not in {self.source, self.target}
        ):
            return self._finish("untrusted", release=True)
        if self.graph.edge_blocked(self.source, self.target):
            return self._finish("interrupted", release=True)
        self.last_sample = obs.sampled_at
        try:
            decision = self.policy.step(
                (obs.position[0], obs.position[2]), now=obs.sampled_at,
                token=obs.token, safe=True, prior_command_owned=True,
            )
            if not self.policy.active:
                if decision.status == "arrived" and self.graph._key(obs.position) != self.target:
                    return self._finish("untrusted", release=True)
                return self._finish(decision.status, release=True)
            self.controller.set_left_stick(*decision.stick)
            self.revision = self.controller.command_revision
            self.nonzero_commands += int(decision.stick != (0.0, 0.0))
            self.status = decision.status
            return decision
        except Exception:
            if self.active:
                self._finish("backend-error", release=True)
            raise

    def close(self) -> None:
        if self.active:
            owned = self.controller.command_revision == self.revision
            self._finish("interrupted" if owned else "ownership-lost", release=owned)

    def outcome(self) -> dict:
        """Review candidate only: never write unverified execution to graph."""
        return {
            "attempt_id": self.attempt_id, "scope": self.graph.scope,
            "source": self.source, "target": self.target, "status": self.status,
            "release_status": self.release_status, "nonzero_commands": self.nonzero_commands,
            "review_required": True, "execution_verified": False,
            "eligible_for_review": (
                not self.active and self.release_status == "released"
                and self.nonzero_commands > 0
                and self.status in {"arrived", "stalled", "timed-out"}
            ),
        }

    def __enter__(self) -> SupervisedWaypointExecution:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
