from __future__ import annotations

from dataclasses import asdict
import math
import time
from typing import Callable

from .jak_contact_probe import CONTACT_SCHEMA, SEMANTIC_SCHEMA, JakContactSession, sample
from .pine import PineClient
from .spatial_execution import ExecutionObservation, SupervisedWaypointExecution


class WaypointLabError(RuntimeError):
    pass


def read_observation(
    execution: SupervisedWaypointExecution, client: PineClient, *,
    game_id: str, game_crc: str, token: tuple[str, int],
    scene_safe: Callable[[], bool], clock: Callable[[], float] = time.monotonic,
    read_contact: Callable = sample,
) -> ExecutionObservation:
    """Read one contact-gated sample without issuing controller inputs."""
    if not game_id or not game_crc or token[0] != execution.graph.scope:
        raise WaypointLabError("explicit game identity and matching scope required")
    if (
        game_id.upper() == "SCUS-97124"
        and not token[0].startswith(f"{game_id}:{game_crc.lower()}:{SEMANTIC_SCHEMA}:")
    ):
        raise WaypointLabError("incompatible Jak graph coordinate scope")
    if scene_safe() is not True:
        raise WaypointLabError("supervised scene safety not confirmed")
    before = execution.controller.command_snapshot()
    revision = execution.controller.command_revision
    started = clock()
    row = read_contact(client, expected_game_id=game_id, expected_crc=game_crc)
    ended = clock()
    if (
        not math.isfinite(started) or not math.isfinite(ended)
        or not 0 <= ended - started <= execution.max_sample_age
        or revision != execution.controller.command_revision
        or before != execution.controller.command_snapshot()
    ):
        raise WaypointLabError("slow or interrupted semantic read")
    if (
        row.get("pine_game_id") != game_id or row.get("pine_game_crc") != game_crc
        or row.get("pine_status") != "running"
        or row.get("pine_available") is not True or row.get("pine_verified") is not True
        or row.get("pine_stale") is not False or row.get("pine_schema_verified") is not True
        or row.get("pine_semantic_schema") != SEMANTIC_SCHEMA
        or row.get("pine_contact_schema") != CONTACT_SCHEMA
        or row.get("pine_contact_verified") is not True
        or row.get("jak_grounded") is not True or row.get("jak_on_water") is not False
        or before.get("known") is not True
    ):
        raise WaypointLabError("identity, semantic or grounded contact gate failed")
    try:
        xyz = tuple(row[key] for key in ("jak_x", "jak_y", "jak_z"))
        if not all(type(v) in (int, float) and math.isfinite(v) and abs(v) <= 100000 for v in xyz):
            raise ValueError("invalid XYZ")
    except (KeyError, ValueError, OverflowError) as exc:
        raise WaypointLabError("invalid semantic position") from exc
    if scene_safe() is not True:
        raise WaypointLabError("scene safety changed during read")
    # Timestamp the earliest possible sample time, not the end of the read.
    return ExecutionObservation(xyz, started, token, before, revision, True, read_ended_at=ended)


def make_observer(
    execution: SupervisedWaypointExecution, client: PineClient, *,
    game_id: str, game_crc: str, token: tuple[str, int],
    scene_safe: Callable[[], bool], clock: Callable[[], float] = time.monotonic,
) -> Callable[[], ExecutionObservation]:
    """Create a warm-cache sampler for one supervised lab context.

    Warm and measure the session with no active movement before attempting
    execution. A rejected sample must end the attempt; never retry in motion.
    """
    session = JakContactSession(client)

    def observe() -> ExecutionObservation:
        return read_observation(
            execution, client, game_id=game_id, game_crc=game_crc,
            token=token, scene_safe=scene_safe, clock=clock,
            read_contact=session.sample,
        )

    return observe


def run_single_edge(
    execution: SupervisedWaypointExecution, *,
    source: str, target: str, target_position: tuple[float, float, float],
    observe: Callable[[], ExecutionObservation], edge_reviewed: bool,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    interval: float = 0.1, max_seconds: float = 8.0,
    max_samples: int = 100,
) -> dict:
    """Run at most one attempt; caller owns the emulator and all dispatch.

    This is a synchronous lab loop, not a watchdog. The sampler and controller
    must return promptly; a blocked external call can delay neutralization.
    No saved graph or emulator state is modified by this harness itself.
    """
    if (
        not math.isfinite(interval) or not math.isfinite(max_seconds)
        or not 0.01 <= interval <= execution.policy.max_gap
        or not 0 < max_seconds <= 8.0 or type(max_samples) is not int
        or not 1 <= max_samples <= 1000
    ):
        raise ValueError("invalid lab bounds")
    if not execution.allowed or edge_reviewed is not True or execution.active:
        raise WaypointLabError("execution not enabled, reviewed or idle")
    started = clock()
    if not math.isfinite(started):
        raise WaypointLabError("invalid lab clock")
    deadline = started + max_seconds
    records = []
    reason = "sample-limit"
    with execution:
        for index in range(max_samples):
            if clock() >= deadline:
                reason = "lab-deadline"
                break
            observation = observe()
            now = clock()
            if not math.isfinite(now) or now >= deadline:
                reason = "lab-deadline"
                break
            if index == 0 and not execution.begin(
                source, target, target_position=target_position, observation=observation,
                now=now, edge_reviewed=edge_reviewed,
            ):
                reason = "start-rejected"
                break
            decision = execution.step(observation, now=now)
            records.append({
                "observation": asdict(observation), "decision": asdict(decision),
                "dispatch_revision_after": execution.controller.command_revision,
            })
            if not execution.active:
                reason = execution.status
                break
            sleep(min(interval, max(0.0, deadline - clock())))
    return {
        "schema": "jak-waypoint-lab-v1", "reason": reason, "records": records,
        "outcome": execution.outcome(), "native_validation_claimed": False,
    }
