from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .jak1_semantic import JAK1_SEMANTIC_SCHEMA
from .jak_benchmark import _normalize_record
from .spatial_calibration import MovementSample


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("non-numeric value")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite value")
    return value


def _vector(value: Any, size: int) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError("invalid vector")
    return tuple(_number(v) for v in value)


def _sample(row: dict[str, Any], game_id: str, game_crc: str) -> tuple[dict | None, str]:
    if row.get("pine_game_id") != game_id or row.get("pine_game_crc") != game_crc:
        return None, "identity"
    if (
        row.get("pine_available") is not True or row.get("pine_verified") is not True
        or row.get("pine_stale") is not False or row.get("pine_schema_verified") is not True
        or row.get("pine_semantic_schema") != JAK1_SEMANTIC_SCHEMA
    ):
        return None, "semantic-trust"
    if (
        row.get("jak_phase") != "gameplay" or row.get("jak_control_mode") != "on_foot"
        or row.get("watchdog_recovery") is not False or row.get("savestate_reload") is not False
    ):
        return None, "gameplay-context"
    # Require explicit grounded contact; do not infer it from low vertical speed.
    grounded = next((row[key] for key in (
        "jak_grounded", "jak_on_ground", "jak_ground_contact", "grounded",
    ) if key in row), None)
    if not (grounded is True or type(grounded) is int and grounded == 1):
        return None, "ground-contact"
    evidence = row.get("controller_semantic_evidence")
    if not isinstance(evidence, dict) or (
        evidence.get("schema") != "semantic-command-evidence-v1"
        or evidence.get("backend") != "virtual_gamepad"
    ):
        return None, "command-evidence"
    commands = evidence.get("commands")
    if not isinstance(commands, dict) or commands.get("known") is not True:
        return None, "command-state"
    if (
        not isinstance(commands.get("session"), str) or not commands["session"]
        or type(commands.get("epoch")) is not int or commands["epoch"] < 0
        or commands.get("held") != []
    ):
        return None, "command-state"
    try:
        left = _vector(commands["left"], 2)
        right = _vector(commands["right"], 2)
        if not 0.25 <= math.hypot(*left) <= 1.000001 or right != (0.0, 0.0):
            return None, "stick-context"
        sampled = _number(row["pine_sampled_at"])
        if sampled != _number(evidence["pine_sampled_at"]):
            return None, "sample-alignment"
        begin = _number(evidence["poll_begin_monotonic"])
        end = _number(evidence["poll_end_monotonic"])
        if not sampled <= begin <= end or end - begin > 0.10:
            return None, "poll-timing"
        xyz = tuple(_number(row[key]) for key in ("jak_x", "jak_y", "jak_z"))
        if any(abs(v) > 100_000 for v in xyz):
            return None, "position"
        decision = row["decision_id"]
        if type(decision) is not int or decision < 0:
            return None, "decision"
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, "malformed-evidence"
    return {
        "decision": decision, "sampled": sampled, "begin": begin, "end": end,
        "xyz": xyz, "left": left, "session": commands["session"], "epoch": commands["epoch"],
    }, ""


def extract_candidates(
    rows: Iterable[dict[str, Any]], *, game_id: str, game_crc: str,
    area: str, camera_context: str, max_candidates: int = 1000,
) -> dict[str, Any]:
    if not all(isinstance(v, str) and v.strip() for v in (game_id, game_crc, area, camera_context)):
        raise ValueError("game identity and operator-selected area/camera context required")
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    previous = None
    candidates: list[dict] = []
    rejected: Counter[str] = Counter()
    for line, raw in enumerate(rows, 1):
        if not isinstance(raw, dict):
            previous = None
            rejected["malformed-row"] += 1
            continue
        current, reason = _sample(_normalize_record(raw), game_id, game_crc)
        if current is None:
            rejected[reason] += 1
            previous = None
            continue
        current["line"] = line
        if previous is None:
            previous = current
            continue
        start = previous
        previous = current
        if (
            current["session"] != start["session"] or current["epoch"] != start["epoch"]
            or current["left"] != start["left"]
        ):
            rejected["command-change"] += 1
            continue
        seconds = current["begin"] - start["begin"]
        if (
            current["decision"] <= start["decision"] or current["sampled"] <= start["sampled"]
            or current["begin"] < start["end"] or not 0.1 <= seconds <= 2.0
        ):
            rejected["interval-timing"] += 1
            continue
        delta = tuple(b - a for a, b in zip(start["xyz"], current["xyz"]))
        if abs(delta[1]) > 0.15 or math.hypot(delta[0], delta[2]) < 0.05 or math.dist(
            start["xyz"], current["xyz"]
        ) > 4.0:
            rejected["displacement"] += 1
            continue
        sample = MovementSample(current["left"], (delta[0], delta[2]), seconds)
        sample.vectors()
        if len(candidates) >= max_candidates:
            rejected["capacity"] += 1
            continue
        candidates.append({
            "stick": list(sample.stick), "displacement": list(sample.displacement),
            "seconds": sample.seconds, "source_lines": [start["line"], line],
            "decision_ids": [start["decision"], current["decision"]],
            "session": current["session"], "epoch": current["epoch"],
            "poll_bounds": [[start["begin"], start["end"]], [current["begin"], current["end"]]],
        })
        # Nonoverlapping intervals: do not reuse the accepted end as a start.
        previous = None
    return {
        "schema": "spatial-movement-candidates-v1", "game_id": game_id,
        "game_crc": game_crc, "area": area, "camera_context": camera_context,
        "semantic_schema": JAK1_SEMANTIC_SCHEMA,
        "fixed_camera_grounded_intervals_reviewed": False,
        "candidates": candidates, "rejected": dict(sorted(rejected.items())),
        "review_required": True,
    }


def _read_rows(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Never bridge a broken log row.
                yield None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract unreviewed Jak calibration candidates from verbose JSONL.")
    parser.add_argument("trace", type=Path)
    for field in ("game-id", "game-crc", "area", "camera-context"):
        parser.add_argument("--" + field, required=True)
    args = parser.parse_args(argv)
    try:
        result = extract_candidates(
            _read_rows(args.trace), game_id=args.game_id, game_crc=args.game_crc,
            area=args.area, camera_context=args.camera_context,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
