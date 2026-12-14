from __future__ import annotations

import argparse
import json
from pathlib import Path

from .spatial_calibration_cli import reviewed_calibration
from .spatial_waypoint_replay import WaypointInterval, replay_waypoints


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay reviewed waypoint movement without issuing controller inputs.")
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args(argv)
    try:
        raw = json.loads(args.reference.read_text(encoding="utf-8"))
        reference = reviewed_calibration(raw)
        capture = json.loads(args.replay.read_text(encoding="utf-8"))
        if not isinstance(capture, dict) or capture.get("schema") != "spatial-waypoint-capture-v1":
            raise ValueError("unsupported replay capture schema")
        for field in ("game_id", "game_crc", "area"):
            if capture.get(field) != raw[field]:
                raise ValueError(f"replay identity mismatch: {field}")
        if capture.get("semantic_schema") != raw.get("semantic_schema"):
            raise ValueError("replay semantic schema mismatch")
        if capture.get("independent_replay_reviewed") is not True:
            raise ValueError("independent replay and recorded waypoint review required")
        rows = capture["intervals"]
        if not isinstance(rows, list):
            raise ValueError("intervals must be a list")
        report = replay_waypoints(reference, (
            WaypointInterval(
                row["start_at"], row["end_at"], tuple(row["start"]), tuple(row["end"]),
                tuple(row["stick"]), tuple(row["waypoint"]), row["context"], row["reviewed"],
            ) for row in rows
        ))
        report["identity"] = {field: raw[field] for field in ("game_id", "game_crc", "area")}
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
