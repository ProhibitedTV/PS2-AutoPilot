from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .jak1_semantic import JAK1_SEMANTIC_SCHEMA
from .spatial_calibration import MovementCalibration, MovementSample, fit_movement_calibration


def reviewed_calibration(raw: object) -> MovementCalibration:
    if not isinstance(raw, dict) or raw.get("schema") != "spatial-movement-capture-v1":
        raise ValueError("unsupported movement capture schema")
    for field in ("game_id", "game_crc", "area", "camera_context"):
        if not isinstance(raw.get(field), str) or not raw[field].strip():
            raise ValueError(f"missing capture identity: {field}")
    if (
        raw["game_id"].upper() == "SCUS-97124"
        and raw.get("semantic_schema") != JAK1_SEMANTIC_SCHEMA
    ):
        raise ValueError("incompatible Jak coordinate schema; recapture movement")
    if raw.get("fixed_camera_grounded_intervals_reviewed") is not True:
        raise ValueError("capture must be reviewed for fixed camera, grounded movement and input ownership")

    def read_samples(name: str) -> list[MovementSample]:
        rows = raw[name]
        if not isinstance(rows, list):
            raise ValueError(f"{name} must be a list")
        return [
            MovementSample(tuple(row["stick"]), tuple(row["displacement"]), row["seconds"])
            for row in rows
        ]

    return fit_movement_calibration(read_samples("training"), read_samples("validation"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit an advisory, fixed-camera movement transform from recorded intervals."
    )
    parser.add_argument("capture", type=Path)
    args = parser.parse_args(argv)
    try:
        raw = json.loads(args.capture.read_text(encoding="utf-8"))
        result = reviewed_calibration(raw)
        report = {
            "schema": "spatial-movement-report-v1",
            "identity": {key: raw[key] for key in ("game_id", "game_crc", "area", "camera_context")},
            "advisory_only": True,
            "calibration": asdict(result),
        }
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
