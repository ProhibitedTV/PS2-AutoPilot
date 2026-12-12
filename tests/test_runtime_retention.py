from pathlib import Path

from ps2_autopilot.runtime_retention import RuntimeRetention


def _write(path: Path, size: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


def test_clear_previous_run_preserves_stop_flag(tmp_path):
    root = tmp_path / "runtime"
    _write(root / "events.jsonl")
    _write(root / "unknown" / "one.png")
    _write(root / "STOP24X7", 1)

    retention = RuntimeRetention(root)
    result = retention.clear_previous_run()

    assert result.removed_items >= 2
    assert (root / "STOP24X7").exists()
    assert not (root / "events.jsonl").exists()
    assert not (root / "unknown").exists()


def test_prune_caps_failure_bundles_and_unknown_captures(tmp_path):
    root = tmp_path / "runtime"
    for index in range(5):
        _write(root / "failures" / f"bundle-{index}" / "frame.png", 128)
        _write(root / "unknown" / f"unknown-{index}.png", 128)
        _write(root / "unknown" / f"unknown-{index}.json", 32)

    retention = RuntimeRetention(
        root,
        max_total_mb=32,
        max_failure_bundles=2,
        max_unknown_captures=2,
    )
    result = retention.prune()

    assert len(list((root / "failures").iterdir())) == 2
    assert len(list((root / "unknown").glob("*.png"))) == 2
    assert len(list((root / "unknown").glob("*.json"))) == 2
    assert result.removed_items >= 6


def test_clear_does_not_count_locked_failure_bundle(tmp_path, monkeypatch):
    import shutil

    root = tmp_path / "runtime"
    bundle = root / "failures"
    _write(bundle / "frame.png", 128)
    _write(root / "events.jsonl", 64)
    original = shutil.rmtree

    def locked_rmtree(path, *args, **kwargs):
        if path == bundle:
            if kwargs.get("ignore_errors"):
                return
            raise PermissionError("simulated Windows sharing violation")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", locked_rmtree)
    result = RuntimeRetention(root).clear_previous_run()

    assert bundle.exists()
    assert not (root / "events.jsonl").exists()
    assert result.removed_items == 1
    assert result.removed_bytes == 64
    assert result.total_bytes == 128


def test_locked_unknown_image_keeps_metadata_and_is_not_counted(tmp_path, monkeypatch):
    import os

    root = tmp_path / "runtime"
    locked = root / "unknown" / "old.png"
    meta = locked.with_suffix(".json")
    _write(locked, 128)
    _write(meta, 32)
    _write(root / "unknown" / "new.png", 128)
    os.utime(locked, (1, 1))
    original = Path.unlink

    def locked_unlink(path, *args, **kwargs):
        if path == locked:
            raise PermissionError("simulated Windows sharing violation")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked_unlink)
    result = RuntimeRetention(root, max_unknown_captures=1).prune()

    assert locked.exists()
    assert meta.exists()
    assert result.removed_items == 0
    assert result.removed_bytes == 0
    assert result.total_bytes == 288


def test_oldest_first_skips_vanished_candidate(tmp_path):
    existing = tmp_path / "existing.log.1"
    missing = tmp_path / "rotated.log.1"
    _write(existing)
    assert RuntimeRetention._oldest_first([missing, existing]) == [existing]


def test_empty_artifact_removal_counts_as_success(tmp_path):
    root = tmp_path / "runtime"
    _write(root / "empty.log", 0)
    result = RuntimeRetention(root).clear_previous_run()
    assert result.removed_items == 1
    assert result.removed_bytes == 0
    assert not (root / "empty.log").exists()
