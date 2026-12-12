from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Callable

from .config import AppConfig
from .profiles.registry import get_profile_spec
from .supervisor import (
    SupervisorConfig,
    resolve_emulator_cwd,
    resolve_emulator_executable,
)


@dataclass(frozen=True)
class PreflightFinding:
    ok: bool
    label: str
    detail: str = ""


def validate_static_config(
    config: AppConfig,
    project_root: str | Path,
    *,
    which: Callable[[str], str | None] = shutil.which,
) -> tuple[PreflightFinding, ...]:
    """Validate configuration that does not require a live emulator or GPU.

    This intentionally avoids window capture, controller device creation, OCR and
    PINE. It can therefore run before PCSX2 starts and in ordinary CI. The goal is
    to catch configuration/launcher failures before unattended supervision needs
    the recovery path for real.
    """

    root = Path(project_root)
    raw = config.raw
    findings: list[PreflightFinding] = []

    profile_cfg = dict(raw.get("profile", {}) or {})
    profile_name = str(profile_cfg.get("name", "generic_chaos"))
    try:
        spec = get_profile_spec(profile_name)
    except ValueError as exc:
        findings.append(PreflightFinding(False, "registered game profile", str(exc)))
    else:
        findings.append(
            PreflightFinding(
                True,
                "registered game profile",
                f"{spec.display_name} ({spec.maturity})",
            )
        )

    controller_cfg = dict(raw.get("controller", {}) or {})
    backend = str(controller_cfg.get("backend", "keyboard"))
    controller_ok = backend in {"keyboard", "virtual_gamepad"}
    findings.append(
        PreflightFinding(
            controller_ok,
            "controller backend",
            backend if controller_ok else f"unknown backend: {backend}",
        )
    )

    try:
        supervisor = SupervisorConfig.from_app_config(config)
    except (TypeError, ValueError) as exc:
        findings.append(PreflightFinding(False, "supervisor configuration", str(exc)))
        return tuple(findings)

    emulator = supervisor.emulator
    if not emulator.enabled:
        findings.append(
            PreflightFinding(
                True,
                "supervisor emulator launcher",
                "disabled; AutoPilot-only restart mode",
            )
        )
        return tuple(findings)

    cwd = resolve_emulator_cwd(root, emulator.cwd)
    if not emulator.cwd:
        findings.append(
            PreflightFinding(cwd.is_dir(), "supervisor emulator cwd", str(cwd))
        )
    else:
        findings.append(
            PreflightFinding(
                cwd.is_dir(),
                "supervisor emulator cwd",
                str(cwd),
            )
        )

    executable = emulator.command[0]
    resolved = resolve_emulator_executable(
        executable,
        cwd=cwd,
        which=which,
    )
    findings.append(
        PreflightFinding(
            resolved is not None,
            "supervisor emulator executable",
            str(resolved) if resolved is not None else f"not found: {executable}",
        )
    )

    findings.append(
        PreflightFinding(
            True,
            "supervisor termination policy",
            (
                "explicitly enabled"
                if emulator.terminate_existing_on_escalation
                else "disabled; existing PCSX2 will not be killed on escalation"
            ),
        )
    )
    return tuple(findings)
