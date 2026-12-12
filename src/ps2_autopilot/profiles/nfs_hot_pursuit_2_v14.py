from __future__ import annotations

from ps2_autopilot.controllers.base import Controller

from .base import ProfileContext
from .nfs_hot_pursuit_2_v13 import NfsHotPursuit2V13Profile


class NfsHotPursuit2V14Profile(NfsHotPursuit2V13Profile):
    """V14: keep generic bootstrap out of evidence-backed menu transitions.

    The overnight V12 soak exposed a layering race between V3's menu transaction
    model and V6's unattended bootstrap. V12 repeatedly earned a weak but stable
    World Racing semantic, pressed Confirm, and correctly created a pending menu
    transaction. On the next transition frame the selected-row template disappeared,
    so V3 intentionally waited for positive destination evidence. V6 then saw only
    UNKNOWN and immediately ran its generic Start/Down/Confirm bootstrap anyway.

    That allowed the fallback ladder to inject unrelated inputs while a known menu
    action was still settling. V14 makes the arbitration explicit: while V3 owns a
    pending evidence-backed menu transaction, unattended bootstrap may observe but
    may not emit an input. If the transaction eventually resolves positively, normal
    routing continues. If it times out as ambiguous, V3 clears it and bootstrap is
    free to resume on subsequent ticks.
    """

    name = "nfs_hot_pursuit_2"

    def __init__(self, cfg: dict) -> None:
        super().__init__(cfg)
        self.menu_bootstrap_interlock_ticks = 0
        self.menu_bootstrap_interlock_events = 0
        self._menu_bootstrap_interlock_active = False
        self.steering_prediction_resets = 0
        self.stall_evidence_resets = 0

    def _update_prediction(self, ctx: ProfileContext) -> None:
        # The inherited predictor clamps elapsed time to 0.5 seconds. After a
        # longer capture gap or menu transition, that can turn unrelated road
        # samples into an exaggerated derivative. Re-seed from current geometry.
        if self.last_prediction_at > -1e8:
            elapsed = ctx.now - self.last_prediction_at
            if elapsed <= 0.0 or elapsed > 0.5:
                self.last_prediction_at = -1e9
                self.center_rate = 0.0
                self.curvature_rate = 0.0
                self.steering_prediction_resets += 1
        super()._update_prediction(ctx)

    def _send_racing_steer(self, controller: Controller, steer: float) -> None:
        # V3/V4/V5 each emit a stick update before V11's final clamp. Bound
        # each physical output, not the requested steering used by corner
        # speed control and hazard/shortcut arbitration.
        controller.set_left_stick(self._clamp(steer, self.racing_max_steer), 0.0)

    def _drive(self, controller: Controller, ctx: ProfileContext) -> str:
        # V11 can bypass V3's low-motion timer during launch or moving-blind
        # driving. An old low-motion sample must not survive those paths.
        phase_age = max(0.0, ctx.now - self.phase_since)
        if self.low_motion_since is not None and (
            phase_age <= self.launch_guard_seconds
            or self.road.confidence < self.drive_confidence
            or ctx.motion >= self.stall_motion_threshold
        ):
            self.low_motion_since = None
            self.stall_evidence_resets += 1
        return super()._drive(controller, ctx)

    def _bootstrap_tick(self, controller: Controller, ctx: ProfileContext) -> str:
        pending_action = self.pending_menu_action
        pending_screen = self.pending_menu_screen
        if pending_action is not None and pending_screen is not None:
            controller.release_all()
            controller.neutral_sticks()
            self.menu_bootstrap_interlock_ticks += 1
            if not self._menu_bootstrap_interlock_active:
                self.menu_bootstrap_interlock_events += 1
                self._menu_bootstrap_interlock_active = True
            age = max(0.0, ctx.now - self.pending_menu_since)
            return (
                "unattended bootstrap interlocked: pending menu "
                f"{pending_action} from {pending_screen.value} age={age:.1f}s"
            )

        self._menu_bootstrap_interlock_active = False
        return super()._bootstrap_tick(controller, ctx)

    def telemetry(self, ctx: ProfileContext) -> dict:
        state = super().telemetry(ctx)
        pending_age = None
        if self.pending_menu_action is not None:
            pending_age = round(max(0.0, ctx.now - self.pending_menu_since), 2)
        state.update(
            {
                "nfs_policy_version": 14,
                "nfs_steering_prediction_resets": self.steering_prediction_resets,
                "nfs_stall_evidence_resets": self.stall_evidence_resets,
                "nfs_menu_bootstrap_interlock_active": self._menu_bootstrap_interlock_active,
                "nfs_menu_bootstrap_interlock_ticks": self.menu_bootstrap_interlock_ticks,
                "nfs_menu_bootstrap_interlock_events": self.menu_bootstrap_interlock_events,
                "nfs_menu_bootstrap_interlock_pending_action": self.pending_menu_action,
                "nfs_menu_bootstrap_interlock_pending_age": pending_age,
            }
        )
        return state
