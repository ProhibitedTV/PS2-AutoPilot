from __future__ import annotations

import hashlib

from ps2_autopilot.controllers.base import Controller
from ps2_autopilot.jak_skill_engine import ActiveSkill
from ps2_autopilot.jak_objectives import GeyserObjective
from ps2_autopilot.spatial_progress import SpatialProgressMonitor, SpatialRouteCycleMonitor
from ps2_autopilot.spatial_world import SpatialWorldGraph
from ps2_autopilot.spatial_route import SpatialRouteTracker

from .base import ProfileContext
from .jak_and_daxter import JakPhase
from .jak_and_daxter_v15 import VisualGoal
from .jak_and_daxter_v22 import JakAndDaxterV22Profile as _JakAndDaxterV22BaseProfile


class JakAndDaxterV22Profile(_JakAndDaxterV22BaseProfile):
    """Reviewed V22 production wrapper with upstream ownership gaps closed.

    The first atomic-engine review found three call paths above `_on_foot` that could
    violate transaction ownership. Keep the fixes isolated here so the initial V22
    implementation remains readable while the registered/exported V22 class is the
    hardened variant.

    The production wrapper also closes a consequence-learning gap around water. A
    confirmed water entry is severe enough to remain dangerous after the short
    episode quarantine expires, and a successful swim exit teaches the experience
    table which left/right escape direction actually returned Jak to land.
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__(cfg)

        # V21's original 0.72 water penalty intentionally required two water entries
        # before a route crossed the 1.25 persistent-danger threshold. V13+ now uses a
        # much stricter coherent-water ownership gate, so a *confirmed* entry can be
        # treated as strong evidence immediately. Progress rewards can still
        # rehabilitate an area later if the classification was overly conservative.
        default_floor = self.learning_danger_threshold + 0.10
        self.v22_water_danger_floor = max(
            self.learning_danger_threshold + 0.01,
            min(10.0, float(cfg.get("v22_water_danger_floor", default_floor))),
        )
        self.learning_water_penalty = max(
            self.learning_water_penalty,
            self.v22_water_danger_floor,
        )

        self.v22_water_entry_keys: tuple[str, ...] = ()
        self.v22_water_escape_learning_events = 0
        self.v22_last_water_escape_direction = 0.0
        self.v22_semantic_shortfall_rejections = 0
        self.v22_platform_failure_learning_events = 0
        self.spatial_progress = SpatialProgressMonitor(
            radius=self.learning_position_validation_min,
            max_gap_seconds=1.0,
        )
        self.spatial_route = SpatialRouteCycleMonitor(
            cell_size=self.objective_planner.position_bucket_size,
            max_gap_seconds=1.0,
        )
        self._spatial_route_stage = self.objective.stage
        self._spatial_route_progress_events = self.objective_planner.progress_events
        self._spatial_watchdog_serviced = False
        self.v22_spatial_mobility_probes = 0
        self.v22_spatial_route_relocations = 0
        self.world_graph_area = str(cfg.get("world_graph_area") or "").strip()
        self.world_graph: SpatialWorldGraph | None = None
        self.world_graph_advisory_route: tuple[str, ...] | None = None
        self.world_graph_next_plan_at = 0.0
        self.world_graph_route_tracker = SpatialRouteTracker()

        # Boot menus are a one-way transaction. Green foliage and the emulator
        # chrome can resemble menu ROIs; they must not interrupt actual gameplay
        # or restart the opening. The supervisor creates a fresh policy on reboot.
        self.v22_boot_slot_selected_at: float | None = None
        self.v22_boot_save_completed = False
        self._shore_exit_pending: tuple[float, float, tuple[float, float, float]] | None = None
        self._shore_exit_sample_at: float | None = None
        self._shore_exit_last_position: tuple[float, float, float] | None = None
        self._swim_failed_legs = 0
        self._swim_sweep_direction = 0.0
        self._swim_sweep_count = 0
        self.v22_swim_sweeps = 0
        self.v22_shore_exit_reentries = 0
        self.v22_shore_wall_stalls = 0
        self.v22_swim_recovery_exhausted = False

    def _read_ocr_title_gate(self, ctx: ProfileContext) -> bool:
        super()._read_ocr_title_gate(ctx)
        launched = self.campaign_launch_at is not None
        playing = self.gameplay_session_established
        if launched or playing:
            self.title_gate_visible = False
            self.main_menu_visible = False
            self.new_game_selected = False
        self.save_file_selector_visible = bool(
            self.save_file_selector_visible
            and launched
            and not playing
            and self.v22_boot_slot_selected_at is None
        )
        slot_at = self.v22_boot_slot_selected_at
        visible, kind, _ = self._save_prompt_evidence(self.last_ocr_text)
        # Do not turn a visual-only match into approval to create/overwrite a save.
        # Require both prompt text and an unambiguous current YES/NO highlight.
        self.save_prompt_visible = bool(
            self.save_prompt_visible
            and not playing
            and not self.v22_boot_save_completed
            and slot_at is not None
            and 0.0 <= ctx.now - slot_at <= 8.0
            and visible
            and kind in {"create", "overwrite", "save"}
            and self.save_yes_selected != self.save_no_selected
        )
        if not self.save_prompt_visible:
            self.save_target_requested_at = None
        return bool(
            self.title_gate_visible or self.main_menu_visible
            or self.save_file_selector_visible or self.save_prompt_visible
        )

    def _save_file_selector_gate(self, controller: Controller, ctx: ProfileContext) -> str:
        before = self.save_file_confirms
        action = super()._save_file_selector_gate(controller, ctx)
        if self.save_file_confirms > before:
            self.v22_boot_slot_selected_at = ctx.now
        return action

    def _save_prompt_gate(self, controller: Controller, ctx: ProfileContext) -> str:
        before = self.save_prompt_confirms
        action = super()._save_prompt_gate(controller, ctx)
        if self.save_prompt_confirms > before:
            self.v22_boot_save_completed = True
        return action

    def _completed_scout_target(self, goal: VisualGoal) -> bool:
        flies = self.objective.flies_delta
        return bool(
            goal.kind == "scout_box"
            and flies is not None and flies >= 7
            and self.objective.stage in {
                GeyserObjective.BLUE_ECO_DOOR,
                GeyserObjective.CLIFF_CELL,
                GeyserObjective.RETURN_WARP,
            }
        )

    def _goal_has_navigation_authority(
        self, goal: VisualGoal, *, ignore_cooldown: bool = False
    ) -> bool:
        # Also veto a previously cached Scout Fly target after the objective
        # changes, even before the next expensive vision refresh.
        if self._completed_scout_target(goal):
            return False
        return super()._goal_has_navigation_authority(goal, ignore_cooldown=ignore_cooldown)

    def _best_visual_goal(self, frame) -> VisualGoal:
        candidates = [
            goal for goal in self._raw_goal_candidates(frame)
            if not self._completed_scout_target(goal)
        ]
        # A high-scoring advisory hint must not hide a lower-scoring target
        # that actually has authority to advance the current objective.
        eligible = [
            goal for goal in candidates
            if goal.score >= self.goal_min_score
            and self._goal_has_navigation_authority(goal, ignore_cooldown=True)
        ]
        return max(eligible or candidates, key=lambda goal: goal.score, default=VisualGoal())

    def _maybe_progress_probe(self, controller: Controller, ctx: ProfileContext) -> bool:
        # `_production_gameplay` checks the HUD probe before dispatching to `_on_foot`.
        # An active atomic skill therefore has to defer the probe at this higher layer
        # or an 0.8s R2 hold can consume most/all of a jump transaction's timeout.
        if self.atomic_skills.is_active:
            if self.next_progress_probe_at is not None and ctx.now >= self.next_progress_probe_at:
                self.next_progress_probe_at = ctx.now + max(1.0, self.v22_skill_timeout)
            return False
        return super()._maybe_progress_probe(controller, ctx)

    def _verify_atomic_skill(self, skill, ctx: ProfileContext) -> bool:
        # If trusted contact telemetry explicitly says Jak is airborne, neither XYZ
        # nor ordinary optical motion may close a landing-required transaction. This
        # check must happen before the base motion fallback, not only in its XYZ branch.
        grounded = self._semantic_grounded(ctx)
        if grounded is False and not bool(skill.payload.get("allow_air_success", False)):
            return False
        # A trusted, movement-validated XYZ sample is stronger than optical
        # motion. Camera rotation/animation must not turn a short or stalled
        # jump into a successful platforming outcome.
        if self.learning_position_validated and skill.start_position is not None:
            position = self._raw_position(ctx)
            if position is not None:
                displacement = self._distance(skill.start_position, position)
                threshold = float(skill.payload.get("min_displacement", self.v22_jump_displacement))
                if displacement < threshold:
                    self.v22_semantic_shortfall_rejections += 1
                    return False
                self.v22_semantic_verifications += 1
                if grounded is True:
                    self.v22_grounded_verifications += 1
                self.v22_last_verification = f"xyz:{displacement:.3f}"
                return True
        return super()._verify_atomic_skill(skill, ctx)

    def _atomic_failure(self, ctx: ProfileContext, result: str) -> ActiveSkill | None:
        item = super()._atomic_failure(ctx, result)
        # Only exhausted, grounded platforming attempts with a verified XYZ
        # shortfall are evidence against the launch location. Do not teach the
        # memory that a timeout, airborne wait, or missing PINE sample is danger.
        if (
            item is None
            or not self.learning_enabled
            or result != "verify-failed"
            or item.name not in {"jump", "double_jump", "roll_jump", "platform_chain"}
            or not self.learning_position_validated
            or item.start_position is None
            or not self._trusted_semantic(ctx)
            or self._semantic_grounded(ctx) is not True
        ):
            return item
        position = self._raw_position(ctx)
        if position is None:
            return item
        threshold = float(item.payload.get("min_displacement", self.v22_jump_displacement))
        if self._distance(item.start_position, position) >= threshold:
            return item
        key = self.experience.position_key(item.start_position)
        if key is None:
            return item

        # Reuse the existing mild stall penalty, not the water/death penalty
        # or episode quarantine. Repeated failures can encourage relocation,
        # while verified progress can rehabilitate the location.
        self.experience.mark(
            (key,), now=ctx.now, event="platforming-shortfall",
            danger=self.learning_stall_penalty, stall=True,
        )
        self.v22_platform_failure_learning_events += 1
        self.learning_last_event = "platforming-shortfall"
        self.experience.maybe_save(ctx.now)
        return item

    def _start_ledge_jump(self, controller: Controller, ctx: ProfileContext) -> str:
        # The base constructor starts the transaction. Service ALIGN once more with the
        # live controller on the same tick so a previously persistent stick command
        # cannot survive for nearly the whole alignment window.
        super()._start_ledge_jump(controller, ctx)
        return self._service_atomic_skill(controller, ctx)

    def _observe_world_graph(self, ctx: ProfileContext, position: tuple[float, float, float]) -> None:
        # The current PINE schema has no validated level identifier. Require an
        # operator-selected coordinate space rather than merge unrelated levels.
        if not self.world_graph_area:
            return
        game_id = ctx.semantic.get("pine_game_id")
        crc = ctx.semantic.get("pine_game_crc")
        if (
            not game_id or not crc
            or ctx.semantic.get("pine_schema_verified") is not True
            or ctx.semantic.get("pine_semantic_schema") != "jak1-goal-symbols-v1"
        ):
            self._reset_world_graph_continuity()
            return
        scope = f"{game_id}:{crc}:jak1-goal-symbols-v1:{self.world_graph_area}"
        if self.world_graph is None or self.world_graph.scope != scope:
            self.world_graph_route_tracker.interrupt()
            self.world_graph_advisory_route = None
            self.world_graph_next_plan_at = 0.0
            if self.world_graph is not None:
                self.world_graph.maybe_save(ctx.now, force=True)
            digest = hashlib.blake2s(scope.encode("utf-8"), digest_size=8).hexdigest()
            path = self.experience.path.with_name(f"jak_world_{digest}.json")
            self.world_graph = SpatialWorldGraph(
                path, scope=scope, cell_size=self.objective_planner.position_bucket_size,
                max_step=self.learning_position_validation_max,
            )
        self.world_graph.observe(position, ctx.now)
        self._refresh_world_graph_advice(ctx)

    def _refresh_world_graph_advice(self, ctx: ProfileContext) -> None:
        graph = self.world_graph
        start = graph.previous_cell if graph else None
        if (
            start is None
            or not self.objective.replan_due
            or self.objective.stage in {GeyserObjective.RETURN_WARP, GeyserObjective.COMPLETE}
        ):
            self.world_graph_advisory_route = None
            self.world_graph_route_tracker.interrupt()
            return
        token = (graph.scope, graph.continuity_epoch)
        tracker = self.world_graph_route_tracker
        was_tracking = tracker.active
        tracker.observe(start, ctx.now, token=token)
        if was_tracking and not tracker.active:
            self.world_graph_advisory_route = None
            self.world_graph_next_plan_at = max(self.world_graph_next_plan_at, ctx.now + 5.0)
            return
        if tracker.active:
            remaining = tracker.route[tracker.index:]
            if any(graph.edge_blocked(a, b) for a, b in zip(remaining, remaining[1:])) or (
                graph.cell_size == self.experience.bucket_size and any(
                    self.experience.score(("xyz:" + key,)) >= self.learning_danger_threshold
                    for key in remaining
                )
            ):
                tracker.interrupt()
                self.world_graph_advisory_route = None
                self.world_graph_next_plan_at = max(self.world_graph_next_plan_at, ctx.now + 5.0)
                return
            else:
                self.world_graph_advisory_route = remaining
                return
        elif tracker.status != "idle":
            self.world_graph_advisory_route = None
        if self.world_graph_advisory_route and self.world_graph_advisory_route[0] != start:
            self.world_graph_advisory_route = None
        if ctx.now < self.world_graph_next_plan_at:
            return
        self.world_graph_next_plan_at = ctx.now + 5.0
        # The experience table can be joined only when the grids are identical.
        blocked = frozenset(
            key for key in graph.nodes
            if graph.cell_size == self.experience.bucket_size
            and self.experience.score(("xyz:" + key,)) >= self.learning_danger_threshold
        )
        self.world_graph_advisory_route = graph.exploration_route(start, blocked=blocked)
        if self.world_graph_advisory_route:
            tracker.start(self.world_graph_advisory_route, cell=start, now=ctx.now, token=token)

    def _reset_world_graph_continuity(self) -> None:
        self.world_graph_route_tracker.interrupt()
        self.world_graph_advisory_route = None
        if self.world_graph is not None:
            self.world_graph.reset_continuity()

    def _refresh_mobility_stall(self, ctx: ProfileContext) -> None:
        self._spatial_watchdog_serviced = True
        if (
            self.objective.stage != self._spatial_route_stage
            or self.objective_planner.progress_events != self._spatial_route_progress_events
        ):
            self.spatial_route.reset()
            self._reset_world_graph_continuity()
            self._spatial_route_stage = self.objective.stage
            self._spatial_route_progress_events = self.objective_planner.progress_events
        if (
            not self._mobility_safe()
            or self._visual_goal_actionable()
            or self.atomic_skills.is_active
            or self.navigation_commit_active
            or self.mobility_active
            or ctx.now < self.shore_exit_commit_until
        ):
            self.spatial_progress.reset()
            self.spatial_route.reset()
            self._reset_world_graph_continuity()
            self.mobility_low_motion_since = None
            return

        grounded = self._semantic_grounded(ctx)
        if grounded is False:
            self.spatial_progress.reset()
            self.spatial_route.reset()
            self._reset_world_graph_continuity()
            self.mobility_low_motion_since = None
            return
        position = (
            self._raw_position(ctx)
            if self.learning_position_validated and grounded is True
            else None
        )
        if position is None:
            # Never combine an old spatial timer with new optical evidence.
            if self.spatial_progress.anchor is not None:
                self.mobility_low_motion_since = None
            self.spatial_progress.reset()
            self.spatial_route.reset()
            self._reset_world_graph_continuity()
            super()._refresh_mobility_stall(ctx)
            return

        self.mobility_low_motion_since = self.spatial_progress.observe(position, ctx.now)
        self.spatial_route.observe(position, ctx.now)
        self._observe_world_graph(ctx, position)

    def _spatial_route_due(self, ctx: ProfileContext) -> bool:
        return bool(
            self.spatial_route.period
            and self.objective.replan_due
            and self.objective.stage not in {GeyserObjective.RETURN_WARP, GeyserObjective.COMPLETE}
            and ctx.now >= self.next_stagnation_macro_at
            and self._mobility_safe()
            and not self._visual_goal_actionable()
            and not self.atomic_skills.is_active
            and not self.navigation_commit_active
            and not self.mobility_active
        )

    def _mobility_due(self, ctx: ProfileContext) -> bool:
        return self._spatial_route_due(ctx) or super()._mobility_due(ctx)

    def tick(self, controller: Controller, ctx: ProfileContext) -> str:
        self._spatial_watchdog_serviced = False
        action = super().tick(controller, ctx)
        if self.phase == JakPhase.DEATH:
            self._clear_pending_shore_exit()
            self._reset_swim_sweeps()
        if not self._spatial_watchdog_serviced:
            # Menus, presentation, special modes and other exclusive owners
            # bypass the on-foot mobility monitor. Do not count that time.
            self.spatial_progress.reset()
            self.spatial_route.reset()
            self._reset_world_graph_continuity()
            self.mobility_low_motion_since = None
        if self.world_graph is not None:
            self.world_graph.maybe_save(ctx.now)
        return action

    def _start_mobility_probe(self, controller: Controller, ctx: ProfileContext) -> str:
        if self._spatial_route_due(ctx):
            self.spatial_progress.reset()
            self.spatial_route.reset()
            self._reset_world_graph_continuity()
            self.mobility_low_motion_since = None
            self.v22_spatial_route_relocations += 1
            self._begin_stagnation_commit(ctx, reason="spatial-route-cycle")
            return self._service_navigation_commit(controller, ctx)
        if self.spatial_progress.anchor is not None:
            self.v22_spatial_mobility_probes += 1
        self.spatial_progress.reset()
        self.spatial_route.reset()
        self._reset_world_graph_continuity()
        self.mobility_low_motion_since = None
        super()._start_mobility_probe(controller, ctx)
        return self._service_atomic_skill(controller, ctx)

    def _record_water_entry(self, ctx: ProfileContext) -> None:
        super()._record_water_entry(ctx)
        # Preserve the approach cells before normal sampling moves the current scene
        # away from the shoreline. These are the cells that should learn which escape
        # direction worked when the swim controller eventually reaches dry land.
        self.v22_water_entry_keys = tuple(self.learning_episode_avoid_keys)

    def _remember_successful_water_escape(
        self,
        ctx: ProfileContext,
        *,
        direction: float,
    ) -> None:
        keys = self.v22_water_entry_keys
        if not self.learning_enabled or not keys:
            self.v22_water_entry_keys = ()
            return

        learned_direction = 1.0 if float(direction) >= 0.0 else -1.0
        self.experience.mark_escape_result(
            keys,
            direction=learned_direction,
            success=True,
            now=ctx.now,
        )
        self.v22_water_escape_learning_events += 1
        self.v22_last_water_escape_direction = learned_direction
        self.learning_last_event = "water-escape-success"
        self.v22_water_entry_keys = ()
        # A successful exit is valuable persistent evidence. Respect the normal save
        # cadence rather than forcing disk I/O on the gameplay tick.
        self.experience.maybe_save(ctx.now)

    def _start_water_uturn(self, ctx: ProfileContext, *, reason: str) -> None:
        super()._start_water_uturn(ctx, reason=reason)
        if self.water_ratio_total < 0.60 or self.water_near_shore:
            return
        self._swim_failed_legs += 1
        if self._swim_failed_legs < 2:
            return
        if self._swim_sweep_count >= 5:
            self.v22_swim_recovery_exhausted = True
            return
        # In open water, slightly different left/right blue ratios are not a
        # shore bearing. Sweep consistently instead of undoing the last turn.
        if not self._swim_sweep_direction:
            self._swim_sweep_direction = self.water_nav_direction
        self.water_nav_direction = self._swim_sweep_direction
        self.water_nav_mode_until = ctx.now + max(self.water_uturn_seconds, 1.65)
        self.water_direction_locked_until = self.water_nav_mode_until + self.water_direction_lock_seconds
        self._swim_sweep_count += 1
        self.v22_swim_sweeps += 1

    def _water_escape(self, controller: Controller, ctx: ProfileContext) -> str:
        if self.v22_swim_recovery_exhausted:
            self.water_watchdog_uturn_pending = False
            self._neutral_once(controller)
            self.current_action = "jak: V22 swim recovery exhausted; neutral hold"
            return self.current_action
        return super()._water_escape(controller, ctx)

    def _clear_pending_shore_exit(self) -> None:
        self._shore_exit_pending = None
        self._shore_exit_sample_at = None
        self._shore_exit_last_position = None

    def _refresh_water_state(self, ctx: ProfileContext) -> None:
        was_active = self.water_escape_active
        previous_direction = self.water_nav_direction
        super()._refresh_water_state(ctx)

        if self.water_escape_active:
            if not was_active:
                # A short false-dry gap must not erase the failed sweep budget.
                if self._shore_exit_pending is not None or ctx.now < self.shore_exit_commit_until:
                    self.v22_shore_exit_reentries += 1
                self.shore_exit_commit_until = 0.0
                self._clear_pending_shore_exit()
            return

        # The unfiltered center crop can report high water on shadowed sand.
        # Require the coherent foreground to be dry in Jak's direction of travel.
        if (
            self.shoreline_risk.active
            or self.water_geometry_confirmed
            or self.shoreline_risk.center > max(0.10, self.water_release_ratio)
        ):
            self._clear_pending_shore_exit()
            return
        position = self._raw_position(ctx) if self.learning_position_validated else None
        if position is None or self._semantic_grounded(ctx) is False:
            self._clear_pending_shore_exit()
            return
        if was_active:
            self._shore_exit_pending = (ctx.now, previous_direction or self.shore_exit_direction, position)
            self._shore_exit_sample_at = ctx.now
            self._shore_exit_last_position = position
            return
        pending = self._shore_exit_pending
        if pending is None or self._shore_exit_sample_at is None:
            return
        started_at, direction, origin = pending
        if ctx.now - self._shore_exit_sample_at > 1.0 or ctx.now >= self.shore_exit_commit_until:
            self._clear_pending_shore_exit()
            return
        last_position = self._shore_exit_last_position
        if last_position is None or self._distance(last_position, position) > self.learning_position_validation_max:
            self._clear_pending_shore_exit()
            return
        self._shore_exit_sample_at = ctx.now
        self._shore_exit_last_position = position
        age = ctx.now - started_at
        displacement = self._distance(origin, position)
        if age >= 1.5 and displacement < 0.35:
            # Real trace: the old eight-second inland commit ran into a rock
            # wall with effectively unchanged position. Let normal land recovery
            # pick a new heading, but never learn this attempted exit as a win.
            self.shore_exit_commit_until = ctx.now
            self.v22_shore_wall_stalls += 1
            self._clear_pending_shore_exit()
            return
        if age >= 2.0 and displacement >= 2.0:
            self._remember_successful_water_escape(ctx, direction=direction)
            self._clear_pending_shore_exit()
            self._reset_swim_sweeps()

    def _reset_swim_sweeps(self) -> None:
        self._swim_failed_legs = 0
        self._swim_sweep_direction = 0.0
        self._swim_sweep_count = 0
        self.v22_swim_recovery_exhausted = False

    def telemetry(self, ctx: ProfileContext) -> dict:
        state = super().telemetry(ctx)
        state.update(
            {
                "jak_skill_semantic_shortfall_rejections_v22": self.v22_semantic_shortfall_rejections,
                "jak_learning_platform_failure_events_v22": self.v22_platform_failure_learning_events,
                "jak_spatial_mobility_probes_v22": self.v22_spatial_mobility_probes,
                "jak_spatial_route_cycle_period_v22": self.spatial_route.period,
                "jak_spatial_route_relocations_v22": self.v22_spatial_route_relocations,
                "jak_world_graph_scope": self.world_graph.scope if self.world_graph else None,
                "jak_world_graph_nodes": len(self.world_graph.nodes) if self.world_graph else 0,
                "jak_world_graph_observed_edges": len(self.world_graph.edges) if self.world_graph else 0,
                "jak_world_graph_blocked_edges": sum(
                    count >= self.world_graph.FAILURE_LIMIT
                    for count in self.world_graph.edge_failures.values()
                ) if self.world_graph else 0,
                "jak_world_graph_advisory_route": list(self.world_graph_advisory_route or ()),
                "jak_world_graph_shadow_route_status": self.world_graph_route_tracker.status,
                "jak_world_graph_shadow_next_cell": self.world_graph_route_tracker.next_cell,
                "jak_world_graph_shadow_waypoints_reached": self.world_graph_route_tracker.index,
                "jak_spatial_watchdog_active_v22": self.spatial_progress.anchor is not None,
                "jak_learning_water_danger_floor_v22": round(self.v22_water_danger_floor, 3),
                "jak_learning_water_escape_events_v22": self.v22_water_escape_learning_events,
                "jak_shore_exit_reentries_v22": self.v22_shore_exit_reentries,
                "jak_shore_wall_stalls_v22": self.v22_shore_wall_stalls,
                "jak_swim_sweeps_v22": self.v22_swim_sweeps,
                "jak_swim_recovery_exhausted_v22": self.v22_swim_recovery_exhausted,
                "jak_learning_last_water_escape_direction_v22": (
                    "R" if self.v22_last_water_escape_direction > 0.0
                    else "L" if self.v22_last_water_escape_direction < 0.0
                    else "none"
                ),
                "jak_learning_water_entry_keys_pending_v22": len(self.v22_water_entry_keys),
            }
        )
        return state
