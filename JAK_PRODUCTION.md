# Jak and Daxter: The Precursor Legacy — production runtime

`jak_and_daxter` is game #2 for PS2 AutoPilot. Madden NFL 2005 remains isolated as the soak-tested game #1 profile; none of the Jak policy below is shared with Madden.

The registered production profile is currently **Jak V21**. “Production-candidate” means the real boot/save/gameplay path is operational and the agent can run unattended, not that it can yet complete Geyser Rock reliably.

## Live-proven lifecycle

Real PCSX2 sessions have exercised the current path through:

```text
PRESS START
 -> MAIN MENU / NEW GAME
 -> SAVE-FILE / SLOT FLOW
 -> OVERWRITE CONFIRMATION when applicable
 -> OPENING PRESENTATION
 -> GEYSER ROCK GAMEPLAY
```

The save-file selector is no longer an uncalibrated blind-confirm boundary. Save/overwrite screens own input ahead of locomotion, and the overwrite confirmation can be recovered even when AutoPilot starts while already parked on that screen. Unknown or destructive save semantics still fail closed.

Modern PCSX2 Qt window attachment is supported by executable/PID identity rather than requiring the render-window title to contain `PCSX2`.

## What the game requires

The Precursor Legacy is not a single-control-mode game. On foot, Jak uses continuous left-stick locomotion and right-stick camera control, with jump/double-jump, crouch/high-jump, roll/roll-jump, punch and spin. The campaign also puts the player on the A-Grav Zoomer, on Flut Flut, behind a cannon, and into special minigames such as fishing. These contexts reuse buttons with different semantics, so aggressive input must remain mode-specific.

Persistent progress is centered on Power Cells, Precursor Orbs and Scout Flies. Seven Scout Flies in an area award a Power Cell, Orbs can be exchanged for Cells, and Cell counts gate later regions. The runtime therefore treats collectible totals and objective transitions as progress evidence rather than treating raw screen motion as success.

Useful reference points encoded in `jak_knowledge.py` include:

- on-foot: left stick move, right stick camera, Cross jump/double jump, L1/R1 crouch/roll, Square punch, Circle spin, L2/R2 stats HUD, Start status/pause;
- A-Grav Zoomer: left stick steer/pitch, right stick camera, Cross accelerate, L1/R1 hop/tight turn;
- Flut Flut: left stick move, right stick camera, Cross jump/flutter, Square headbutt;
- cannon: left stick aim, Cross fire/charge, Triangle exit;
- only uncontroversial progression gates are encoded as hard milestones when the repository has sufficient evidence; uncertain values stay observation-driven.

## V21 architecture

V21 sits on a long sequence of live-derived fixes rather than replacing them wholesale. The current stack includes:

- verified title/New Game/save/overwrite transactions with menu-exclusive input ownership;
- hands-off story/opening presentation behavior;
- continuous analog locomotion and camera steering;
- gameplay-only jump, roll-jump, ledge and recovery behaviors;
- target tracking, persistence, validation, blacklisting and bounded attention budgets;
- navigation-owned macro commits so visual reward hypotheses cannot constantly steal steering;
- stagnation relocation instead of endless camera-only scans;
- water and shoreline recovery with conservative geometry checks and vetoes for uniform sky/lighting blue and side-only water evidence;
- dedicated safe policies for Zoomer, Flut Flut and cannon, plus deliberately limited fishing behavior;
- runtime loop/capture/policy pressure telemetry and load shedding for expensive Jak perception;
- optional **read-only** PCSX2 PINE telemetry;
- self-resolving Jak 1 GOAL symbol-table/schema discovery instead of invented absolute addresses;
- persistent online consequence learning in `state/jak_experience.json`.

## Read-only semantic telemetry

The PINE path is deliberately read-only. It may inspect the running game but does not write memory, execute game code, or use PINE to alter save state.

On the validated retail build, the semantic resolver has live-resolved the GOAL symbol table, `*target*`, `*game-info*`, and a target root derived from `trsqv`. The transform layout was corrected using GOAL's `basic` object layout after a live sample revealed that the previous offset was reading the `(1,1,1)` scale vector as velocity.

Schema resolution is stronger than blindly trusting every emitted coordinate. V21 will not create persistent XYZ learning keys until the live position fields demonstrate plausible movement. Until then, the learning layer can use a brightness-resistant visual scene fingerprint. This prevents a bad/static semantic sample from teaching the agent that unrelated hazards all occur at one coordinate.

### Coordinate schema change

Use `jak1-goal-symbols-v2` for new spatial captures. The previous reader treated
the boxed GOAL pointer as the start of the aligned allocation, shifting the
vectors by one float. Its reported Z was the constant W component, not a world
axis. Old traces still document footage and collectible counters, but cannot
recover the missing coordinate. Recollect waypoints and camera movement fits.
Old learned XYZ keys and graph files are preserved in separate namespaces; they
do not advise the corrected runtime.

## Persistent consequence learning

V21 is intentionally a small online experience system rather than live neural-network training. It is designed to change behavior after a few meaningful outcomes:

- confirmed water entry penalizes the recent approach and creates an immediate episode-level no-return route;
- repeated water/stall failures accumulate persistent danger;
- explicit death or a checkpoint-like semantic displacement after recent danger produces a stronger route penalty;
- verified collectible/progression gains reward the recent route;
- revisiting learned danger preempts generic wandering with an atomic backoff/pivot/relocation maneuver;
- successful left/right escape outcomes are remembered and preferred on later encounters;
- consequence-bearing memory survives AutoPilot restarts in the gitignored `state/` directory.

The memory is inspectable by design. It is a foundation for a later world graph, not a claim that the game can currently be learned end-to-end from scratch without further policy work.

## Current Geyser Rock benchmark

The active benchmark is to graduate Geyser Rock before expanding into the open world. A successful fresh run must eventually:

- obtain all four Geyser Rock Power Cells;
- free all seven Scout Flies;
- complete the Blue Eco door transaction;
- complete the cliff/platform sequence;
- return through the warp gate;
- require no human controller intervention.

The longer-term graduation target is repeated fresh-boot success, not one lucky run.

That benchmark is **not yet complete**. Current live runs can reach and move around Geyser Rock, but reliable objective navigation/platforming remains the main frontier.

## Safety boundaries

Production does **not** mean “press buttons through every unknown screen.” Menu/save/cutscene ownership outranks gameplay policy. Unknown destructive save semantics fail closed, and ordinary presentation remains hands-off.

The raw movement/watchdog layers may perform active escape inputs only while the profile owns gameplay. During menus and presentation, controller state is neutralized rather than allowing locomotion or recovery actions to leak into transactions.

PINE remains advisory/read-only. Vision/menu safety does not depend on it, and V21 validates movement before using semantic XYZ for persistent learning.

## Acceptance still required

Before calling Jak soak-tested rather than production-candidate, the project still needs:

- end-to-end live validation that semantic XYZ changes coherently during controllable movement;
- live validation that collectible counters change on real collection events;
- a sparse Geyser Rock node/edge graph derived from validated positions and outcomes;
- verified ALIGN / COMMIT / AIRBORNE / LAND-VERIFY skill controllers for platforming;
- autonomous Geyser Rock graduation from fresh starts;
- representative death/checkpoint and special-mode validation;
- a clean 2-hour unattended soak;
- a clean 8-hour unattended soak;
- repeated fresh-boot graduation runs without human input.

Until those gates pass, “production-candidate” is the intentional maturity label.

## Experimental observed world graph

For a supervised, single-area calibration run, add `world_graph_area: geyser_rock` under the Jak profile configuration. Leave it unset for normal unattended runs until a reliable runtime level identity is available. Stop or disable recording before leaving the named coordinate space. The graph records only ordinary grounded exploration with movement-validated, fresh, schema-verified PINE XYZ and game ID/CRC. Nodes are position buckets; directed edges are observed transitions, not certified routes. Gaps, menu/skill ownership and large discontinuities break continuity. A build/area-scoped `jak_world_*.json` beside the experience memory is periodically saved atomically. Telemetry reports the scope and node/edge counts. The graph is bounded and does not steer the controller or replace the trace-calibrated Geyser route manifest. No named landmark coordinates are prepopulated.


### Fixed-camera movement calibration (offline advisory)

Before granting graph navigation controller authority, gather controlled intervals
in a safe, flat single-area lab with stable camera orientation, verified PINE X/Z
position and grounded contact. Record actual normalized left-stick inputs and
matching displacement (end minus start, world X/Z) and elapsed seconds; exclude
camera turns, button/skill actions, collisions, menus, respawns and stale samples.
Use four or more independent training intervals spanning both axes (including
opposite directions) and at least two separate held-out intervals spanning both
axes. Retain the original trace and controller evidence for review. Do not reuse
the transform after changing camera orientation, game build or coordinate space.

Prepare a JSON capture with schema `spatial-movement-capture-v1`, nonempty
`game_id`, `game_crc`, `area`, `camera_context`, and the boolean
`fixed_camera_grounded_intervals_reviewed` set true only after reviewing the
native evidence. The `training` and `validation` arrays contain objects with
`stick` (two normalized values), `displacement` (two world X/Z values) and
`seconds` (0.1–2.0). Run:

```shell
python -m ps2_autopilot.spatial_calibration_cli path/to/capture.json
```

The command is read-only and produces an advisory matrix, conditioning and
training/held-out residuals. Both input sets and the fitted transform must be
well-conditioned, and every interval must meet the default 25% relative velocity
error budget. Passing synthetic tests or a manually reviewed fixed-camera fit
does not establish a live heading estimator or authorize autonomous steering.
No capture values are supplied here because native calibration is outstanding.


### Controller-command evidence

With the virtual gamepad backend and runtime observability enabled, fresh
identity-verified PINE polls can now carry `controller_semantic_evidence` in
the full verbose state. It contains a proxy session ID, command epoch, exact
normalized forwarded stick values, held action names, and monotonic bounds
around the semantic read. A successful full controller reset establishes the
known baseline. Small stick changes and discrete actions advance the epoch even
when a stick log entry is sampled out; repeated identical stick writes do not.
Cached or failed polls and unknown command state do not get paired with fresh
command evidence. The record is taken before that decision's policy inputs.

These snapshots are not emulator controller readback, camera orientation
measurements, or automatic calibration samples. The ordinary verbose trace
cadence may omit eligible reads. Compare session and epoch and inspect the
retained gameplay evidence before using a pair of samples as a controlled
movement interval. Do not infer constant camera orientation merely because
the right stick is neutral (automatic camera motion is possible).


### Extract candidate movement intervals

For a retained single-area native verbose trace, run the read-only extractor:

```shell
python -m ps2_autopilot.spatial_calibration_extract runtime/verbose.jsonl --game-id YOUR_GAME_ID --game-crc YOUR_CRC --area geyser_rock --camera-context YOUR_CAPTURE_LABEL
```

Use actual game identity values from the trace. The output is a
`spatial-movement-candidates-v1` report, **not** a reviewed calibration capture.
Candidates require consecutive valid log rows, matching controller session/epoch
and exact left-stick input, neutral right stick, no held buttons, fresh
schema-verified PINE samples with explicit ground contact, and on-foot gameplay.
Intervals are nonoverlapping, 0.1–2 seconds, with bounded poll duration and
displacement. Broken log lines and invalid observations break continuity.
The report includes source line numbers, decision IDs, poll bounds and
rejection counts. The displacement and timing limits are conservative initial
filters, not measured game-specific performance limits.

The native contact probe must supply trusted grounded evidence; the ordinary
position/count schema alone is insufficient. The existing verbose cadence may
omit eligible polls, so an empty report is a useful diagnostic, not evidence
that movement failed. Inspect retained video, controller ownership, camera
orientation and intervening gameplay independently. Select distinct reviewed
intervals for training and held-out validation using the capture format above.
No automatic review approval, controller output, or calibration promotion occurs.


### Experimental movement-frame orientation tracking

The reusable `MovementOrientationTracker` in `spatial_orientation.py` estimates
a rotation relative to a reviewed fixed-camera movement calibration. It is
not a camera-yaw reader. A recent window must contain at least two independent
movement directions consistent with a common rotation and the reference speed.
An inconsistent observation, stale estimate, changed scope/continuity token,
overlap or gap with insufficient fresh evidence cannot authorize a suggestion.
The default window is four seconds and estimates expire one second after the
last supporting interval. These are initial offline test limits, not native
Jak performance measurements.

Use only reviewed, unobstructed grounded movement intervals with the same
build, area and controller context. Callers must reset on lost telemetry,
hazards, camera-context transitions or other input owners. A new orientation
requires fresh corroborating samples; neutral right-stick input alone is not
camera evidence. The tracker is a library component, not yet called by the
production profile. Native replay and calibration are prerequisites to any
live shadow-mode integration or controller authority.


### Offline waypoint steering replay

Use the reviewed reference capture described above and an independent native
movement capture with schema `spatial-waypoint-capture-v1`, matching `game_id`,
`game_crc`, and `area`, and `independent_replay_reviewed: true` only after
reviewing the evidence. Each `intervals` entry contains monotonic
`start_at`, `end_at`, world X/Z pairs `start`, `end`, normalized two-axis
`stick`, a previously observed X/Z `waypoint` selected before the interval,
a `context` string identifying continuous movement context, and `reviewed: true`
only for a validated grounded unobstructed interval. Change the context label
across discontinuities, input-owner or camera-context changes. Retain the
original trace and video for auditing; do not use synthetic coordinates as
native evidence.

```shell
python -m ps2_autopilot.spatial_waypoint_replay_cli reference.json replay.json
```

The read-only report makes each prediction and steering recommendation from
prior orientation evidence, before updating with that interval's displacement.
It reports actual recorded-input velocity error, distance progress, endpoint
radius and advice coverage. Missing orientation or interrupted context
suppresses advice. Endpoint proximity is not dwell-confirmed arrival. Recorded
progress belongs to the recorded controller input, not to the unexecuted
suggestion. This replay neither establishes traversability nor validates
counterfactual movement; production controller authority remains unchanged.


### Bounded waypoint movement policy (library only)

`BoundedWaypointPolicy` in `spatial_waypoint_policy.py` is a pure state machine
that proposes analog commands; it does not control PCSX2. A caller must supply
an independently observed safe waypoint, fresh trusted grounded X/Z,
a consistent context token, and confirmation that the prior recommendation
owned the intervening movement. Start requires a fresh orientation estimate.
The policy reduces stick magnitude as the remaining distance decreases,
outputs neutral inside the arrival radius, and requires continuous dwell
before marking arrival. It stops on unsafe context, missing/nonmonotonic
observations, discontinuities, lost ownership, stale orientation, insufficient
progress or the fixed attempt deadline. The default limits are experimental
offline parameters, not measured native Jak behavior. Neutral commands are
recommendations, not proof that the emulator has stopped. An integration must
enforce command ownership, release inputs on every exit, reject hazards and
unvalidated edges, and verify fresh semantic sample timing. Do not interpret
shadow-policy stalls as failed real traversal or promote its outputs to
production before native validation.


### Verified traversal failure memory

The observed graph accepts explicit, independently verified traversal outcomes
for existing directed edges. One verified stall or timeout reduces equal-hop
route preference; two consecutive verified failures exclude the edge from
advisory planning. An independently verified arrival clears the streak.
Interruptions, lost orientation, lost ownership and shadow outcomes must not
be recorded as failures. Passive position observations do not clear a block.
An existing blocked connection can only be rehabilitated through separately
verified traversal, not by automatic retries. Failure streaks and the eight
most recent attempt IDs per edge persist with the graph; callers must submit
unique IDs and never replay older outcomes outside that deduplication window.
The optional graph field remains readable alongside older graph files.
The Jak profile interrupts advisory routes crossing blocked connections and
reports their count. No production caller yet records real execution outcomes;
this requires native waypoint execution and verified controller ownership.


### Supervised waypoint execution adapter (not production enabled)

`SupervisedWaypointExecution` bridges the pure waypoint policy to a traced
controller for a single independently reviewed, observed, unblocked edge.
Execution is disabled by default. The caller must be a supervised,
single-threaded lab owner, provide fresh grounded XYZ observations and
the matching command snapshot/revision from the semantic poll, select an
actually observed destination (not a cell center), and use a context manager
or finally block. Start requires known neutral commands and a current
orientation estimate. The adapter rejects off-edge motion, excessive vertical
drift, stale/duplicate observations and competing controller calls (including
identical stick writes). On an owned terminal or error exit it requests a full
controller reset; a failed reset is surfaced as an exception and failed release
status. If another owner has issued commands, it stops without overwriting
them; the enclosing lab must resolve ownership and ensure neutralization.
There is no asynchronous watchdog or hardware-exclusive lease here.

The attempt report deliberately sets `execution_verified: false` even for an
apparent arrival. No graph outcome is recorded automatically; inspect actual
controller and emulator evidence, continuous movement, contact and successful
release before independently accepting an outcome. The adapter is tested with
fake controllers, not wired into the runtime or production Jak policy.
Native supervised validation and actual evidence capture remain required.


### Supervised native waypoint lab harness

`jak_waypoint_lab.read_observation` uses the existing read-only Jak contact
probe and requires exact game ID/CRC, running emulator status, verified
GOAL and contact schemas, grounded non-water contact, a known traced command
snapshot and unchanged dispatch revision, and explicit scene safety checks
before and after the read. The observation timestamp conservatively uses
the beginning of the read. Measure the probe's native latency before
dispatch: reads exceeding the adapter's default 150 ms age budget are
rejected. The existing contact probe may require expensive symbol discovery;
no native latency measurement is yet available.

`run_single_edge` is a bounded synchronous lab orchestration function, not
an unattended executable or watchdog. It requires an already configured
opt-in execution adapter, a fresh corroborated orientation estimate in the
same context, a reviewed observed edge and destination, an observation
callback and exclusive supervised dispatch. It attempts at most one edge
(default eight seconds/100 samples), records observations and decisions,
and closes the adapter even on exceptions. It does not launch PCSX2,
load a savestate, write graph outcomes or enable production authority.
A blocked external call can delay cleanup; the lab operator must have an
independent emergency stop and keep competing input sources disabled.
Native validation requires real PCSX2/PINE and virtual gamepad, a reviewed
flat scene, measured contact-read latency, and retained video/command evidence.
Fake-clock/controller tests do not establish native arrival.


### Warm contact sampling and timing evidence

The contact CLI now reuses a resolver session across samples. Each sample
revalidates the cached GOAL anchor and symbol names, refreshes live symbol
values, checks identity/status before and after reading, verifies contact
ancestry and requires matching semantic/contact root pointers and stable
symbol slots. A failed read discards the resolver cache. This avoids repeated
full symbol discovery while not reusing old target/game-info values.
`pine_contact_cache_warm` and `pine_contact_read_ms` distinguish cold and
warm read costs. These are actual measured read durations on the executing
host, not a guarantee of meeting the 150 ms lab budget.

Use `jak_waypoint_lab.make_observer` for a supervised single-context sampler.
Warm and time the contact probe before attempting movement; stop on any
rejected observation during execution. The existing one-shot sample function
remains available. No runtime policy changes or native measurements are
claimed by the implementation; multi-read PINE snapshots are not atomic.


### Production live semantic pointer refresh

The automatic Jak PINE bridge now uses `live_snapshot` for each scheduled
successful poll. Discovered symbol addresses are reused only after checking
their anchor and names; live target/game-info/type slots are reread, and
changed slots or target root during decoding invalidate the sample. Failed
schema reads discard the resolver and respect the existing discovery retry
interval. Transport failures clear previously published fields and force fresh
discovery on reconnect. Paused/shutdown emulator state or configured identity
mismatch suppresses automatic schema decoding. Automatic symbol discovery
cannot unlock manually configured memory fields without their own identity gate.

The existing outer PINE polling and identity refresh cadences remain in place;
cached polls retain their original sample timestamp. This is not an atomic
emulator snapshot, a native latency measurement, or newly verified ground
contact. Production navigation authority is unchanged.


### Supervised orientation refresh

`jak_orientation_lab.review_orientation_interval` connects real observation
pairs to the movement orientation tracker between supervised attempts.
Take both observations during one unchanged nonzero stick command, with no
held buttons or right-stick input. The operator must independently confirm
unobstructed grounded movement, continuous camera context and exclusive
controller ownership; the endpoint snapshots and command revision are
necessary but not sufficient proof. Retain the complete native trace/video.
The adapter checks read time bounds, fresh end observation, scope, matching
commands/revision and bounded horizontal/vertical displacement. It estimates
duration from the midpoint of the conservative interval bounds, and timestamps
the resulting estimate at the earliest possible end time. Two independent
consistent movement directions are required by the orientation tracker.
Rejected intervals invalidate the previous estimate; active waypoint attempts
cannot be recalibrated through this helper. The function sends no commands,
does not claim measured camera yaw and never enables production movement.
Native validation and a supervised source of reviewed movement intervals remain
required. Do not relabel a synthetic interval as native evidence.
