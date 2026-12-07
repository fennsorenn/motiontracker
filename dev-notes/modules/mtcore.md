# mtcore (implemented)

Location: `core/` (uv project, Python package `mtcore`). Shared code moved out of the M3 spike (`modules/mhr-vrm-spike.md`) for M1 and later stages; consumers: the spike, `train/` (`modules/train.md`) and the live runtime `service/` (`modules/service.md`). Usage: `core/README.md`.

## Using it
- Consumers add it as an editable path dependency: `mtcore = { path = "../core", editable = true }`.
- Consumers choose their own torch build (CPU in the spike, CUDA in `train/`). Core's own CPU torch is a dev-only dependency for its tests.
- The base install depends on numpy only. pymomentum (imported by `mhr` and `cmu_fit`) is the optional extra `mtcore[mhr]`, installed by `train/` and the M3 spike; `service/` installs mtcore without it and uses only the numpy-only modules (`features`, `lifter_pose`, `convert`, `vrm`, `paths`, `face_filter`, `facepose`, `merged`). `merged` imports onnxruntime when used (provided by `service/`); nothing else needs it.
- Data paths come from `paths.py`; `MT_DATA` overrides the gitignored `data/`.

## Modules
| Module | Role |
|---|---|
| `paths.py` | Repo and data locations. |
| `mhr.py` | Loads the MHR rig via pymomentum **without blendshapes** (`MHR.from_files` segfaults with them, pymomentum 0.1.114 CPU), FK (`skeleton_state`, `positions`), `[Limits]` parser (`limits`), `FLEX_T` (flexible-translation parameters, kept at zero). |
| `convert.py` | MHR skeleton state → VRM 1.0 normalized local rotations (`MhrToVrm`), VRM FK, quaternion helpers. `REST_ALIGNED` (torso + shoulders) map rest-to-rest, other bones use direction matching. Method: `modules/mhr-vrm-spike.md` (Conversion). `globals`/`locals` batched over all bones (2026-11-14, bit-identical to the per-bone version; runtime model cost 8.0 → 2.4 ms/frame). |
| `vrm.py` | Minimal VRM 0.x/1.0 humanoid reader (0.x turned to face +Z). `load_vrm_mesh(path, skip=("Hair",))` (WIP, `relational-retarget`): rest-pose skinned vertices (world metres, same +Z facing as `load_vrm`) and the humanoid bone per vertex (strongest joint, or its nearest humanoid ancestor); meshes/joints named "Hair" skipped since the human mesh has none. |
| `cmu.py` | CMU ASF/AMC reader + FK (cm), with optional per-frame rotations. |
| `cmu_fit.py` | CMU clip → MHR (pymomentum sequence IK). See below. |
| `landmarks.py` | `LandmarkModel`: MediaPipe's 33 pose landmarks from an MHR pose. See below. |
| `features.py` | M1 model input (moved from `mttrain.features`, 2026-11-12), numpy only. See below. |
| `lifter_pose.py` | M1 lifter output → MHR globals → VRM locals, numpy only. See below. |
| `face_filter.py` | Causal blendshape post-processing (eye correction, glide), plain Python. See below. |
| `facepose.py` | Head pose from Holistic's face mesh: weighted similarity fit of MediaPipe's canonical face model (33 Procrustes points); metadata read from the cached Face Landmarker bundle with a minimal protobuf wire decoder; numpy only. Used by the merger (`modules/merger.md`). |
| `merged.py` | Live merger runner `LiveMerged` (2026-11-14, branch `feature/merger-runtime`); optional live retargeting (2026-11-17). See below. |
| `relretarget.py` | Relational retargeting: prototype (2026-11-14, branch `feature/relational-retarget`; not a decision) plus the live path `LiveRetarget` used by `merged` (implemented, merged into `dev` 2026-11-17, off by default). See below. |
| `screen_refine.py` | Screen refinement `ScreenRefine` (implemented 2026-12-05, branch `feature/screen-refine`, off by default, not released): arms and hands turned onto the on-screen landmarks after a tracker's pose, numpy only. Used through `merged.LiveOutput` and, for the M1 lifter, by `mtservice.lifter.LiveLifter` directly. Details: `modules/screen-refine.md`. |

## convert (forearm twist)
`MhrToVrm` general method: `modules/mhr-vrm-spike.md` (Conversion). Forearm twist, fixed 2026-11-16 (commit 43347af, release v0.1.1):
- `self.forearm[<side>LowerArm]` = (lowarm, wrist_twist, forearm axis in lowarm's local frame, inverse rest relation). MHR's `{l,r}_wrist_twist` rest frame differs from `{l,r}_lowarm`'s by ~114 deg about the forearm; the twist part of wrist_twist relative to lowarm is taken after removing that rest relation, so only the change since rest goes onto VRM `lowerArm`.
- Wrist-roll rule (`self.wrist_roll`, applied in `_globals`; owner decision 2026-11-16, `PLAN.md` §3.10): a wrist can't roll. After the mapping, any twist about the forearm left in the VRM hand's rotation relative to `lowerArm` moves onto `lowerArm` (axis: the VRM rest forearm direction, normalized space). Hand world rotation is unchanged; the hand's local rotation keeps only swing. Spreading roll onto the upper arm is the renderer's job (vspark: frontend forearm twist bones, `forceTwistBone`), not the converter's.
- Before the fix (since the first conversion code, 2026-11-01: `m1-v10` and every runtime output up to v0.1.0) the converter took the twist of the full relative rotation, so `lowerArm` carried ~130 deg of twist at rest and the hand undid it: hand world rotation right, forearm wrung one way at the elbow and back at the wrist (seen in vspark 2026-11-15). Eval numbers on VRM local rotations of lowerArm/hand from before 2026-11-16 include this offset; bone-direction metrics and hand world rotations are unaffected.
- Measured on session 2026-11-12T21-40-58 (`mg3`): hand twist about the forearm ~±130 → under 6 deg; lowerArm carries the real roll (median near 0, tails ~±18 deg). Not fixed: p99 frame-to-frame twist jump ~15 deg at 10 FPS (model noise).
- The `m1-v10` parity reference used by `service/tests/test_lifter.py` (`data/m1/runs/m1-v10/2026-11-01T15-29-11-session.poses.jsonl`, local, gitignored) was regenerated with the fixed converter; the old one is kept as `...poses.pre-twist-fix.jsonl`.

## cmu_fit
- `fit(subject, clip, ...)`: spike-style single-clip fit (shared scales + per-frame pose), default `PAIRS`.
- `fit_subject_scales(ch, subject, clips, ...)`: one set of performer scales per CMU subject from frames sampled across its clips.
- `fit_clip(ch, subject, clip, scales, ...)`: per-frame pose for one clip with fixed subject scales, solved in chunks.
- `PAIRS_M1` (default for the M1 functions): `PAIRS` with loosened spine/neck weights (`LOOSE_SPINE`; spike finding: spine scales leaned on their limits) plus thumb pairs (constrain hand roll, hence forearm twist).
- Head orientation constraint from CMU's head bone (`HEAD_WEIGHT`): positions alone leave head orientation free. Without it the first M1 model never moved the head.
- Neck/head split (2026-11-08, fits `fits-v3`):
  - `head_offset`: per-subject CMU head calibration offset (mean thorax-to-head rotation), removed from the head target.
  - `head_post`: `fit_subject_scales(..., head_post=True)` returns `(scales, post)`; `post` makes the subject's mean head pose relative to `c_spine3` equal MHR's neutral.
  - `NECK_PRIOR = 0.1`: Motion prior on the neck/head parameters in `fit_clip`.
  - Effect: head joint at its limits in 1-4% of target frames (was 23-77%). `mttrain.prep_fits` stores both per subject (`modules/train.md`).

## landmarks
`LandmarkModel` computes MediaPipe's 33 pose landmarks from MHR joints (shoulders, elbows, wrists, hand points, hips, ...) and from mesh vertices (face points, etc.) that are carried rigidly with their joint, so no full mesh skinning is needed per frame. MediaPipe's systematic placement differences from MHR anatomy are not modelled here; that is `mttrain.mpstyle` (`modules/train.md`).

## features
Shared by training (`mttrain.dataset`, `model`, `infer`, mirrored by `gpugen/features.py`), export and the live runtime, so they cannot diverge.
- Batch path: `causal_scale` (shoulder-width scale over `SCALE_WINDOW`, `DEFAULT_SCALE` before any pose), `frame_features` / `scaled_features` (`FRAME_DIM` per frame; `head3d=False` masks the 3D head points), `history_indices` (samples at `OFFSETS` 0-1.6 s back), `model_input`.
- `StreamFeatures(head3d, offsets=OFFSETS)`: one frame at a time (`push(t, world, image, vis, present)` → model input for that frame), identical to the batch path (`tests/test_features.py`). Picks history by age (latest frame at or before each offset), so it works at any frame rate and gets each frame's actual age as input. `offsets` is per instance (2026-11-23) so `merged`'s history shift can move them; the kept history is `max(offsets) + KEEP_EXTRA` (`KEEP_EXTRA = 0.05` s, half a 10 FPS step) so the shift can switch live without gaps.
- Changing anything here changes the model input: retrain, re-export, and keep `gpugen/features.py` in sync.

## lifter_pose
`LifterPose(out_joints, out_parent_idx, joint_names, parents, rest_state, vrm_rest_positions, bones=None)` chains the lifter's rest-relative rotations (camera axes, `R0` → MHR world) into MHR world rotations (unpredicted joints keep their rest pose relative to the parent) and converts them with `MhrToVrm` (`mhr_globals`, `vrm`).
- Needs only a small MHR table (`table()` / `from_table()`: joint names, parents, rest state), so no pymomentum or MHR assets. `mttrain.export` writes the table into the live bundle.
- `bones=`: compute only the MHR joints those VRM bones need (plus forearm twist joints); live use computes 18 of 127 joints, ~1 ms/frame instead of ~3 ms. `set_avatar` swaps the avatar rest pose.
- Optional `fingers` table `{params, joints, map}` (2026-11-14, merger runtime): MHR finger joints are driven linearly by the finger parameters as joint Euler angles, local = rest local × Rz Ry Rx (matches pymomentum within 1.6e-6); `vrm(rot, fingers=q)`. Exported by `mttrain.merger.export`.
- Also `quat_to_mat`, `mat_to_quat` (xyzw); `mttrain.skeleton` re-exports `quat_to_mat`. `mat_to_quat` uses Shepperd's method since 2026-11-14: the old version took the x/y/z signs from off-diagonal differences, wrong near 180 deg (a finger bone flipped 144 deg for one frame); a latent bug that rarely affected the lifter path too.
- Used by `mttrain.infer.Runner` (same output as before within ~0.01 deg, float32 vs float64 rest data) and `mtservice.lifter.LiveLifter`.

## merged (live merger runner)
`LiveMerged(bundle)` runs the merger bundle from `mttrain.merger.export` (`modules/merger.md`) per detector frame, numpy + onnxruntime (imported on use). Used by `service/` as its default model (`modules/service.md`). Status: built and parity-checked 2026-11-14, owner's live test pending, branch `feature/merger-runtime`.
- Chain: body model (`body.onnx`, `m1-v14`, `StreamFeatures` input) → 23 joint rotations, log scales, hip position (camera frame, m), up; pair hand model (`hands.onnx`, `p3`; per-frame hand features cached; numpy port of `hands.model2.frame_features` / `evaluate2.LearnedPair`); face-mesh head pose (`facepose`, `CanonicalFace.from_arrays` from the bundle); base combination (numpy port of `mttrain.merger.batch.combine`); merger (`merger.onnx`, `mg3`) over offsets (0, 1, 2, 4, 8) steps → global, finger and root/up residuals (port of `apply_root`); VRM via `LifterPose` with the fingers table.
- `step(t, obs)` → `(bones, conf, present, root, up)`; `self.last` keeps the frame's internals for checks.
- **History by age** (2026-11-23, commit 7941a68, released v0.4.0): the hand model's history (8 steps) and the merger's offsets were picked by frame count; now by age, so the runtime can run at any `--fps`. `TRAIN_DT = 0.1` (both were trained at 10 FPS), `HISTORY_TOL = 0.02`; `pick_history(times, t, ages)` returns the latest frame at or before each age, `prune_history(...)` drops what no age can reach. Output at 10 FPS is bit-identical to before (checked on two rendered sequences). The body model already picked by age (`features`).
- **History shift** (2026-11-23, commit 247f222, experiment, `PLAN.md` §7.7): `history_shift` attribute, one of `HISTORY_SHIFTS` (`"none"` default, `"every"`, `"alternate"`); `shifted_ages(ages, mode)`: `every` moves every step but the newest half a step (`SHIFT` = 0.05 s) older, `alternate` only the odd-indexed steps. Applied to the body (`StreamFeatures.offsets`), hand and merger histories. Purpose: at 20 FPS neighbouring outputs share no history frames and alternate; shifting makes them overlap. Histories keep `SHIFT` extra (prune adds it) so the mode can change live. Tests: `core/tests/test_history.py`.
- **Retargeting** (2026-11-17, branch `feature/runtime-retarget`, merged into `dev`): loads `retarget.npz` from the bundle when present (MHR mean body: rest vertices + VRM body-part labels, written by `mttrain.retarget_asset`, `modules/train.md`).
  - `set_avatar_vrm(path)`: avatar rest pose from the VRM, and always builds a `relretarget.LiveRetarget` to it (`vrm.load_vrm_mesh`) when the bundle has the mesh. Failures (incl. "the model bundle has no retarget.npz") leave `retarget = None` and the message in `retarget_error`.
  - `set_avatar(rest_positions | None)`: rest pose only, no mesh, so it clears the retargeting.
  - `retarget_on` (default False): the retargeting replaces the copy's arm chains in `step` only while on. `retarget_active` (property) = on and set up.
  - Used by `service` (`modules/service.md`, Live retargeting).
- Changes to the training-side chain (`mttrain.merger`, `mttrain.hands`) must be mirrored here; the export's `--check` catches drift.

- **Screen refinement** (2026-12-05, branch `feature/screen-refine`, off by default, not released): on `LiveOutput` (the shared output class `LiveMerged`, `joint_live.LiveJoint` and `algo.live.LiveAlgo` subclass; `modules/service.md`, Tracker switch): `refine_on`, `refine_fx`, `screen_refine(t, obs, L, fingers, root)`, `refine_reset()`, class flag `refines` (True for `LiveMerged` and `LiveJoint`). `LiveMerged.step` calls it before `emit`, so it runs before the VRM conversion and retargeting; hip position and up are unchanged; `last["L"]` keeps the unrefined rotations. The M1 lifter is not a `LiveOutput`: `mtservice.lifter.LiveLifter` carries its own `refines` / `refine_on` / `refine_fx` and builds `ScreenRefine(..., tips=False)` (commit 6c2ab2f). `modules/screen-refine.md`.

## relretarget (prototype; live path implemented, off by default)
Relation-preserving retargeting onto a VRM avatar ("option A", `dev-notes/ARCHITECTURE.md` retargeting section), numpy-only. Prototype built 2026-11-14 (commit c5d7b7d, branch `feature/relational-retarget`); live path merged into `dev` 2026-11-17 (branch `feature/runtime-retarget`). Not adopted: off by default in the runtime, the owner's live on/off comparison is pending.
- **Live path** (used by `merged.LiveMerged`, `modules/service.md` Live retargeting):
  - `MhrBody`: the human side from MHR's mean body (`retarget.npz`: rest vertices + VRM bone labels, from `mttrain.retarget_asset`) and the bundle's skeleton table, no pymomentum. Matrix FK on the needed bones only; anchor frames from `MhrToVrm.globals` as for the prototype (see below).
  - `ProfileSet`: several anchors' `Profile`s evaluated at once (vectorised radius lookup over all anchors per frame).
  - `LiveRetarget(skeleton, verts, labels, rest, avatar_verts, avatar_labels, conv, anchors=ANCHORS, tips=False, rounds=6)`: one avatar; `__call__(G, local)` takes MHR world rotations and the copy's VRM locals and returns the locals with the arm chains (upper arm, lower arm, hand) replaced. Anchors not in `conv.bones` are dropped (e.g. legs off).
  - Cost: ~5 ms/frame on one core; setup ~165-265 ms per avatar.
  - Result on renders with Fenn_2 (reason it is off by default): separated hands 2-3 cm better, touching hands worse (the tracked pose's gap on MHR's mean body is carried over), hand-to-face unchanged (tracking error).
- **Anchors**: torso bones (hips..head) and the other arm's upper/lower arm. Each has a frame, a bone axis (in frame coordinates) and a `Profile`: surface radius per position along the axis and direction (90th percentile of skinned vertices, kernel-interpolated). Human profiles from the MHR identity mesh, avatar profiles from `vrm.load_vrm_mesh`.
- **Source frames must match rotation copy**: human anchor frames are `MhrToVrm.globals` times the avatar's rest frame, i.e. exactly what rotation copy gives the avatar. Independent anatomical frames from each body's rest geometry failed, because the converter's per-bone rest alignment and forearm twist differ between bodies.
- **Hand points**: palm centre (plus index/middle/thumb distal joints with `--tips`).
- **Relations**: per anchor (u along the axis, direction, signed gap to the surface, absolute) and hand-hand vectors in the upperChest frame. Weights `(1 - s/falloff)^2 / (s + 2 cm)^2`; falloff 30 cm (body), 60 cm (hand-hand); rotation-copy fallback weighted like an anchor at 25 cm. All hand-tuned.
- **Solve**: two-bone arm IK keeping the copy's elbow plane and the hand's global rotation, 6 rounds; relations to moving targets (other hand, other arm) take half steps (full steps oscillated).
- **Demo**: `uv run python -m mttrain.retarget_demo <render dir> --out-dir <dir> [--avatar AvatarSample_F] [--tips]` (in `train/`): true MHR pose and identity mesh from `seq.npz` -> `relational.poses.jsonl`; prints per segment palm-palm distance, signed left-right separation, palm gap to head surface and closest hand-hand pair for true body / rotation copy / relational. Results are in the ARCHITECTURE retargeting section; videos (gitignored) in `data/videos/retarget-*`.
- **Open**: weights hand-tuned; only arms move (no torso lean when out of reach); legs not anchors (the ground truth has no legs); the demo's source body is the true identity, the live path uses MHR's mean body (an estimated body would avoid carrying over the mean body's contact gaps); whether it stays on by default after the owner's live comparison; whether it stays in `mtcore` if adopted (vs "option B", retargeting inside the merger, `modules/merger.md`).

## face_filter
Algorithmic, causal post-processing of MediaPipe's ARKit blendshapes (owner decision 2026-11-14, `PLAN.md` §3.11/§7.5; learned face head in reserve). Used by `mtservice.face` (live) and `mtservice.faceproc` (offline), `modules/service.md`.
- `EyeFilter`, per eye:
  - Open-eye blink level fitted online as a linear function of that eye's `eyeLookDown` (exponential forgetting, tau 60 s; prior a=0.18, k=0.4); frames above fit + 0.12 are treated as blinks and excluded from the fit.
  - Blink as an event (fix f9dce9a: MediaPipe at ~10 Hz catches blinks part-way and unevenly): the excursion above the fitted open level is measured against the open-eye noise (residual sd, tracked online, prior 0.06). Below 2 sd (`BLINK_DEADZONE_SD`) the eye reads open; it reaches fully closed at 3.5 sd (`BLINK_EVENT_SD`), smoothstep in between.
  - Both eyes blink from their mean excursion (noise sd / sqrt 2), unless it is a wink: one eye closed while the other stays below 0.5 sd (`BLINK_WINK_SD`) above its open level.
  - Squint rescaled above a resting baseline that follows drops fast (1 s) and rises slowly (20 s).
  - Squint left/right linked to their mean when they differ by < 0.15, independent above 0.35 (`LINK_START`/`LINK_FULL`; blink no longer uses this linking).
- Glide: smoothing-free upsampling like the harness's bone glide (`mteval.upsample`): linear from the shown value to the new one, finishing one tick before the next detector frame is expected (mean of the last 10 intervals).
- Effect on the recorded sessions (before the f9dce9a blink fix): resting blink 0.27-0.34 → 0.02-0.06, squint 0.39-0.40 → 0.12-0.13, left/right difference 0. After the fix, blinks reaching >= 0.9 closed: seated 28 of 41 events, hands 35 of 55 (before: 0); rest stays at 0. Seated blink rate ~37/min, possibly some false blinks (to watch live).
- Status: merged into `dev` (2026-11-14), used live via `mtservice` (`modules/service.md`).
- Tests live with the consumer: `service/tests/test_face.py`.

## Tests
`core/tests/` (`uv run pytest`): streaming vs batch features, conversion round trip (direction match for non-`REST_ALIGNED` bones; MHR rest → identity locals and torso following MHR world rotation for `REST_ALIGNED`; arm world rotations equal to all-direction matching; `test_forearm_carries_the_roll_and_the_wrist_only_bends`: hand keeps < 0.5 deg twist about the forearm in rest and random poses, a pure 40 deg forearm twist turns lowerArm 40 deg, fails on the pre-2026-11-16 code), CMU fit, landmarks, quaternions (incl. `mat_to_quat` near 180 deg). `LiveMerged` is tested from `service/tests/test_merged.py`. Tests skip when `data/mhr`, `data/cmu` or the avatar files are missing.

## Extending
- New reusable code that more than one project (spike, `train/`, later the service) needs goes here, not into a consumer.
- Keep torch out of the runtime dependencies; consumers pin their own build.
- Anything the live runtime needs must stay numpy-only and must not import `mhr` / pymomentum at module level; pymomentum-dependent code goes behind the `mhr` extra.
