# screen-refine (`mtcore.screen_refine`: implemented 2026-12-05, merged into `dev` and `main` 2026-12-07, released v0.6.0 2026-12-07, off by default, owner's live test pending)

Location: `core/src/mtcore/screen_refine.py` (numpy only), wired into `core/src/mtcore/merged.py` and `service/src/mtservice/cli.py`, also into `service/src/mtservice/lifter.py` for the M1 lifter. Branch `feature/screen-refine` (off `dev`), commits 93043a8 and 6c2ab2f (M1 lifter); merged into `dev` and `main` 2026-12-07 and released as v0.6.0 before the owner's live test (owner decision; `modules/service.md`, Releases). Decisions: `PLAN.md` §7.8.

What it is: an optional step after a tracker's pose. The learned trackers' arms and hands do not land exactly on MediaPipe's on-screen landmarks (crossed or overlapping hands in contact poses). The step keeps the tracker's pose and, per frame, turns each arm chain (upper arm, forearm, wrist) so that elbows, wrists and hand points project onto the landmarks, while each point keeps the depth the tracker gave it and the correction stays small.

Origin: the prototype with the pose-wrist anchor, written up on branch `feature/camera-range` in `dev-notes/modules/joint.md`, "Screen refinement prototype" (not on this branch). Owner decision 2026-12-05: this version as a runtime option in vspark.

## Which trackers
Owner decision 2026-12-05: an optional step for every tracker that does not fit the screen itself (see Decision status).
- Applied after `mg3` (`LiveMerged`) and the joint models `s2h`, `nz2b` (`LiveJoint`): class flag `refines = True`.
- Applied after the M1 lifter `m1` (`mtservice.lifter.LiveLifter`, `cli.LifterModel`; commit 6c2ab2f), with two differences:
  - It has no hip position, so the camera placement comes from the shoulder landmarks alone. A frame with a shoulder not seen is left unrefined (`camera_root` returns None, `ScreenRefine.__call__` returns the pose unchanged).
  - Its fingers are solved separately (`service/src/mtservice/hands.py`), so it uses `ScreenRefine(..., tips=False)`: elbows, wrists and knuckles are fitted, not the fingertips.
- Not the deterministic tracker `algo` (it fits the screen itself): the `refine` event reports `active: false`, reason "not used by this tracker".
- Trackers: `modules/service.md` (Tracker switch), `modules/joint.md` (Live runtime), `modules/mtcore.md` (merged).

## Structure
`ScreenRefine(table, fx=None, anchor=True, root_from_shoulders=True, tips=True)`; `table` is the bundle's MHR skeleton table (`LiveOutput.skeleton`). Per frame `__call__(t, obs, L, q, root)` -> refined local rotations (`L`: the tracker's rest-relative local rotations (NJ, 3, 3); `q`: finger parameters or None; `root`: hip position, camera frame, or None for a tracker without one; `tips=False`: the fingertips are not fitted). `reset()` clears the anchor and camera-distance state. `info` keeps per side the screen error before / after (metres) for checks.

Frames and units as the models: camera axes x right, y down, z forward, metres; on-screen points centred on the picture, in image widths (x and y, aspect 4:3); `fx` in image widths.

Steps per frame:
1. `targets(t, obs)`: the landmarks to fit, per side 10 points: elbow and wrist from the pose model; when the hand is detected, wrist, 3 knuckles (hand landmarks 5, 9, 17) and 5 fingertips (4, 8, 12, 16, 20) from the hand model (the hand's wrist replaces the pose wrist). Pose landmarks count as seen when inside the picture with visibility above 0.5. No usable target on either side: the frame is returned unchanged.
2. `WristAnchor` (one per hand, causal): when one hand hides the other, the hand model's wrist and knuckles for the hidden hand jump from frame to frame while its fingertips and the pose model's wrist stay steady. The offset of the hand's wrist / knuckles from the pose wrist is low-passed with a cutoff that rises with the arm's speed (the larger of pose-wrist speed and mean fingertip speed, smoothed); the fit target is the pose wrist plus that offset. In motion the cutoff opens and the target is the hand model's own point. Fingertip targets are not anchored. Reset when the hand or the pose is missing.
3. `camera_root(...)`: the hip position that puts the tracker's shoulders on the shoulder landmarks at the given focal length (least squares over both shoulders), because the released trackers do not know the camera. The distance is low-passed; the sideways position follows from it. Falls back to the tracker's own hip position when a shoulder is not seen or the solve is not usable (distance under 0.15 m); when the tracker has none (`root` None, the M1 lifter) it returns None and the frame is returned unchanged.
4. `solve(L, hp, root, tg)`: per side one independent fit with 9 parameters (rotation increments of upper arm, forearm, wrist). Residuals: screen error converted to metres at the tracker's depth; depth change of each point against the tracker's pose; damping on the total correction. Gauss-Newton with analytic Jacobians, 4 iterations starting from the tracker's pose; every frame is fitted on its own (no state carried in the fit). Fingers are not changed: the hand points move rigidly with the wrist.

`hand_points(q)`: the fitted hand points' offsets from the wrist, from the finger parameters via the bundle's skeleton table (`fingers` map; no pymomentum). Equal to training's (`mttrain.skeleton.fk`, `HandPoints`) to 1e-7 m.

## Constants (`screen_refine.py`)
| Name | Value | Meaning |
|---|---|---|
| `DEFAULT_FX` | 1.0 | Focal length in image widths (about 53 deg horizontal) when none is given. Hand-picked. |
| `W_ELBOW` | 0.5 | Weight of the elbow (screen and depth) against the other points (1). |
| `W_DEPTH` | 1.0 | Weight of each point's depth change against screen error. |
| `DAMP` | 0.02 | m per rad of correction. |
| `ITERS`, `LM` | 4, 1e-6 | Gauss-Newton iterations; diagonal added to the normal equations. |
| `FMIN`, `BETA`, `DEAD` | 0.3 Hz, 0.03 Hz per px/s, 15 px/s (at 640 px wide) | Anchor: cutoff = `FMIN + BETA * max(0, speed - DEAD)`. Fitted by hand on one 10 fps recording. |
| `Z_SMOOTH` | 0.5 Hz | Low-pass of the camera distance solved from the shoulders. |

## Wiring
- `mtcore.merged.LiveOutput`: `refine_on` (default False), `refine_fx` (property; None = `DEFAULT_FX`; changing it updates a built refiner), `screen_refine(t, obs, L, fingers, root)` (returns `L` unchanged while off; builds the `ScreenRefine` on first use), `refine_reset()`, class flag `refines` (False on `LiveOutput`, True on `LiveMerged` and `LiveJoint`).
- Called in `LiveMerged.step` and `LiveJoint.step` just before `emit`, so VRM conversion and retargeting (`relretarget`) run after it. Only the arm bones change. The hip position and up direction sent are unchanged (the re-solved camera placement is used for the fit only). The joint model's feedback uses its own unrefined output. `LiveMerged.last["L"]` keeps the unrefined rotations for checks.
- `mtservice.lifter.LiveLifter` (M1 lifter, not a `LiveOutput`): its own `refines` (True when the bundle's joints include both sides' upper arm, forearm and wrist), `refine_on` (default False), `refine_fx`; builds `ScreenRefine(skeleton, fx, tips=False)` on first use and calls it with no finger parameters and no hip position on the rotations before the VRM conversion, only on frames with a person; `reset()` resets it. `cli.LifterModel` passes the three attributes through; `cli.py` finds the option by `hasattr(model, "refine_on")`.
- Service (`modules/service.md`, Screen refinement): `--screen-refine`, `--refine-fx FX`; stdin `{"cmd": "refine", "enabled": bool, "fx": number | null}` (`fx` 0.2..10, null = default); event `{"event": "refine", "enabled", "active", "fx", "reason"}` after `ready`, after each `refine` command and each tracker switch. The setting carries over tracker switches.
- vspark (repo vspark, branch `feature/learned-screen-refine`, commits 1aa4001d and 4cfbd9cf, merged into vspark `dev` 24c4647e): behavior config `screenRefine`, checkbox "Match arms and hands to the camera image" (row "Screen fit"), and `refineFx`, number input "Focal length"; both sent with the stdin `refine` command. vspark pins runtime v0.6.0 since that branch; with v0.5.0 and older the checkbox shows "Not available in this runtime version" (no `refine` event).

## Trying it without a release
- Run the service from this branch with the bundles (`MT_DATA` pointing at the main checkout's `data/`) and `--screen-refine`; or
- point vspark at the checkout (`VSPARK_MOTIONTRACKER_PATH` or `config.json` `learnedTracker.runtimePath`) on vspark's branch `feature/learned-screen-refine`.

## Checks (2026-12-05)
One recording: hands-v1 (session 2026-11-12T21-56-29, 0:48-1:18, 10 fps), released bundles, MHR mean body. Numbers are before -> after the refinement. "Screen error": distance of the arm points from their landmarks, in cm at the tracker's depth.

- Solver against the prototype's inputs (control `nz4-cam` step 3000, fx 2.2 set, the prototype's offsets): 4.98 -> 1.46 cm, converged after 3 iterations (the prototype's optimiser with the same objective: 1.37 cm on its weighted measure).
- Per tracker:

| Tracker, fx | Screen error, steeple | Steeple wrists apart | Other |
|---|---|---|---|
| `nz2b`, 2.2 | 8.39 -> 1.93 cm | 19.8 -> 28.0 cm | all frames 6.94 -> 1.76 cm; prayer 2.72 -> 1.12 cm; steeple index fingertips apart 5.9 -> 2.2 cm |
| `nz2b`, 1.0 (default) | 6.19 -> 1.45 cm | 19.8 -> 26.4 cm | |
| `nz2b`, 0.65 | 4.30 -> 1.52 cm | -> 24.8 cm | |
| `s2h`, 2.2 | 8.67 -> 1.86 cm | 19.8 -> 27.6 cm | |
| `mg3`, 2.2 | 6.92 -> 1.84 cm | 21.9 -> 26.9 cm | prayer wrists apart 12.7 -> 6.1 cm |

  Reference for the steeple: the deterministic tracker on the truth-labelled twin has the wrists 26.0 cm apart. The result changes little with the focal length (wrists 24.8 / 26.4 / 28.0 cm at fx 0.65 / 1.0 / 2.2).
- M1 lifter `m1` (default fx 1.0), screen error of the fitted points (elbows, wrists, knuckles): all frames 5.62 -> 1.33 cm, prayer 3.77 -> 1.29 cm, steeple 5.58 -> 1.45 cm.
- With avatar retargeting on (`mg3`, a VRM avatar): the refinement runs and the bones are finite (arm and finger bones change). No quality check of the two together.
- Anchor (`nz2b`, fx 2.2): on-screen jitter of the right (hidden) hand in the prayer, median frame-to-frame acceleration in px, wrist / knuckles / fingertips: tracker 2.3 / 4.2 / 6.4; refined without the anchor 15.0 / 12.1 / 8.0; with the anchor 5.6 / 4.6 / 4.1.
- Size of the corrections (`nz2b`, fx 2.2): median 7-20 deg per joint, 95th percentile up to 41 deg (right wrist).
- Cost: about 3 ms per frame on one core (the tracker itself: 8-9 ms for the joint models, 3 ms for `mg3`).
- Video: `data/videos/hands-v1-best/runtime-nz2b-screenfit.mp4` (data side, not committed).
- Tests: `service/tests/test_refine.py`: the fit on a made-up skeleton, unseen points, camera root, anchor, the three trackers with it on (only arm bones change), the M1 lifter with it on (`test_m1_lifter_with_refinement`), `refine_state`. Whole service suite: 31 passed, 1 skipped.

## Limits
- One recording (seated, the owner); no live test yet; no fast-motion footage.
- The camera's view cannot show depth errors: the fit holds each point's depth at the tracker's.
- No joint limits on the corrected arm rotations.
- With the mean body instead of the user's proportions the fit bends the arms to reach the landmarks.
- The anchor's constants and the default focal length are hand-picked.
- Fingertip jitter of a hidden hand is not addressed.
- Retargeting (`relretarget`) runs after it; the two run together (finite bones, see Checks), their quality together was not checked.
- The focal length is typed in, not measured: no calibration step (deferred, see Decision status).
- `m1`: fingertips are not fitted; frames with a shoulder not seen are not refined.

## Decision status (`PLAN.md` §7.8)
- `[USER]` (2026-12-05): the prototype with the pose-wrist anchor as a runtime option in vspark.
- `[USER]` (2026-12-05; was `[CLAUDE]`): an optional step for every tracker that does not fit the screen itself (now `mg3`, `s2h`, `nz2b`, `m1`); the focal length is a plain input (setting) for now; a calibration ritual comes later, only if a final model needs it. Owner's words: "Add focal length correction as optional step to all models that dont have that built in, and also make focal length just an input for now, calibration ritual can come later if we end up with a model that needs it as final one." The form above is Claude's reading of that.
- `[CLAUDE]`, not confirmed: camera placement re-solved from the shoulder landmarks; the focal length's default value 1.0; no release yet.

## Extending
- **Another tracker** (the option is meant for every tracker that does not fit the screen itself): a `LiveOutput` subclass that has MHR local rotations, finger parameters and a hip position in the camera frame sets `refines = True`, calls `self.screen_refine(t, obs, L, fingers, root)` before `emit` and `self.refine_reset()` in `reset()`. Keep any feedback or history on the unrefined output. A tracker outside `LiveOutput` follows `LiveLifter`: its own `refines` / `refine_on` / `refine_fx`, `root=None` when it has no hip position, `tips=False` when its finger pose is not known to the refiner.
- **More fitted points**: add the hand landmark to `HAND_LM` and its MHR joint to `HAND_JOINTS` (same order; the first `N_ROOT` are the anchored knuckles). Pose landmarks per chain joint are in `POSE_LM`.
- **More fitted joints** (e.g. clavicle): extend `self.fit` and the parameter count in `solve` (the Jacobian block per joint and the `moved` mask assume the three-joint chain).
- **Joint limits, the user's proportions, a calibrated focal length**: not built; see Limits. A calibrated focal length would go in through `refine_fx`.
- Changes to the objective should be re-checked against the numbers above (same recording and bundles).
