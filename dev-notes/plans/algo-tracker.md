# Plan: deterministic reference tracker (landmarks → MHR pose)

> Branch: `feature/algo-tracker` (off `feature/joint-model`) · Status: in progress (2026-11-28)

## Goal

A deterministic (non-learned) tracker from MediaPipe Holistic landmarks to the same outputs as the joint model
(MHR rest-relative global rotations in the camera frame, MHR finger parameters, pelvis position), built with
everything the learned work taught us. It is a **reference** next to the learned models, which stay (owner,
2026-11-28, after not being convinced by s2h). Not the frozen `baseline/` (vspark's solver): a new one.

Owner decisions (2026-11-28):
- Core: **fitted skeleton + filter**: per frame, a fit of an MHR skeleton with fixed bone lengths to the landmarks
  (arm IK onto the image, joint limits), then a per-joint constant-velocity Kalman filter with MediaPipe's
  confidence as measurement noise. (Rejected: per-bone directions + One Euro, the baseline's shape.)
- Scope v1: **upper body + hands + head** (spine, clavicles, arms, forearm twist, wrists, fingers, neck/head).
  Legs stay at rest; the pelvis position is estimated (screen metrics need it), up = camera up.
- **Offline first**: numpy in `mtcore`, measured with the existing tools against the baseline, nz2b and s2h; a
  runtime switch only after the owner has seen the numbers.

`PLAN.md` §8 lists the pure algorithmic pipeline as `[DISCARDED]` (owner): reopened by the owner 2026-11-28 as a
reference, not as the product direction.

## What we learned that the solver builds in

| Lesson (where) | In the solver |
|---|---|
| Jitter is amplified by the landmark → rotation step (`PLAN.md` §1.2); per-bone errors add up along the arm and the hands land off (§3.3) | fit a skeleton with fixed bone lengths to the image positions (IK), not per-bone directions; filter the fitted joint angles, not the landmarks |
| MediaPipe's world depth is flattened (~0.42 upper arm, ~0.32 forearm on renders, less on real video; `modules/train.md`) | depth from bone length + 2D image positions; MediaPipe's depth only as a weak term (sign and ambiguity) |
| A hand touching the face reads 8-26 cm in front of it (pose depth); hand size relative to face is the better cue (mp-depth-probe) | wrist depth from the hand's image size vs its known size (orientation-corrected with the hand's own 3D shape) when the hand is seen |
| Feedback × history lock-in made the joint model late (lag review 2026-11-28) | no filtered output is ever fed back into the measurement; the fit starts from the last estimate only as an initial guess |
| Hand-landmark frame is the reference wrist rotation (`lag_window`); Holistic flips palm/back in ~10% of frames (§5.6) | wrist rotation from the hand frame; flip rejection by wrist-limit plausibility (mirrored-depth alternative), no hold-off delay |
| A wrist can't roll: twist about the forearm goes on the lower arm (§3.10, v0.1.1 fix) | forearm twist from the hand onto `lowarm`/`wrist_twist`, only swing on `wrist` |
| MediaPipe's 3D torso co-rotates with the head (m1-head-obs) | torso from shoulders (+ hips when visible) with damped yaw; head from the face-mesh fit (`mtcore.facepose`) |
| Arms resting below the frame must look natural; the baseline holds stale hand landmarks (§3.3, baseline README) | unseen joints relax to a hanging rest pose (mean-reverting filter state), never hold stale landmarks |
| No impossible poses, also at low confidence (§3.3) | MHR joint limits in the fit (clamped parameters) |
| Webcams drop frames, rates vary (§3.6, §7.7) | filters run on timestamps, not frame counts |
| Parts need different smoothing (§3.6); a responsiveness knob (§3.8) | per-part process noise; one responsiveness lever scales it |

## Approach

1. **Numpy MHR skeleton** (`mtcore.algo.skel`): FK from model parameters (offsets, pre-rotations, parameter
   transform) exported once from pymomentum into an asset (`mttrain.algo_asset`, like `retarget_asset`); parity
   test against `skeleton_state`.
2. **Per-frame measurement** (`mtcore.algo.measure`): torso, head (facepose), arm fit (shoulder 3 + elbow hinge,
   Gauss-Newton on image residuals + bone lengths + weak MediaPipe depth + hand-size wrist depth), hand frame with
   flip rejection, fingers (fit of MHR's finger parameters to the hand's world landmarks), pelvis position (depth
   from the shoulders' image width).
3. **Temporal filter** (`mtcore.algo.filter`): per joint, an error-state constant-velocity Kalman filter on SO(3)
   (angles for the hinge and fingers), measurement noise from visibility / presence, mean-reverting to rest while
   unseen, per-part process noise, responsiveness lever.
4. **Evaluation** (`tools/algo/`): the render sets through `JointEval.system_metrics` + the score; real
   recordings through `mhr_video.py --outputs` + `real_metrics.py`, `lag_window.py` (hands-v1 window); MHR limit
   violations; against nz2b, s2h, mg3 (and the baseline where comparable).
5. **Tuning** on the render sets (hands-v1 / seated-v1 stay test recordings).
6. **Video**: hands-v1 on the MHR body, algo vs s2h.

## Out of scope

Legs, hip/up beyond the estimate, learned parts, the live runtime switch (after the numbers), avatar retargeting
(the existing `relretarget` applies downstream unchanged), face blendshapes (existing `face_filter`).
