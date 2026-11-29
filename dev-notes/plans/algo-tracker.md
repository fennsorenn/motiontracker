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
2. **Per-frame measurement** (in `mtcore.algo.tracker`): torso, head (facepose), arm fit (shoulder 3 + elbow hinge,
   Gauss-Newton on image residuals + bone lengths + weak MediaPipe depth + hand-size wrist depth), hand frame with
   flip rejection, fingers (fit of MHR's finger parameters to the hand's world landmarks), pelvis position (depth
   from the shoulders' image width).
3. **Temporal filter** (`mtcore.algo.filter`): per MHR parameter (its joint angles; within the limits no wrap
   issues), a constant-velocity Kalman filter with adaptive process noise (as built; first planned per joint on SO(3)), measurement noise from visibility / presence, mean-reverting to rest while
   unseen, per-part process noise, responsiveness lever.
4. **Evaluation** (`tools/algo/`): the render sets through `JointEval.system_metrics` + the score; real
   recordings through `mhr_video.py --outputs` + `real_metrics.py`, `lag_window.py` (hands-v1 window); MHR limit
   violations; against nz2b, s2h, mg3 (and the baseline where comparable).
5. **Tuning** on the render sets (hands-v1 / seated-v1 stay test recordings).
6. **Video**: hands-v1 on the MHR body, algo vs s2h.

## Out of scope

Legs, hip/up beyond the estimate, learned parts, the live runtime switch (after the numbers), avatar retargeting
(the existing `relretarget` applies downstream unchanged), face blendshapes (existing `face_filter`).

## Results (2026-11-29, commits b8c34df..fc13d53)

Implemented as planned: `mtcore.algo` (`skel` numpy FK, `fit` Gauss-Newton, `tracker`, `filter`), asset
`mttrain.algo_asset` (`$MT_DATA/algo/skel.npz`), calibration `tools/algo/calibrate.py` on the render `select` set
(`$MT_DATA/algo/calib.json`: point offsets, face/hand depth constants, MediaPipe depth gains, hand rotation offset,
resting wrist), tools `tools/algo/{run,rendereval,analyse,cache_learned}.py`; `tools/joint/lag_window.py` reads output
files.

Held-out render set (`rendereval.py`, JointEval score without drift; lower is better):

| system | score | hand dir | palm | twist gain | lag | wiggle | tips cm | between cm | hands dist cm |
|---|---|---|---|---|---|---|---|---|---|
| algo (first version) | 206.9 | 29.4 | 21.3 | 0.22 | 25 | 4.64 | 14.8 | 8.9 | 6.8 |
| algo (cd62f49) | 130.7 | 19.3 | **17.3** | **0.77** | 30 | 1.79 | 10.6 | 8.2 | 6.1 |
| nz2b | 128.8 | 18.5 | 19.9 | 0.48 | 50 | 1.05 | 9.0 | 8.2 | 4.4 |
| s2h | 123.6 | 17.7 | 19.1 | 0.51 | 30 | 1.14 | 9.0 | 7.5 | 3.9 |

Per part (`analyse.py`, held-out, deg; fc13d53 vs s2h): hand direction seen 11.8 / 15.6, lost 31.9 / 22.9; hand
zigzag seen 2.0 / 1.2 (MediaPipe's own 3.7; truth 0.35); forearm 11.1 / 13.0; upper arm 11.7 / 10.3; spine 7.5 / 7.0;
head 6.7 / 9.9; fingers 13.6 / 7.9.

Owner's recording hands-v1 (`lag_window.py`, 53-58 s window, L/R): algo win lag 16/-6 ms (s2h 34/61, nz2b 57/169),
twist range 118/146 deg (s2h 100/109, nz2b 86/88), whole-recording lag 0/-1 ms (24/7); hand jitter seen 1.41/1.81
(s2h 1.11/1.54), lost 1.87/3.51 (1.54/2.44); forearm 0.47/0.57 (0.89/0.92), chest 0.19 (0.33). `real_metrics`: 2D
error shoulders / elbows / wrists 2.1 / 3.2 / 3.0 % of the width (s2h 4.6 / 6.7 / 9.0), wrist gap x0.99 (s2h x0.68);
seated-v1 1.6 / 2.2 / 3.0 % (s2h 2.8 / 3.9 / 4.8).

Findings on the way:
- MediaPipe's world forearm depth barely correlates with the truth (r -0.2..0.6); its 3D hand direction jitters 3.7
  deg/frame, the 2D one 1.6: the 2D palm points carry the hand, 3D only resolves the flip.
- The raw hand-landmark frame is ~25-30 deg off the truth's wrist (~18 deg constant, calibrated; the rest noise and a
  flip/swap tail at p90 80-127 deg) — the hand orientation offset `PLAN.md` §5.6 lists as unexplained is partly this.
- MHR's mean body has ~5 cm shorter upper arms and a 4 cm longer spine than the owner and the render bodies; with the
  owner's proportions the forearm error falls 16 -> 12 deg. No MediaPipe cue predicts per-person proportions (r ~0).
- The arm fit must not move the clavicles (they shrugged ~30 deg to absorb arm errors; shoulders 6 cm forward).
- A fixed Kalman filter only trades MediaPipe's jitter for lag (zigzag 1.4 at 138 ms); adaptive process noise
  (innovation-driven) is better (2.7 at 57 ms before the 2D palm points).
- Hand-size depth (calibration spread +-12%) hurts when trusted (sigma 5 cm -> 30 cm: upper arm 13.8 -> 11.7 deg).

Open: cost 120-185 ms/frame (Python, numeric Jacobians; live needs analytic Jacobians / fewer solves); fingers and
lost hands behind the learned models; hand jitter ~25% above s2h on real video; no runtime switch yet (owner decision).

### Hand tracking states (2026-11-29, owner request after bad behaviour on hand loss)

First version implemented in `tracker.py` (`_state`, `_blend`; `CFG["states"]` False = old behaviour): per hand
`tracked` / `pose` / `lost`, hand-vs-pose wrist plausibility gate (`gap_max` 0.12 widths), pose hysteresis
(`pose_on` 0.5 / `pose_off` 0.3), hand pose relative to the forearm and fingers held `hold_max` 1.0 s then relaxed,
switches blended by a decaying offset on the filter input (`tau_blend` 0.25 s, `tau_regain` 0.1 s). Details
`modules/algo-tracker.md`. Pose wrist vs hand wrist (10 fps): lag below a frame, jump mostly a 2-4% width offset.
Bug found on the way: starting the blend decay at the switch frame held the old source a full frame (forearm lag
41 -> 97 ms); the decay now starts at the previous frame's time.

Held-out renders (`analyse.py`), states off -> on: hand dir seen 11.8 -> 12.1 deg, lost 31.9 -> 32.3; zigzag seen
2.00 -> 1.89; forearm lag 41 -> 62 ms, wrist lag 54 -> 51 ms; wrist relative to forearm while lost 29.3 -> 33.8 (the
renders keep moving the hand while it is lost; `hold_max` 0.4 gives 31.4). Roughly neutral: the renders don't show
the snapping.

hands-v1 (`lag_window.py --ref hands-v1-lag/s2h-750`, L/R), off -> on: hand jitter lost 1.87/3.51 -> 1.84/2.08 (s2h
1.54/2.44), seen 1.41/1.81 -> 1.38/1.54; window lag 16/-6 ms and twist range unchanged. Wrist rotation over the 3
steps around a loss: L 75 -> 49 deg, R 82 -> 48; around a regain: L 78 -> 64, R 114 -> 75 (still ~2-3x the normal
per-frame step).

Open: the remaining switch jumps (likely degraded hand frames just before a loss get held; the flip choice at regain);
the owner's visual check.
