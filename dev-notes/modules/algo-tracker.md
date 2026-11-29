# algo-tracker (`mtcore.algo`, `tools/algo/`)

Status: first version implemented, offline only (2026-11-29, branch `feature/algo-tracker`, not merged); owner review
pending. Speed-up and live adapter `LiveAlgo` implemented 2026-11-29 on `feature/tracker-switch` (not merged or released; `plans/tracker-switch.md`); see "Speed" and "Live runtime" below. Plan and full results:
`plans/algo-tracker.md` (section "Results").

Per-hand tracking states (first version implemented 2026-11-29, owner request after bad behaviour on hand loss;
owner's visual check pending): see "Hand tracking states" below.

Deterministic (non-learned) reference tracker next to the learned models: MediaPipe Holistic frames -> per-frame fits
of MHR model parameters -> per-parameter Kalman filter -> the joint model's output layout. Not a replacement for the
learned path and not the frozen `baseline/`.

## Structure

| file | role |
|---|---|
| `core/src/mtcore/algo/skel.py` | `Skel`: numpy MHR forward kinematics from model parameters (no pymomentum). Matches pymomentum's `skeleton_state` to ~3e-5 cm. Also defines the MHR world frame and the camera `CAM`. |
| `core/src/mtcore/algo/fit.py` | `solve`: small box-constrained damped Gauss-Newton, numeric Jacobians batched over the perturbations. |
| `core/src/mtcore/algo/tracker.py` | `AlgoTracker`: the per-frame measurement fits, the defaults `CFG`, the output (`step`, `run`, `output`). |
| `core/src/mtcore/algo/live.py` | `LiveAlgo(shared_bundle, algo_bundle)`: the tracker in the service's model shape (`mtcore.merged.LiveOutput` subclass). See "Live runtime". |
| `tools/algo/bundle.py` | Writes the live bundle (`skel.npz`, `calib.json`, `face.json`; `body_scale.npy` only with `--body owner`, local use) to `$MT_DATA/algo/live`. |
| `core/src/mtcore/algo/filter.py` | `ParamFilter`: constant-velocity Kalman filter per MHR parameter with adaptive process noise; `PARTS` table and `part_of`. |
| `train/src/mttrain/algo_asset.py` | Exports the skeleton asset `$MT_DATA/algo/skel.npz` from MHR's rig (joints, parents, offsets, pre-rotations, parameter transform, names, limits). Run once (like `retarget_asset`). |

Deviations from the plan's approach section: no separate `measure` module (the measurement lives in `tracker.py`),
and the filter runs on MHR parameters (angles), not as an error-state SO(3) filter per joint.

## Pipeline (per frame, `AlgoTracker.step`)

1. **Torso + head** (`_torso`): pelvis position/rotation, spine, neck, head and both clavicles <- 2D shoulders, 2D
   hips when visible, 2D ear midpoint, face-mesh head rotation (`mtcore.facepose`), head depth from the face's image
   size, shoulder depth difference (weak). The clavicles belong to this fit.
2. **Each arm** (`_arm`): upper arm, elbow, forearm twist, wrist <- 2D elbow and wrist, 2D knuckles, the hand frame's
   rotation and depth (hand image size vs world size) while the hand is seen; MediaPipe pose depth as a weak term; a
   hanging rest pose as prior (dominates when out of frame). The arm fit never moves the clavicle (otherwise they shrug
   ~30 deg to absorb arm errors). Palm/back flips: the observed and the depth-mirrored hand rotation are both fitted,
   the cheaper wins (plus a small distance-to-previous-choice term, `sel_sig_*`).
3. **Each hand** (`_fingers`, `_fingers2d`): MHR finger parameters <- finger segment directions in the hand frame
   (2D points by default, `fingers_2d`); priors on the redundant thumb axes (`finger_prior`).
4. **Filter** (`filter.py`): measurement noise per part / confidence^2 (visibility, presence); process noise per part
   times the responsiveness lever (0 calm, 1 snappy), grown by the normalised innovation (`ADAPT`). Lost parts glide to
   the rest prior; a lost hand's wrist/twist/fingers relax from their last value (`tau_relax`). Filtered values are
   never fed back into the measurements; fits only start from the previous fit.

## Hand tracking states (`_state`, `_blend`)

Per hand and frame, `AlgoTracker._state(t, f, k, hand)` picks the measurement source; `step()` returns it as `state`
per hand. `CFG["states"] = False` restores the stateless behaviour.

| state | when | arm | hand relative to the forearm (`lowarm_twist`, `wrist_ry`, `wrist_rz`) + fingers |
|---|---|---|---|
| `tracked` | hand landmarks present and their wrist within `gap_max` (0.12 image widths) of a visible pose wrist; otherwise implausible (ghost / swapped hand) | full arm fit with the hand | fitted |
| `pose` | no usable hand, pose wrist visible: enter at weight > `pose_on` (0.5), stay while > `pose_off` (0.3) (hysteresis) | fit on the pose wrist marker (as before the states) | held from the last tracked fit for `hold_max` (1.0 s), then relax toward rest with `tau_relax` |
| `lost` | neither | as before (pose wrist marker at its weight; rest prior) | as in `pose` |

Optional regain hysteresis `regain_t` (default 0: back to `tracked` at once).

**Blending** (`AlgoTracker._blend(t, x)`): on every state switch the jump between the last measurement and the new
fit (per hand: arm, wrist and finger parameters) is kept as an offset that decays exponentially: `tau_blend` (0.25 s)
into `pose`/`lost`, `tau_regain` (0.1 s) back to `tracked`. Applied to the filter's input only; the fit state stays the
fit's own (no feedback). The decay starts at the previous frame's time: starting it at the switch frame held the old
source a full frame (render forearm lag 41 -> 97 ms; fixed).

Measured: the pose wrist against the hand wrist (10 fps renders and the recording) lags less than a frame; the jump at
a switch is mostly a 2-4% width offset. Results in `plans/algo-tracker.md` ("Hand tracking states").

Extending: a new state or source goes into `_state` (with its thresholds in `CFG`); anything that changes the fitted
parameters at a switch must go through `_blend` so the filter sees a continuous input.

Output (joint-model layout, so the existing tools read it): `G` (NJ, 3, 3) rest-relative global rotations in the
camera frame for `OUT_JOINTS`, `fingers` (2, NF) in `OUT_PARAMS` order, `root` (3,) pelvis position (m). Legs stay at
rest.

## Calibration and proportions

- `tools/algo/calibrate.py` fits constants on the render `select` set (held-out sets stay for evaluation) and writes
  `$MT_DATA/algo/calib.json`, loaded over `CFG` at construction: MediaPipe point offsets relative to MHR joints,
  face/hand depth constants, MediaPipe depth gains, hand rotation offset (~18 deg constant), resting wrist.
- Priority: `CFG` defaults < `calib.json` < the `cfg` argument.
- Default proportions: the owner's MHR scale file (`CFG["body"]`, `joint/calib/owner_body_scale.npy` under
  `$MT_DATA`); `body_scale=` overrides. MHR's mean body has ~5 cm shorter upper arms and a longer spine than the owner
  and the render bodies (forearm error 16 -> 12 deg with the owner's proportions). No MediaPipe cue predicts
  per-person proportions.

## Tools (`tools/algo/`)

- `run.py <landmarks.jsonl> <out.npz>`: tracker over a recorded session; output readable by
  `tools/joint/mhr_video.py --outputs` and `tools/joint/lag_window.py` (which accepts `.npz` outputs).
- `rendereval.py`: render sets through `mttrain.joint.eval.JointEval` (score without the drift term), next to learned
  checkpoints on the same code path.
- `analyse.py`: per-part errors (hand direction seen/lost, zigzag, forearm, upper arm, spine, head, fingers) for tuning;
  `--ref` compares against a cached learned rollout.
- `cache_learned.py`: caches a joint-model checkpoint's rollout for `analyse.py --ref`.
- `calibrate.py`: see above.

## Extending

- New measurement term: add a residual inside the relevant fit in `tracker.py` with a sigma in `CFG` (units: image
  widths, metres, radians); tune on the render sets with `analyse.py --cfg` / `rendereval.py --cfg`, never on hands-v1
  or seated-v1 (test recordings).
- New parameter group (e.g. legs): add the MHR parameter names to a fit list (like `TORSO`, `ARM`), a part in
  `filter.PARTS` (q, r, r_lost, confidence key) and its rule in `part_of`, and the joints to `OUT_JOINTS` if new.
- New calibrated constant: compute it in `calibrate.py`, write it to `calib.json` under the `CFG` key.

## Speed (implemented 2026-11-29)
- `Skel.partial(base, idx, joints)`: per fit, the joints the fit doesn't move are computed once and only the moved joints are recomputed (their constant local rotations/translations precomputed). Alone: 184 -> 55 ms/frame, identical output.
- Faster `euler_xyz`.
- Solver relative stop `CFG["rtol"]`: stop when an iteration lowers the cost by < 0.2%.
- Arm fit starts from the hanging pose only when the fit from the last frame costs > `CFG["hang_retry"]` (60).
- Total: ~36-38 ms/frame offline on one core. Held-out render metrics unchanged within noise (hand dir seen 12.13 -> 12.20 deg, lags 51/62 -> 51/57 ms).
- Remaining cost: fingers, ~13 ms per visible hand.

## Live runtime (implemented 2026-11-29, branch `feature/tracker-switch`, not merged or released)
- `LiveAlgo(shared_bundle, algo_bundle)`: skeleton table, avatar, retargeting and VRM conversion from the `mg3` merger bundle (`LiveOutput`); up = `G_root @ +y` (a body at MHR rest has G = `CAM`).
- `AlgoTracker(bundle=...)` loads `skel.npz`, `calib.json`, `face.json` and `body_scale.npy` if present (else MHR's mean body, no fallback to `CFG["body"]`) from one dir (bundle from `tools/algo/bundle.py`, default `$MT_DATA/algo/live`, service `--algo DIR`). The tracker accepts detector numpy frames directly (presence = key in the frame).
- In the service as tracker `algo` (`modules/service.md`, Tracker switch): 33-72 ms/frame live (33-48 ms model time on the owner's video).
- Owner decision 2026-11-29: released bundles use MHR's mean body (`bundle.py --body mean`, default); the owner's proportions are never published.

## Results (headline, details in the plan)

Held-out render score 130.7 (s2h 123.6, nz2b 128.8; lower is better). hands-v1 53-58 s window: lag 16/-6 ms L/R
(s2h 34/61), twist range 118/146 deg, 2D screen fit 2-3x better than s2h. Video:
`data/videos/hands-v1-lag/s2h-vs-algo-v1.mp4`.

## Open items

- Cost: 184 -> ~36-38 ms/frame after the speed-up (see "Speed"), above the plan's 30 ms target; live 33-72 ms with
  fingers (~13 ms per visible hand) the remaining cost.
- Hand jitter ~25% above s2h on real video; fingers and lost hands behind the learned models.
- Hand tracking states: wrist rotation still jumps ~2-3x the normal per-frame step around a loss/regain (likely
  degraded hand frames just before a loss get held; the flip choice at regain); owner's visual check pending.
- Runtime switch in `service/`: implemented on `feature/tracker-switch` (not merged or released); released bundles use MHR's mean body (see "Live runtime").
- Legs, hip/up beyond the pelvis estimate out of scope for v1.
