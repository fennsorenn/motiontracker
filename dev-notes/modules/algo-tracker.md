# algo-tracker (`mtcore.algo`, `tools/algo/`)

Status: first version implemented, offline only (2026-11-29, branch `feature/algo-tracker`, not merged); owner review
pending. Runtime switch not built (owner decision after the numbers). Plan and full results:
`plans/algo-tracker.md` (section "Results").

In progress (WIP, started 2026-11-29, owner request after bad behaviour on hand loss): per-hand tracking states in
`tracker.py`. `tracked` (hand landmarks present and plausible); `pose` (hand landmarks missing or uncertain: the arm
follows the pose wrist marker, hand rotation relative to the forearm and the fingers are held); `lost` (no usable
pose wrist: arm to the hanging rest, hand held then relaxed). Every source switch blends over via a decaying offset
on the fitted parameters fed to the filter (covers the pose wrist's lag/offset against the hand wrist).

Deterministic (non-learned) reference tracker next to the learned models: MediaPipe Holistic frames -> per-frame fits
of MHR model parameters -> per-parameter Kalman filter -> the joint model's output layout. Not a replacement for the
learned path and not the frozen `baseline/`.

## Structure

| file | role |
|---|---|
| `core/src/mtcore/algo/skel.py` | `Skel`: numpy MHR forward kinematics from model parameters (no pymomentum). Matches pymomentum's `skeleton_state` to ~3e-5 cm. Also defines the MHR world frame and the camera `CAM`. |
| `core/src/mtcore/algo/fit.py` | `solve`: small box-constrained damped Gauss-Newton, numeric Jacobians batched over the perturbations. |
| `core/src/mtcore/algo/tracker.py` | `AlgoTracker`: the per-frame measurement fits, the defaults `CFG`, the output (`step`, `run`, `output`). |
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

## Results (headline, details in the plan)

Held-out render score 130.7 (s2h 123.6, nz2b 128.8; lower is better). hands-v1 53-58 s window: lag 16/-6 ms L/R
(s2h 34/61), twist range 118/146 deg, 2D screen fit 2-3x better than s2h. Video:
`data/videos/hands-v1-lag/s2h-vs-algo-v1.mp4`.

## Open items

- Cost 120-185 ms/frame (Python, numeric Jacobians): offline only; live needs analytic Jacobians / fewer solves.
- Hand jitter ~25% above s2h on real video; fingers and lost hands behind the learned models.
- Runtime switch in `service/` not built (owner decision after review).
- Legs, hip/up beyond the pelvis estimate out of scope for v1.
