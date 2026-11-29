# Plan: merger v3: absolute rotations, recovery from any previous pose, path-based losses, predicted poses

> Branch: `feature/merger-v3` (from `feature/merger-deltas`) · Status: in progress (implementation started 2026-11-24)
> Planned 2026-11-24 with the owner after v2's results. Decisions are tagged in `PLAN.md` §3.4 ("Merger v3").

## Goal

A merger that takes the hand from the hand model when the hand is seen, keeps the twist the hand model delivers,
does not lag, and does not drift over minutes, with a responsiveness lever that actually trades lag for
stability.

## Why (v2's results, 2026-11-24; plan `m4-merger-deltas.md`)

- **What worked: the realistic part errors in the training data** (`merger/realcal.py`, `batch.degrade_v2`, One Euro
  landmark smoothing in `gpugen`). v2 brought the hand direction from 38° (`mg3`) to 23° (p3 alone: 20°) and the
  wrist height at chest and shoulder level to within 0.03–0.14 shoulder widths (`mg3`: 0.25–0.36). Kept as is.
- **What failed: the delta output (pose = previous output + correction).**
  - **It drifts.** On the 128 s hands-v1 recording, the difference from p3 grows from 15° to 60° (fingers) and
    from 20° to 113° (arms). Training rollouts were 1.2–2 s, always started near p3, and the drift check covered
    1.2 s.
  - **It's floaty.** Wrist lag 150–175 ms (`mg3` 125, base 85); the lever moves it by about 25 ms only.
  - **Its fingers are poor.** It never had to pull fingers back from far off, so it never learned to.
- **Correction on the base pose is rejected too** (owner): "output nothing" is a free default whenever inputs disagree.
- **Loss design (v2 and `mg3`):**
  - A plain smoothness penalty (‖output acceleration‖) punishes real motion.
  - Velocity matching is not tied to the lever, and no term measures lag directly.
  - Rotations and fingers use a likelihood with learned uncertainty, so the model can report "unsure" instead of
    being right.
  - Forearm twist moves none of the joints in the position term (head, shoulders, elbows, wrists), so twist is only
    paid for through the escapable rotation term and one global wrist term.
- **Twist (corrected measurement: frames with the true elbow bent at least 35°, circular gain fit, 31 forearms).**
  The range is lost after p3, so p3 needs no retraining for twist.

  | Stage | Twist gain |
  |---|---|
  | Raw hand landmarks | 0.71 |
  | p3 alone | 0.70 |
  | Base pose | 0.44–0.46 |
  | `mg3` | 0.28–0.31 |
  | v2 | 0.30–0.35 |

## Decisions (owner, 2026-11-24)

- **Absolute output:** joint rotations directly; no correction on the base pose and no delta on the previous output.
  The previous output stays an input.
- **A first training stage with a fully random previous pose,** so the model learns to recover from anything before
  it learns to use a good previous pose.
- **Losses:**
  - Position error on body joints plus points on the hand is the main term.
  - Rotation, global orientation and finger errors use plain losses without learned uncertainty.
  - An explicit, lever-weighted lag term, realised as the frequency split below.
  - No plain smoothness penalty.
- **Losses over the true movement path (the truth is known past and future in training; the model stays causal):**
  - **Frequency split:** over each rollout window, the output's error is split into a slow band (lag, missed
    range) and a fast band (jitter the truth doesn't have). The lever weights slow-band error up and fast-band excess
    down (lever 1: follow closely; lever 0: calm). This replaces the per-frame lag term and the acceleration
    matching.
  - **Onset handling:** the frames right after a true movement starts (found from the future truth) are not
    punished for lag a causal model cannot avoid; lag after that is punished fully.
- **Two predicted poses** at +50 and +100 ms, alongside the current pose, each with its own confidence.
  - Trained against the truth at those times with a lower weight (about 0.3–0.5) than the current pose.
  - The runtime can blend current → predicted with a slider to make up for pipeline latency (about 107 ms to
    halfway at 10 fps), without retraining.
  - The prediction confidences let the runtime fade the prediction out where it's unsure, at starts and stops.

- **Training and selection closer to live use:**
  - **Checkpoints are scored on renders, not synthetic data.** v2's synthetic validation (wrist error 52° → 24°)
    did not predict real behaviour. During training: a subset of renders (real MediaPipe output with ground truth)
    plus a long-sequence drift check. The rest of the renders stay held out for the final comparison.
  - **Mixed frame rates:** 10–30 fps in training, with the time step as an input. Live runs at 15–20 fps (§7.7),
    and the predicted poses are in ms.
  - **Lever per sample, not per batch.**
  - **A brief check of p3's synthetic finger errors and hand dropouts** against the renders (`realcal`): p3 passes
    visual inspection, so this only guards against synthetic fingers being much better than real ones (`mg3`'s
    mistake with the body).
- **Follow-up, only if v3 still shows a clear synthetic-vs-real gap:** a 2D reprojection term on the owner's real
  recordings (merged hand and arm points vs MediaPipe's image landmarks).

## Proposed details (Claude, to confirm while implementing)

- **Output frame:** each joint's rotation relative to the torso (6D). Torso orientation, root and up come out as
  now (`model.apply_root` form, but absolute). Fingers absolute: the full finger parameters.
- **Previous poses (staging):** fully random joint rotations, real poses from other sequences, wrong and true
  previous poses, and its own output. About 10% random previous poses stay mixed into later stages, so it doesn't
  learn "always ignore the previous pose".
- **Confidence for the runtime:** a separate output trained so it cannot lower the pose error (for example on the
  detached error).

## Constraints

- Strictly causal, real-time; small (CPU, one ONNX run per frame), like `mg3`.
- Part models frozen (`m1-v14` body, `p3` hands, face head pose).
- The runtime keeps working with `mg3` and `--no-merger`; v3 is a new bundle, not an in-place change.
- No CMU or CMU-derived data in git; weights only as release assets.
- No release before the owner has seen the results and the comparison video.

## Files in scope

- `train/src/mttrain/merger/model3.py` (new): absolute merger, the previous output and the lever as inputs.
- `train/src/mttrain/merger/train3.py` (new): stages, losses, long rollouts with truncated backpropagation,
  validation incl. long-sequence drift. Reuses `train2.py`'s batch handling, `perturb`, `mix_states`.
- `train/src/mttrain/losses.py` or a v3 loss module: hand points in the position term (index and little finger
  knuckles, fingertips via `HandFK`), lag term, plain rotation/finger errors. `m1`'s and `mg3`'s losses stay
  unchanged.
- `train/src/mttrain/merger/batch.py`: long sequences for stage C (the pool and gpugen crops must provide 10–30 s;
  check what lengths they hold), random and foreign previous poses.
- `train/src/mttrain/merger/eval2.py`: the corrected twist measurement (bent-elbow frames, circular fit); a
  long-recording drift check (hands-v1, difference from p3 per 16 s window); v3 checkpoints.
- Video: `tools/avatar-video` as for v2 (tracks script
  `scratchpad/handdiag/tracks_v2.py`, to move into `mttrain.merger`).
- Later (only after the owner's go): `export.py`, `core/src/mtcore/merged.py` (previous output, reset), `cli.py`
  lever, vspark slider.

## Out of scope

- Retraining p3 or the body model.
- Fixing the base pose's twist loss: the base pose is only an input now.
- Runtime and vspark changes until the owner has approved the results.

## Approach

1. **Losses** (~0.5 day):
   - **Hand points in FK:** knuckles and fingertips from the merged wrist plus fingers.
   - **Plain errors.**
   - **Frequency split** over the rollout window (differentiable: a causal low-pass or a short FFT of the
     output-minus-truth error on the position points), slow band weighted by `0.5 + lever`, fast-band excess over
     the truth's by `0.5 + 1.5 (1 − lever)`. Cut-off to tune (start around 2–3 Hz at 10 Hz frames).
   - **Onset mask** from the true path: frames within ~1 frame after a speed onset get reduced slow-band weight.
   - **Prediction heads:** the same position/rotation/finger losses against the truth at +50 and +100 ms (weight
     ~0.3–0.5), plus confidence outputs trained on the detached error.
2. **Model** (~0.5 day): absolute output and the previous output input; an untrained model outputs a fixed pose,
   so stage 1 starts from scratch.
3. **Stages** (code ~0.5 day):
   - **S1, random previous pose:** fully random and foreign poses.
   - **S2, wrong and true previous poses:** with about 10% random.
   - **S3, own output:** rollouts of 10–30 s with gradients cut every 2–3 s, started from random, foreign, base and
     true poses, about 10% random previous poses injected mid-rollout.
4. **Data and selection** (~0.5 day):
   - frame rate sampled per sequence (10–30 fps) and `dt` as an input;
   - lever per sample;
   - render validation split, with `best.pt` chosen on it;
   - the brief p3 finger and dropout check (`realcal`, about 1 h).
5. **Check before any night run:**
   - a short run of each stage;
   - drift on hands-v1 with the S1/S2 checkpoint;
   - lag and wiggle at levers 0, 0.5 and 1 on the renders.
6. **Night run:** two chains as for v2. Then the evaluation and the comparison video (webcam, p3, `mg3`, v3).

## Acceptance / verification

All on the renders unless stated, with the corrected measurements:

- Hand direction at or below p3 alone (20°).
- Twist gain at least 0.6 (p3 alone 0.70).
- Wrist height within ~0.1 shoulder widths in every height bin.
- Wrist lag at lever 1 clearly below `mg3` (125 ms), target ≤ 85 ms (the base pose); at lever 0 wiggle no worse
  than `mg3`; lag and wiggle change monotonically with the lever.
- **No drift:** on hands-v1 (128 s) the difference from p3 per 16 s window does not grow.
- Recovery: after a random previous pose, back on the inputs within about 0.5 s.
- **Predicted poses:**
  - Lag after the current → predicted blend measured against the truth.
  - Overshoot at the end of movements and false twitches (motion where the truth is still) measured separately.
  - The confidence goes down at starts and stops.
- The owner's look at the comparison video, then live in vspark.

## Runs (prepared 2026-11-24)

Code: `train/src/mttrain/merger/{batch3,model3,losses3,rendereval,train3,eval3}.py`; launcher
`tools/merger/v3-night.sh`. Checks done:
- **Hand points:** match MHR's full FK (0.001 cm mean error).
- **All three stages:** short runs complete. Stage 1 learns: position error 82 → 14 cm in 600 steps.
- **Predicted poses:** already lower the lag on the renders after 600 steps (75 → 40 / 35 ms).
- **p3 check:** synthetic finger error was 4.9° vs 7.6° on renders, so `batch3` adds the missing part as slow
  noise (6.5° sd; 7.5° gave 8.0°). Hand loss isn't comparable (render counts include out-of-view frames); real
  loss comes in short flickers (median 2 frames) vs longer synthetic gaps (median 7). Not changed.

| Chain | GPU | Stage 1 | Stage 2 | Stage 3 | Seed | Duration |
|---|---|---|---|---|---|---|
| 1 | RTX 4060 | 8k steps (0.67 s/step) | 6k | 4k, 12 s rollouts cut every 2.5 s (2.2 s/step) | 0 | ~5 h |
| 2 | RTX 3090, beside vLLM | 8k | 6k | 4k, 16 s rollouts cut every 4 s (2.4 s/step) | 1 | ~5 h |

Then `eval3` on the held-out renders → `<data>/merger/v3-night/eval.txt`. Launch:

    MT_DATA=<data> tools/guarded-run.sh -c 8-15 -o <data>/merger/v3-night/night.log -- tools/merger/v3-night.sh
