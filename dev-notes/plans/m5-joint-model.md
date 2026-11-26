# Plan: joint model: one model from body, hand and head inputs to the full pose

> Branch: `feature/joint-model` (from `feature/merger-v3`) · Status: in progress (planned 2026-11-25)
> Decisions agreed with the owner 2026-11-24/25 are tagged in `PLAN.md` §3.3 ("Joint model"), §5.6 (pair output)
> and §2.3 (hand-interaction data search). Details marked `[CLAUDE]` below are proposals, not confirmed.

## Goal

Replace the chain body model (m1) + hand model (p3) + merger (mg3) with **one model** that reads the detector
outputs (body landmarks, both hands' landmarks, the head pose from the face mesh) and outputs the full pose. The
handoffs between stages lose information: twist drops from 0.70 (p3) to 0.45 (combination step), and the merger
only ever sees the hand model's single wrist rotation, so it cannot fix contacts p3 got wrong.

**Acceptance (owner):** close to mg3 on the render evaluation overall, **better on fingertip screen-space
positions**.

## Why (merger v3, 2026-11-24/25; plan `m4-merger-v3.md`)

- v3's best checkpoints all came from its first stage (feedback always garbage), so the best v3 ignores its own
  previous output and is effectively a feed-forward filter over 0.8 s of part outputs. Lag 30 ms (base pose 70),
  wiggle 1.54 (base 2.09), no drift; hand direction 24.5° (p3 alone 21.7°), twist 0.20 (p3 alone 0.59).
- The lever had no effect at all. Owner's view: the merger had little left to trade (its inputs were already
  filtered); a model that filters raw landmarks itself has something for the lever to control.
- Kept from v3: realistic part errors in the data (`realcal`, `degrade_v2`, One Euro landmark smoothing), absolute
  output in root-relative 6D, position-led losses with hand points, the frequency split and onset handling, the
  two predicted poses with confidences on the detached error, checkpoint selection on renders, mixed frame rates.

## Decisions (owner, 2026-11-24/25)

- **One model with per-part input encoders and a shared temporal trunk**, full-pose output, no merger.
- **Tokens:** each hand a palm/wrist token plus one per finger (6); the body about 5 (torso, both arms, both
  legs); the head 1. Per-frame part encoders are plain MLPs; the two hands share weights (left mirrored).
- **Trunk interleaved** (divided space-time attention): each block attends over time within each token's track,
  then across parts at every time step. Full joint attention only as a fallback if latency allows.
- **Both hands come out of one pass** (§5.6 correction: p2/p3 ran once per hand).
- **Feedback:** a history of its own outputs as an **optional** input, with its own encoder, **per part**, hands in
  more detail. Present flag; dropped in training; the model must work fully without it. Broken feedback is mixed in
  from the start to teach the model to **ignore the history when it's broken or unhelpful** (no garbage-only
  stage). Own-output rollouts as a late fine-tuning stage.
- **History timings designed against the alternating-frames wiggle** (§7.7): recent history dense (every frame),
  older history interpolated at fixed ages, each sample tagged with its exact age.
- **Lever via FiLM** in every trunk block, with a lever-sensitivity check from the first checkpoint on.
- **Part encoders pretrained on part-specific data** (dense hand data; body motion), then **frozen** in joint
  training, with a hand auxiliary loss on the hand tokens and hand-heavy sequences mixed in; optionally unfrozen at a
  low learning rate at the end, kept only if the hand metrics hold.
- **Loss focus on screen-space positions** of the hand points and between the hands; 3D losses kept alongside.
- **Hand-interaction data:** no permissively licensed dataset has hand-on-hand contact (§2.3). The first version
  trains without dedicated interaction data (existing `pairs` choreography). In parallel: key poses hand-authored by
  eye from the owner's hands-v1 recording (branch `feature/hand-keyposes`), later a kinematic interaction set built
  on them, added once it passes the owner's visual check.

## Constraints

- Strictly causal; lightweight (one ONNX graph, CPU, "anything that runs MediaPipe"). **Latency is measured on CPU
  before any training** (step 2).
- Permissive data only: no Ego-Exo4D (needs the owner's signature) or BEAT (data license unconfirmed) unless the
  owner settles them. CMU-derived data never committed.
- mg3 stays live until the joint model meets the acceptance.
- Heavy jobs through `tools/guarded-run.sh -c 8-15`, resumable runs, NaN-aware monitor at every launch.

## Files in scope

New package `train/src/mttrain/joint/`:
- `inputs.py` — per-frame raw inputs from the existing generators: body frame features (`gpugen.features`), both
  hands' observations (`hands.observe2` via `merger.batch`), head observation; history picking (dense + interpolated)
  with ages; feedback history construction (truth + noise, perturbed, foreign, garbage, absent; per part and per
  stretch).
- `batch.py` — `JointBatches`, from `merger.batch3.BatchesV3` but returning raw inputs instead of running m1/p3
  (saves their compute), plus everything v3 returns (targets, future truth, camera, times).
- `model.py` — part encoders (tokenization), feedback encoder, interleaved trunk with FiLM, output heads (v3 format:
  three pose sets, confidences), auxiliary per-part heads.
- `losses.py` — v3's `window_loss` reused, plus the screen-space terms (projected body joints and hand points; the
  2D distances between the two hands' points, weighted up near contact) and the hand auxiliary loss.
- `pretrain_hand.py`, `pretrain_body.py` — part encoder pretraining with temporary heads.
- `train.py` — joint training stages, evaluation, checkpoints, resume.
- `eval.py` — `merger.rendereval` adapted: same render sets and metrics plus fingertip screen-space error (absolute,
  and between the hands), lever sensitivity, feedback ablation; comparison against mg3, p3 alone, base.
- `export.py` + a latency benchmark (ONNX Runtime, CPU).
- `tools/joint/night.sh` — resumable launcher.
- Docs: `PLAN.md`, this plan, `dev-notes/modules/joint.md` (doc-updater).

## Out of scope

- Runtime integration (`service/`), release, vspark: after acceptance.
- The kinematic interaction set itself (follows the key-pose work).
- The relational retargeting layer (unchanged, applied after the model).
- 2D reprojection on the owner's real recordings (`PLAN.md` §3.4 `[OPEN]`): a later addition.

## Approach

### 1. Inputs and history `[CLAUDE]` details
- **Body:** the 33 landmarks' frame features as m1 uses them (`gpugen.features.frame_features`: world normalized by
  the causal shoulder width, image, visibility, present). Tokens: torso (face points, shoulders, hips), each arm
  (shoulder, elbow, wrist, hand points of that side), each leg.
- **Hands:** per hand per frame the 21 image and canonical points, lost flag, detector score (`hands.model2.
  frame_features` inputs). Palm token: wrist, the four knuckles, palm frame, image position, size, lost, score.
  Finger tokens: that finger's points in the palm frame, a shared finger encoder with a finger embedding. Left hand
  mirrored.
- **Head:** the head pose fitted to the face mesh (6D), centre, scale, seen.
- **History:** dense recent frames up to 0.3 s old (3 at 10 fps, 9-10 at 30 fps, padded with a mask), then samples
  interpolated at fixed ages 0.4, 0.6, 0.8, 1.2, 1.6 s (the body model reads 1.6 s) (linear between the two neighbouring frames; nearest present frame
  if one side is lost). Every sample carries its exact age (sinusoidal + learned time encoding).
- **Feedback history:** the model's own outputs at the previous output (exact age) and interpolated at 0.1, 0.3,
  0.8 s. Per part: body 1, head 1, each hand 2 (wrist; fingers). In training (teacher-forced): truth with smooth
  noise, perturbed, a foreign sequence's pose, garbage, or absent (30-50%), drawn per part and per stretch.
- Detector rates 10-30 fps as v3 (`RATES`).

### 2. Model and latency first
- Per-frame encoders: MLPs per token type to width 128. Part and token-type embeddings.
- Trunk: 3 interleaved blocks (temporal attention within each token's track; cross-part attention per time step;
  MLP), each with FiLM from the lever; then a readout block at the current time step over the current tokens plus the
  feedback tokens. 4 heads. Sizes are starting points.
- Heads from the current tokens: v3's output format (`merger.model3`): three pose sets (now, +50, +100 ms) of global
  root orientation and root-relative 6D joints, both hands' fingers, root position, up, and confidences trained on the
  detached error. Auxiliary per-part heads (hand: fingers, wrist orientation, 2D position, size).
- **Before training:** export to ONNX, benchmark on CPU (cores 8-15 and a single core), whole model per frame.
  If too slow: fewer history samples, narrower MLPs, or caching the per-frame encoders (they see one frame each, so
  only the newest frame needs encoding live). Report the numbers to the owner before step 3.
- **Measured 2026-11-25** (`joint.bench`, ONNX Runtime, this desktop, untrained): width 128 / 3 blocks 5.0 ms on one
  thread (3.3 ms on 4); 96 / 2 blocks 2.9 ms; 64 / 2 blocks 1.85 ms. Owner: budget loosened, the default size stays,
  as long as 30 fps doesn't oversaturate a weaker CPU (to check: CPU share at 30 fps with MediaPipe).

### 3. Pretraining the part encoders
- **Hand:** the per-frame hand encoders + a small temporary temporal head on the hand pool (`hands.pool2` shards,
  `observe2.PairObserver`, the data p3 trained on), both hands out of one pass; targets as p3 (fingers, wrist
  orientation, 2D position, size) with plain losses, the screen-space hand points, and the 2D distances between the
  hands. Compared against p3 on the hand evaluation (`hands.evaluate2`) as a sanity check.
- **Body:** the body encoders + a temporary head on m1's data (`gpugen.GpuGenerator`), targets as m1. Compared
  against m1-v14 as a sanity check.

### 4. Joint training
- Stage A (teacher-forced feedback, encoders frozen): v3's losses (`losses3.window_loss`: positions with hand
  points, rotations, fingers, limits, contacts, root, up, frequency split by lever, onset handling, predicted sets)
  plus the screen-space terms and the hand auxiliary loss. Hand-heavy sequences mixed in (pairs, stage events).
  1.5-4 s windows.
- Stage B (late): own-output rollouts (10-16 s, truncated backpropagation as v3), broken feedback still mixed in.
- Stage C (optional): unfreeze the encoders at a low learning rate; keep only if the hand metrics on the renders hold.
- Selection on the render subset (`rendereval.SELECT`) with v3's score plus the fingertip screen-space error; lever
  sensitivity (lag and wiggle at lever 0 vs 1) logged at every evaluation, a dead lever flagged early.

### 5. Evaluation
- Held-out renders (`eval3.HELD_OUT`): hand direction, palm, twist, lag, wiggle, height bias, drift on the long
  recording, **fingertip screen-space error** (absolute and between the hands, the latter on the pairs renders), for
  the joint model, mg3, p3 alone, base.
- Feedback ablation (absent token vs feedback), lever 0 / 0.5 / 1, predicted sets.
- Comparison video on hands-v1 (2x2: webcam, p3, mg3, joint) for the owner's visual check.

## Acceptance / verification

- Close to mg3 on the held-out renders overall, better on fingertip screen-space positions; no drift on the long
  recording; the owner's visual check on the comparison video.
- Latency on CPU reported and accepted by the owner before training.
- Lever and feedback measured (not acceptance gates, but reported).

## Output

Merge into `dev` when accepted; runtime integration is a follow-up plan.


## Final run (owner 2026-11-25: "pretend the next run is the last one")

Prepared 2026-11-25, launcher `tools/joint/final.sh` (resumable; markers in `data/joint/final/done/`). Owner said yes
to all of the following.

**Why.** jc1 (stage 1 with the pose-hand-point degradation) beat mg3 on every held-out render metric, but the
owner's hands-v1 comparison video showed hand interactions collapsing at the chest in every system, hands held up
during dropouts, and wiggle. Analysis (same model on synthetic vs real input): arm errors 2.5x worse on real
landmarks; synthetic hand inputs 3.8x jumpier than real (white wrist noise vs real drifting errors) and 13% too
small; synthetic hand loss independent of the pose while real loss is 40% for edge-on palms vs 7% facing; the
anti-jitter term about 1% of the loss; jc1's fingers on interactions 13.6 deg vs p3's 9.4.

**Data**
- Key-pose interactions (`hands/keyposes.json`, 22 poses authored from the owner's recording) as a choreography
  event (`pairs.keypose_event`, weight 5: about a quarter of the events), refined IK; rendered set
  `m4/renders/keypose1` (12 x 20 s, real Holistic): seq00-07 train, seq08-11 interaction evaluation.
- Thumb solver from the base joint in all pools (`hands/motion.py`).
- New pools: hand `m4/pool4`, merger `merger/pool5`.
- Hand observations (`hands/observe2.py`, `realistic`): errors drift (0.95 per 0.1 s) instead of white wrist noise,
  palm seen 0.97x (not 0.85x), shape noise x1.5 (`joint/handcal.py`: matches the renders within ~20%); hand loss from
  the pose (`joint/losscal.py`: two-state chain, onset and stay chances from palm facing, finger pointing, apparent
  size, the hands' gap, speed; 40% / 29% / 19% / 13% lost from edge-on to facing vs 40 / 27 / 22 / 7 on the renders).
- Arm landmarks (`gpugen/posehands.degrade_arms`): bent elbows seen straighter (gain 0.62-0.87) and drifting
  upper-arm / forearm direction errors; upper arm 15.8 deg vs 15.3 real, forearm 28.4 vs 26.1, elbow bias -20 vs -19.
- Real render sequences in the mix (`joint/renderdata.py`, 65 sequences, share 0.15 of the steps).

**Model and loss**: hand tokens' own estimate as an explicit head input (`--hand-input`); strong anti-jitter terms on
all points and on the fingertip-relative vectors, lever-weighted (`--fast`, `losses.W_FAST_X`, `W_FAST_REL`).

**Evaluation and selection**: fingers (deg), hand-to-hand distance, wrist error while a hand is lost inside the image
and the jump at a loss onset; an interaction set (keypose1 seq08-11) added to the selection score.

**Schedule**: body encoder jb3 and hand encoder jh2 re-pretrained on the new data; pilots fa (all on), fb (no real
renders), fc (no arm calibration), fd (no strong anti-jitter), 2000 steps each, a component dropped if its ablation
beats fa by more than 3 score points; long run fz1 (stage 1, 10000 steps) and fz2 (stage 2 rollouts, 1200 steps);
held-out and interaction evaluation against base, p3 alone, mg3 and jc1; hands-v1 2x2 comparison video.


### Final run results (2026-11-26, overnight)

Pools `m4/pool4` (639 + 48 sequences) and `merger/pool5` (643 + 48); encoders jb3, jh2. Pilots at 2000 steps (score,
lower is better): fa (all on) 199.0 (lag 115 ms, wiggle 0.68), fc (no arm calibration) 191.8, fd (no anti-jitter)
189.2 (lag 60 ms, wiggle 1.26), fe (anti-jitter at 40%) 189.2 (lag 90 ms, wiggle 0.91); fb (no real renders) failed
(NaN gradients from the anti-jitter RMS at a constant output; fixed with an epsilon and a non-finite-gradient guard,
b5f8e82). fe and the lag-aware choice (0.5 points per ms above 50 ms) were added during the run, after fa showed ~100 ms
extra lag at full anti-jitter strength. Long-run flags: real renders 15%, no arm calibration, no anti-jitter term.
fz1 (stage 1, 10000 steps): best at step 7000 (score 159.6). fz2 (stage 2 rollouts, 1200 steps): wiggle up (2.0), no
better score; its best is fz1's weights.

Held-out renders, lever 0.5 (base / p3 alone / mg3 / jc1 / **fz1**): hand direction 24.9 / 21.7 / 34.9 / 26.5 /
**18.3** deg; palm 20.6 / 21.0 / 24.3 / 23.3 / **20.1**; twist 0.44 / 0.59 / 0.28 / 0.31 / 0.35; lag 70 / 70 / 100 / -10 /
**10** ms; wiggle 2.09 / 1.71 / 2.00 / 1.91 / **1.53** (truth 0.33); fingertips 11.55 / 11.50 / 11.95 / 11.47 / **9.15** cm;
between the hands 11.7 / 11.5 / 11.4 / 10.6 / **8.1** cm; hand distance 10.1 / 10.1 / 6.4 / 7.7 / **4.8** cm; fingers 7.5 /
7.5 / 7.4 / 10.4 / 9.6 deg; no drift. Interaction set (keypose1 seq08-11): p3 alone vs **fz1**: hand direction 19.6 vs
**13.0**, palm 35.2 vs **19.6**, twist 0.42 vs **0.72**, fingertips 13.2 vs **8.6** cm, between the hands 11.1 vs **5.8**,
hand distance 8.2 vs **3.3**, wrist error with the hand lost 18.1 vs **8.1** cm, fingers 9.4 vs **9.2** deg.

Open: on the owner's hands-v1 video all systems (fz1 included) still show the hands together at the chest in the
interaction segments, although fz1's own output keeps them 15-33 cm apart (75-85% of MediaPipe's pose wrist
separation): likely the avatar conversion (rotations onto AvatarSample_F without relational retargeting), to be
checked. Twist on the held-out set (0.35) still below p3 alone (0.59); held-out fingers 9.6 vs p3 7.5; wiggle 4.6x the
truth's; the lever is inactive without the anti-jitter term.

### Diagnosis on the owner's video (2026-11-26)

The "hands too close / too high at the chest" on hands-v1, checked step by step (scripts in the session scratchpad;
tools `tools/joint/perfect_inputs.py`, `mhr_video.py --seq/--outputs/--body`, joint positions saved for skeleton overlays):
- Synthetic clip (keypose1/seq09): fz1 on perfect landmarks is close to the truth; on MediaPipe's landmarks the error is
  the input, not a continuous bias.
- Not coverage: the recording's arm configurations sit as close to the training data as held-out renders do.
- Framing: the owner sits close (shoulder span 0.39 f-units; 96% of frames in the closest 11% of training framing,
  renders 0.8%). Perfect landmarks at that framing: no narrowing. Renders re-cut to the owner's framing (`m4/renders/close2`,
  camera fitted to the real nose / shoulder positions, fx 0.65): fz1's hand gap 0.98 x truth; MediaPipe's 3D wrist gap
  1.19 x truth there, which reproduces the recording's model/MediaPipe ratio (0.82 vs 0.81). That ratio was never
  evidence of narrowing. (`m4/renders/close1`, tighter and from below, overstated MediaPipe's breakdown.)
- Focal length (perfect landmarks, fx 0.40-1.00 at the real framing): the model infers the distance within 1%; hand gap
  1.06 (wide) to 0.95 (narrow lens).
- Display body: the same rotations on the 72 training bodies give a hand gap of 0.75-1.30 x truth, almost entirely set
  by the forearm/upper-arm ratio. The owner's proportions from MediaPipe's landmarks (corrected on close2 for the
  perspective warp, x1.33 / x1.28): upper arm / shoulder width 0.84, forearm 0.86 (training median 0.85 / 0.82). MHR's
  mean body (used for the overlay and the earlier MHR video) has 0.73 / 0.77: drawn on the owner's estimated
  proportions, the hands land on the real hands. Most of the visible error was the display body.
- Remaining model errors, reproduced on renders:
  - shoulder joints ~10% too narrow (13% on the recording);
  - root depth drifts +-10-15% while the true distance is fixed, following arm pose and hand detection;
  - camera pitch underestimated (renders 13-32 deg down, estimated 10-17; recording 11).
  Swapping the truth into fz1's output on renders: true depth or no drift makes the body points' screen error worse
  (8.1 -> 9.8 / 8.5 cm), true collarbones make the hand screen terms worse (11.7 -> 12.3, pair 9.8 -> 11.0): both are
  compensations the screen-space loss rewards. The whole true root cuts the body screen error to 5.0 cm (root
  sideways/vertical error).
- Training data: true root depth is almost static (1.5 s windows: median 0.2 cm, 8% of body crops move > 5 cm, the
  interaction pool never); the drift is not learned from motion.
- Also seen: the synthetic MediaPipe proportions don't depend on distance (forearm / upper arm 1.05-1.07), real
  MediaPipe reads 0.91 far and 1.00-1.04 at the owner's framing.

### Next run: loss changes (owner 2026-11-26)
- **Body depth strict:** a heavy penalty on depth movement against the truth's movement (change of model depth minus
  change of true depth, several lags, e.g. 0.1 / 0.5 / 1.5 s, relative to the distance) for the root and the torso chain
  (spine, neck, head, shoulder joints), plus a higher per-frame root depth weight. Still poses cost the full penalty;
  sequences that really move keep their depth motion free. `[USER]` 2026-11-26
- **Arms: (a) no new depth term**, elbows/wrists/hands stay governed by the screen-space terms as now. `[USER]` 2026-11-26
  - **Flagged for review `[OPEN]`:** (b) also lower the depth component of the elbow and wrist 3D position loss (e.g. to
    half). Tradeoff: the avatar is seen from a level camera, not the webcam's, so arm depth errors show there; hand-body
    contacts depend on depth.
- **Shoulder joints anchored:** a higher 3D position weight on the shoulder (upper-arm) joints and/or more weight on the
  shoulder points in the screen term. Today the screen term averages 23 points (7 body, 8 per hand) and the pair and
  fingertip terms use only hand points, so narrowing the shoulders costs on 2 points and pays on 16 (swap test: true
  collarbones leave the body points level, 8.11 -> 8.07 cm, and worsen the hands, 11.7 -> 12.3, pair 9.8 -> 11.0). With
  body depth held, the model would lean harder on this route. `[USER]` 2026-11-26
- Before deciding on a fix for the root's sideways/vertical error, find out why it is off. `[CLAUDE]`
- **Pilot first:** the new weights checked against the current loss scale with a short pilot. `[USER]` 2026-11-26
- **Close framing in the data:** renders at the owner's framing (as `m4/renders/close2`: camera fitted to the real
  nose / shoulder positions, fx 0.65, looking down) in the training render mix and the evaluation set, and more close,
  steep cameras in the generator's sampling. `[USER]` 2026-11-26
- **Camera tilt (up):** fz1 follows the true tilt with a gain of 0.46 (27 render clips, true -1..35 deg down: model =
  0.46 x true + 5.3 deg; 25-35 deg reads 11 deg too flat). Proposal: the steeper close cameras above, a higher `up`
  weight if the gain stays low in the pilot; whether vspark applies `/MT/Up` to be checked. `[USER]` 2026-11-26
- **Twist:** first a diagnostic: twist gain of the auxiliary hand head (from the hand tokens) vs the main output on the
  held-out set. Aux good, main poor -> the trunk discards it: tie the forearm/wrist twist to the hand estimate (e.g. the
  main output as a correction of the aux twist) or add a twist-specific loss. Aux poor too -> the frozen hand encoder
  lacks it: twist in its pretraining, or unfreeze at a low learning rate. `[USER]` 2026-11-26
- **Lever-scaled smoothing:** the anti-jitter weight scales with the lever (strong at the smooth end, off at the
  responsive end), so the lever trades lag for smoothness instead of being inactive; lever check (lag and wiggle at 0
  and 1) in the pilot. `[USER]` 2026-11-26
- **Frame-level jitter term:** penalize only the top band, the frame-to-frame zigzag (each frame's deviation from the
  midpoint of its neighbours, excess over the truth's), which is what the wiggle metric measures; the 2.5 Hz high-pass of
  the final run reached into real motion and cost ~100 ms of lag. Active at every lever setting (small at 0); the
  2.5 Hz term only toward the smooth end. `[USER]` 2026-11-26

### Next run: implementation (2026-11-26)
Diagnostics first (fz1):
- Twist: the auxiliary hand head (from the hand tokens) has twist gain 0.51 vs the main output's 0.35 on held-out
  (fingers 8.0 vs 9.6 deg; interaction set 0.75 vs 0.72, 7.4 vs 9.2 deg): the trunk drops what the hand tokens know.
  -> `--hand-residual`: the main wrists (global rotation) and fingers are corrections on top of the hand head's estimate
  (identity / zero at init). Piloted against no residual.
- Root: sideways / vertical errors small (held-out median +0.4 / +2.1 cm, close2 -2.9 / +0.2 cm); the big root error is
  depth (held-out +22 cm median, +33 cm with the hips out of view): covered by the body depth terms, no separate fix.
Code (`joint/losses.py` NEXT, `joint/train.py` flags):
- `--next`: depth movement of root + torso chain beyond the truth's at 0.1 / 0.5 / 1.4 s lags, relative (x20); root depth
  error, relative (x5); shoulder (upper-arm) joints relative to the chest in 3D (x10); extra up term (x2); frame zigzag
  beyond the truth's on all points and fingertip vectors (x40, times 0.25 + 0.75 (1 - lever)). `--next-weights` JSON
  overrides. Loss-scale probe on fz1 (training batches): +1.35 on a loss of 3.96 (general cameras), +1.6 on 4.73 (close);
  depth movement 0.43-0.54 > screen 0.31-0.37; fingertip 2D (1.1-1.5) stays the largest term.
- `--lever-smooth`: the 2.5 Hz anti-jitter terms weighted (1 - lever)^2 (lever 0 = calm) instead of 0.5 + 1.5 (1 - lever).
- `--p-close`: share of webcam-close generator cameras (`geom.sample_desk_camera`): measured shoulder span 0.28-0.46
  (median 0.37), shoulders v 0.44-0.54, looking down 10-46 deg (median 25); wrists in frame 25% (body motion keeps the
  hands low; the hands-in-front data comes from the pool and the close renders).
- Close renders: `m4/renders/close3` (training mix via `renderdata.TRAIN_SETS`): 32 new clips (pairs keypose / pairs /
  hands, seeds 41-43) re-cut at random close framing (`tools/joint/close_framing.py`); `close2` (owner's framing, 9
  clips) is evaluation only (`renderdata.CLOSE_EVAL`, `eval --sets close`, logged during training as `close_*` and in
  the score like the interaction set).
- Metrics (`JointEval.body_metrics`, logged as `sel_*` / `close_*`): depth drift and bias, shoulders vs chest (3D),
  on-screen shoulder width, tilt gain. fz1: close2 drift 6.9%, bias -3.3%, shoulders 4.0 cm, on-screen width 0.92, tilt
  gain 0.05; selection set 5.9%, +17.4%, 3.0 cm, 0.83, 0.41.
- Overlay tooling: `mhr_video.py --body` (owner's estimated proportions `data/joint/calib/owner_body_scale.npy`),
  `render_blender.py` with `MT_TRANSPARENT=1`, `tools/joint/webcam_overlay.py`.
- Launcher `tools/joint/next.sh` (resumable): close3 sources and renders; pilots na (all), nb (no hand residual), nc
  (depth / shoulder weights halved), nd (no 2.5 Hz term) at 2000 steps, two at a time (3090 shared with the owner's
  servers, 4060); an option changes if its pilot beats na by > 3 score points; long run nz1 (10000 steps); evaluation
  (held-out, interaction, close; nz1 vs fz1), the webcam overlay and the avatar video.
