# Plan: live tracker switch (mg3, M1 lifter, s2h, nz2b, deterministic)

> Branch: `feature/tracker-switch` (off `feature/algo-tracker`) · Status: in progress (2026-11-29)

## Goal

vspark can switch live between trackers: the merger `mg3` (today's default), the M1 lifter alone, the joint models
`s2h` (step750) and `nz2b` (best), and the deterministic tracker (`mtcore.algo`). Owner decisions 2026-11-29: all
five; a live dropdown (stdin command, camera keeps running), not a restart.

## Constraints

- One model interface in the service: `step(t, obs) -> (bones, conf, present, root, up)`, as `LiveMerged` and the
  `--no-merger` lifter wrapper already have. All trackers end in MHR local rotations (the 23 `OUT_JOINTS`) + MHR
  finger parameters, then `LifterPose.mhr_globals` -> VRM bones, retargeting (`relretarget`) and VMC unchanged.
- Runtime stays torch-free (onnxruntime + numpy): the joint models go out as ONNX, their own-output feedback loop
  (`mttrain.joint.eval.rollout`) and history sampling are ported to `mtcore`.
- Latency: the service runs at 10 fps by default; each tracker must fit the frame budget on one core
  (deterministic tracker: 184 ms/frame at the start of this work, target <= 30 ms).
- Release: runtime zip grows by the added models; vspark pins `MOTIONTRACKER_RUNTIME`, bump in the same session.

## Files in scope

- `core/src/mtcore/algo/` - speed (partial FK, solver stop, fewer arm starts); `LiveAlgo` adapter.
- `core/src/mtcore/joint_live.py` (new) - `LiveJoint`: raw inputs, history, feedback loop, ONNX session.
- `train/src/mttrain/joint/export.py` (new) - ONNX export + parity check against `rollout`.
- `service/src/mtservice/cli.py` - tracker registry, `--tracker`, stdin `{"cmd": "tracker", "name": ...}`, `ready`
  lists `trackers` and the active one, a `tracker` event after each switch.
- `tools/release/` - bundle the added models.
- vspark (`../vspark`): a tracker dropdown in the Learned Tracking behaviour; pin bump.

## Out of scope

Retraining, new models, merging the joint-model / algo branches' research code beyond what the runtime needs.

## Approach

1. Deterministic tracker speed (owner: "then start the speedup"), quality checked on the held-out renders.
2. `LiveAlgo` (deterministic tracker -> locals + fingers -> VRM), offline parity vs `tools/algo/run.py`.
3. Joint model ONNX export and `LiveJoint`; parity vs `rollout` on hands-v1 (max angle difference).
4. Service registry + stdin switch; models loaded on first use, kept loaded.
5. vspark dropdown; release; pin bump (merge to `main` via PR, with the owner).

## Acceptance / verification

- Each tracker's live output matches its offline runner on hands-v1 (fed through `--video`).
- Switching while running: no crash, next frame from the new tracker, `tracker` event answered.
- Per-frame model time per tracker in the `status` event within the 10 fps budget.
