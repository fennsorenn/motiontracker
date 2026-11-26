# hands (`mttrain.hands`, M4 learned hand model: WIP)

Location: `train/src/mttrain/hands/` (part of the `train` uv project, `modules/train.md`). Learned hand model: MediaPipe hand landmarks → finger parameters (MHR's finger joints) and, in v2, each hand's orientation and position in the camera frame. Plan, numbers and open items: `plans/m4-hand-model.md`; decisions `PLAN.md` §5.6. Data, renders and runs live in gitignored `data/m4/` (`pool/`, `calib/`, `renders/`, `runs/<name>/`).

Status (2026-11-13): v1 single-hand model (`h1`, `h2`), v2 pair model (`p2`) and v3 pair model (`p3`) trained and evaluated on renders; combination onto the body model's arm done offline (`wrist`). v3 (counting, rests, body contact, detector scores) implemented, see "v3" below. Not yet in the live runtime (`service/`, `modules/service.md`). Results for p2: plan section "Pair model p2".

Key poses (2026-11-25/26, merged into `feature/joint-model`): 22 hand-interaction key poses authored by eye from the owner's hands-v1 recording, used as a choreography event for the joint model's training data (`modules/joint.md`). See "Key poses" below.

## Shared building blocks
- `skeleton`: MHR hand skeleton, MediaPipe's 21 points ↔ MHR joints, finger parameters, FK. Canonical hand = MHR's left hand; right hands are mirrored across x (one model for both).
- `motion`: procedural finger motion (gesture library, coupled random poses, holds, minimum-jerk transitions, tremor, taps).
- `stage`: hands-in-use arm choreography by IK for rendered single-hand sessions (`render prepare --hands`).
- `pairs`: two-hand interaction choreography (palms, steeple, tap, count_on_hand, rub, clap, cross, occlude, approach, palm turns, wrist bends); used for renders (`render --pairs`) and the v2 pool.
- `collide`: interpenetration check on MHR's own collision capsules (arm vs body, hand vs hand); since v3 also an exact body mesh distance (`BodyMesh`).
- `relax`: mild collision physics on authored motion (differentiable `collide` capsules through `gpugen.fk.MhrFK`, pull back to the intended pose).
- `keysheet`: review sheets and clips of interaction key poses (Blender, two views), for owner review before rendering whole sets.
- `keyposes` / `keyposes_data` / `keyposes.json`: hand-authored two-hand key poses matched by eye to the owner's hands-v1 recording (2026-11-25), see "Key poses" below.
- Input features: `mtcore.hand_features.canonical` (shared with the runtime; `modules/mtcore.md`).

## Calibration on rendered hands (what the synthetic observations reproduce)
- `calibrate`: MediaPipe world landmarks vs truth in the canonical palm frame (bias, noise, mirroring, detection rate) → `--json` for `observe`.
- `imagecal`: image-space landmarks → camera-frame hand orientation vs truth (Holistic or Hand Landmarker via `--landmarks`).
- `failures`: identity swaps, doubled hands, palm/back flips per detected hand.

## v1: single-hand model
`pool` (procedural finger sequences) → `observe.Observer` (synthetic MediaPipe observations) → `model.HandNet` (8 frames at 10 Hz → finger parameters) → `train` → `evaluate` (finger segment directions in a palm frame vs truth; `--system ported|<ckpt>`) / `infer` (`LearnedHands`, poses with learned fingers for avatar videos).

## v2: pair model
- `pool2`: posed two-hand sequences (arms + fingers, from `pairs` or `stage`) with the body landmarks the GPU generator needs. `--name <stem>` writes a shard; `--merge <stems...> --name <out> --n 0` merges shards (no generation; `--n` is required, so pass 0).
- `observe2`: synthetic observations of both hands (image and 3D landmarks, camera) with flips, swaps, doubled and lost hands, more when the hands are close; mixed over both detectors with no detector flag. Passes camera-frame truth points as `truth["cam"]`.
- `model2.PairNet`: both hands' recent history → the own hand's fingers, orientation and position; runs once per hand, the right hand as the mirrored scene, one set of weights.
- `train2 --name <run>`: orientation target is the true 3D palm frame in the camera frame (since p2).
- `evaluate2 <set> --ckpt <run>/best.pt [--landmarks landmarks.jsonl|landmarks-hl.jsonl]`: fingers and camera-frame orientation against exact truth.

## Combination onto the body model (`wrist`, merger stand-in)
To be replaced by the learned merger (WIP, `modules/merger.md`), whose base pose is this combination done in the body model's frame (`merger.batch.combine`).
`HandOrient` chains the pair model's palm frame (camera frame) → body model frame (`lifter_pose.R0`) → MHR wrist via the rest palm frame → VRM hand global via `MhrToVrm` (`q_rest_inv`, `D`; `mtcore.convert`) → local to the body model's `lowerArm`.
- `twist_to_forearm=True` (default since 2026-11-16, commit eee0b04): the hand's twist about the forearm goes onto the lower arm (overriding the body model's), the hand keeps only the swing, per the owner's wrist-roll rule (`PLAN.md` §3.10, `modules/mtcore.md` convert). `False` puts the whole rotation on the hand. Until 2026-11-16 it was off because it put the lower arm 129 deg off the rendered truth; that came from the `MhrToVrm` forearm twist bug (fixed in v0.1.1, 43347af), not from the hand model.
- p3 on pairs2 (Holistic landmarks, fixed truth), median angular error in deg, all frames (both hands detected):

| system | lowerArm world | hand world | hand local |
|---|---|---|---|
| m1-v10 | 53.2 (55.4) | 64.3 (68.2) | 30.8 (30.6) |
| p3, twist on hand | 53.2 (55.4) | 53.9 (55.6) | 39.4 (42.0) |
| p3, `twist_to_forearm` | 58.6 (63.5) | 53.9 (55.6) | 29.7 (29.7) |

- Hand Landmarker excluded from that rerun: pairs2's `landmarks-hl.jsonl` holds only left hands and p3's confidence there is ~0.01. Open: every system is 50-65 deg off in world orientation (lower arm and hand); not investigated.
- Bends beyond `MAX_BEND_DEG` (100) after removing the forearm twist are rejected (likely palm/back flip): the body model's hand is kept.
- `pair_track` / CLI: `python -m mttrain.hands.wrist <ckpt> <landmarks> --body <poses> --out <out> --avatar <name> [--no-wrist]` writes a pose track with learned fingers and (unless `--no-wrist`) learned hand orientation. Since v3, no hold: the result blends to the body model's hand by the pair model's confidence (rotation scale).

## v3 (implemented, 2026-11-13)
Training data for counting, off-screen rest and body contact, plus a per-hand detector score input; run `p3`. Numbers: plan sections "v3 progress" and "Pair model p3" in `plans/m4-hand-model.md`; decisions `PLAN.md` §5.6 (v3).
- `motion`: independent per-finger poses, thumb-first counting, counting routines, `relaxed_pose(flat=)`.
- `stage`: rest episodes (`p_rest`; rests incl. hanging beside the chair; `with_rest` weights, `fix_rest`, clear callback).
- `collide`: `BodyMesh`, exact signed point-to-triangle distance to MHR's skinned mesh with the arms removed; `set_pose(m, sides)` can keep the other arm so a hand can rest on the other hand; `closest` / `normal` / `smooth_normal` / `surface`; `closest_on_triangles`. `seg_closest` fixed (it measured to capsule start points only).
- `pairs`: body contact events (thighs, lap_folded, belly, chest). `contact_spec` places the palm heel first and lays MHR's palm surface on the skin chord (measured palm pads); `settle` drops the palm pads onto the skin after the arm IK; `drape` / `drape_thumb` / `curl_thumb_tip` for fingers; `resting_hand`; `fix_rest` keeps rest arms out of the body; relaxed elbow cost; `thigh_elbow` (forearms along the thighs for folded hands); `knees_together`; mesh checks `mesh_clear`, `mesh_clip_frames`; per-event style dict.
- `relax`: body mesh penalty (`Relaxer.mesh`), keeps hands out of the body mesh.
- `keysheet`: `--wide`, `--knees-together`, `--prefer-pass`, level side view, palm pad diagnostics.
- `pool2`: `stage_sequence`, rejects sequences with mesh clipping, `--dir`, resumable (partial files; `--fresh` restarts).
- `scorecal` (new): calibrates the detector score per detector and state on renders (Holistic pose visibility of the wrist/hand points, Hand Landmarker handedness score).
- `observe2` / `model2` / `train2`: detector score input slot (synthesized from `scorecal`), out-of-view hands trained, confidence outputs; `train2 --resume`.
- `wrist`: confidence blend to the body model's hand, no hold.
- `evaluate2`: per-finger, out-of-view and model-scale reporting.
- Render tools: `tools/render/handlandmarker.py` stores scores and is resumable; `render_blender.py` resumes per frame; `render.py prepare` is resumable. Avatar-video renders (`tools/avatar-video`) are not resumable yet.

Owner decisions on the way: the folded-in-the-lap pose stays at its best version although the top hand sits a fist's height above the leg (refine later); clipping correction data goes to the merger, not the hand model (deferred).

Merger support (2026-11-14, `modules/merger.md`): `pool2 --full` (full MHR parameter sequences) and `--no-tremor`; `HandMotion` tremor flag; `observe2.PairObserver` optional camera (shared with the body observation); `evaluate2.LearnedPair` exposes raw outputs (`raw`, `lost`, `score`).

## Key poses (hand-authored, 2026-11-25)
Owner decision 2026-11-25: hand-on-hand contact comes from key poses authored by eye against the owner's recording (physics is unrealistic, no permissive dataset has it). Used by `pairs` as the `keypose` event since 2026-11-26 (see "Joint model support" below).
- `keyposes_data.POSES`: 22 poses (prayer, steeple high / index lifted / low, right index on each left fingertip, rub x2, clap open / closed, crossed hands x2, one hand in front of the other, right hand on the left palm, index fingers apart / touching, three finger shapes). Authored as finger curls and spreads plus, per hand, direction, palm normal and one anchored hand point; a contact's second hand relative to the first hand's solved points; `touch` bends single fingers the last bit onto the other hand. `REVIEW` holds the by-eye verdict (good / approx / poor) and what does not match. Revised 2026-11-25 after the owner's review of the sheet (steeple, rub/clap thumbs and arms, hooked thumbs on the crossed hands, closed fingers, elbows out on the finger shapes); per-hand `elbow` hints place the elbows.
- `keyposes.Author`: solves them on the reference body (MHR template body, seated). Its IK repeats `choreo`'s step (one call stops about 2 cm short), holds the clavicle near rest (free, it shrugs to its limit), and starts from several arm poses (rest, the other arm mirrored, a named `seed` pose, twisted arms) because the solver can end in a flipped wrist.
- Diagnostics: capsule overlap (`collide`), skin distance between the hands on MHR's mesh (deepest penetration, gap at each declared contact), anchor and palm direction miss, wrist angles. Capsules read fingertip-on-fingertip contact as about 1 cm overlap; the skin measure is the one to trust there.
- `python -m mttrain.hands.keyposes --out <dir> [--only ids] [--cols 2] [--write] [--video <session video>]`: review sheet (source frame | render from a webcam-like camera | view from above, labels with the diagnostics) and, with `--write`, `keyposes.json` (authored fields as `pairs.PairChoreo` key specs in the body frame + solved MHR parameters; `keyposes.specs(pose, frame)` turns an entry into `_solve` specs for any body). Frames and sheets live in `data/m4/keyposes/` (never in git).
- Second pass (2026-11-25, owner): thumbs are solved by `Author.solve_thumb` (reach from the base joint thumb0/thumb1 = carpometacarpal; thumb2 = MCP and thumb3 = IP stay slightly flexed, never bent back; `motion.solve_thumb` had bent MCP/IP back to their limits with the base still). Steeple, rub and clap poses are built by `Author.steeple` (the owner's construction: mirror-symmetric hands pressed flat at the midplane, roots pulled apart by tilt/yaw/roll, fingertips kept on the midplane; `slide`, `apart`, `release` for rub, open clap, lifted index). `--closeups` writes per pose `<out>/<id>.png` (source crop | same window rendered | from above) for independent grading; `match` is no longer set by the author.
- Limits found: MHR's forearm twist limit (lowarm_twist 1.0) leaves palms 15-35 deg short of facing the camera with the hands raised, and about 20 deg short of fully up; hands pointing forward-down with the palms together need the wrists bent back beyond the 80 deg `pairs` allows; MHR's thumb bases are rigid (pressed palms overlap there by about 1 cm); finger joints bend back at most 45 / 11 / 6 deg (knuckle / middle / end joint).

## Joint model support (2026-11-26, branch `feature/joint-model`)
Changes made for the joint model's final run (`modules/joint.md`; numbers in `plans/m5-joint-model.md`, "Final run"):
- `pairs`: `keypose` event (`keypose_event`): poses of one `keyposes.json` group (grouped by their source `segment`) in a row, chained per group by `KEYPOSE_CHAINS` (`alternate`: rub forward/back, clap open/closed; `walk`: neighbouring poses; otherwise 1-2 random poses), shifted by `KEYPOSE_JITTER_CM` and with finger noise `KEYPOSE_FINGER_SD`; weight 5 (about a quarter of all events, oversampled on purpose); a contact kind (retried with slack); refined IK (3 passes). Variant logged as `keypose:<group>`. Rendered set `m4/renders/keypose1` (12 x 20 s, real Holistic): seq00-07 train the joint model (`joint.renderdata`), seq08-11 are its interaction evaluation set.
- `motion`: the thumb solver reaches from its base joint (carpometacarpal), as `keyposes.Author.solve_thumb`; it no longer bends MCP/IP back to their limits. Applies to every pool built since (hand `m4/pool4`, merger `merger/pool5`).
- `observe2.PairObserver`:
  - `realistic` (off by default): hand errors drift (AR(1), 0.95 per 0.1 s) instead of white wrist noise, apparent palm size 0.97x of the truth (not 0.85x), shape noise x1.5; calibrated with `joint.handcal` against the renders (`data/joint/calib/handcal.json`).
  - `loss_model` (default none): pose-dependent hand loss, a two-state seen/lost chain whose onset and stay chances are logistic in palm facing, finger pointing, apparent size, the hands' gap and wrist speed; fitted by `joint.losscal` (`data/joint/calib/handloss.json`), converted to any frame interval. Out-of-image hands are always lost.
- Both are opt-in, so p3's training data is unchanged unless they are set.

## Extending
- Anything inference needs must stay in `mtcore.hand_features` so training and the runtime cannot diverge.
- New detector effects: measure them first (`calibrate`, `imagecal`, `failures`) on renders, then add them to `observe`/`observe2`.
- New interaction moves go into `pairs`; check them with `collide` and `keysheet` before rendering a set. New hand-on-hand contacts: author them as key poses (`keyposes_data`, `--write` to `keyposes.json`); the `keypose` event picks up every segment group in the JSON; a group that needs a specific order gets an entry in `pairs.KEYPOSE_CHAINS`.

## Open
See the plan ("Pair model p2" Open, "Pair model p3"): occlude/wrist/turn acceptance, finger fixes and the single-hand finger regression in p2 (p3 level on hands2), forearm twist convention, Hand Landmarker runtime option, runtime integration. From p3: Holistic fingers worse than p2 on pairs3; out-of-view finger truth inconsistent between generators (pair sequences start flat, stage rests relaxed); folded-lap pose refinement; clipping correction in the merger; resumable avatar-video renders.
