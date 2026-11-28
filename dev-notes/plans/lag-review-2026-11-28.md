# Hand rotation lag: autonomous iteration, 2026-11-28 (13:00-21:00)

Owner's brief (2026-11-28): fix the hand rotation lag without removing hand history; iterate autonomously until
21:00 over several training runs; the MediaPipe hidden-state work only if nothing helps.

All numbers on hands-v1 (the owner's recording, 10 Hz), lever 0.5, own-output rollout as live, measured with
`tools/joint/lag_window.py`:
- **win lag**: lag of the wrist rotation against MediaPipe's hand-landmark frame in the 53-58 s window (fast ~170 deg
  forearm rolls), left / right hand;
- **range**: p5-p95 of the wrist twist in that window (MediaPipe's own ~170 deg on the right is noisy);
- **lag**: the same lag over the whole recording;
- **jitter seen / lost**: median frame-to-frame zigzag of the wrist rotation (deg) with the hand seen / lost.
Score / render lag / twist: the training-time render evaluation (lower score is better).

## 1. Diagnosis (before the runs)

| nz2b, run-time variant | win lag | range | lag | jitter seen | jitter lost |
|---|---|---|---|---|---|
| as trained | 57/169 | 86/88 | 39/14 | 0.88/1.22 | 1.68/2.07 |
| no feedback | 39/17 | 109/108 | 19/2 | 1.51/2.05 | 5.30/8.56 |
| arm + finger feedback off | 37/16 | 106/105 | 18/2 | 1.48/2.05 | 5.36/8.34 |
| arm feedback only while that hand is lost | 37/16 | 106/105 | 18/2 | 1.51/2.06 | 1.73/2.61 |
| hand history off (current frame only) | 5/20 | 102/107 | 3/1 | 1.28/1.79 | 1.16/2.13 |
| hand history 0.1 s | 17/40 | 106/110 | 21/10 | 1.49/1.91 | 1.45/2.56 |
| hand history 0.2 s | 37/116 | 108/114 | 66/32 | 1.14/1.60 | 1.43/1.92 |

- Flips are not the cause (synthetic clips with 0/5/12% flips: identical lag).
- The lag is a lock-in between the fed-back pose and the hand history: on synthetic clips 107 ms with both, 41 ms
  without hand history, 19 ms without feedback; feedback makes the error worse even in-distribution. All joint models
  were trained teacher-forced (stage 1) only; fz2 (stage 2 on fz1, final run) was judged on the score alone.
- Even 0.1 s of hand history brings the lock-in back, so a shorter history is no middle ground at run time.
- Hand history off costs little on the synthetic sets (interaction set: better palm, tips, lost-hand wrist; close set:
  tips +10%, jitter +15%, loss-onset jump x2).

## 2. Stage 1 changes: no effect (the lag only exists in rollouts)

Fine-tunes of nz2b, 2000 steps, effective lr 5e-5: e0 control; e1 late fed-back truth (50% of sequences, up to
0.25 s); e4 always late (up to 0.3 s); e2 per-frame wrist velocity term + roll bursts.

| run | win lag | lag | jitter seen | jitter lost |
|---|---|---|---|---|
| e0 (control) step 2000 | 47/143 | 36/11 | 0.92/1.24 | 1.65/2.17 |
| e1 step 2000 | 44/133 | 33/11 | 0.95/1.31 | 1.69/2.38 |
| e4 step 500 | 47/153 | 35/13 | 0.96/1.32 | 1.71/2.35 |
| e2 step 500 | 122/203 | 103/26 | 0.74/1.03 | 1.66/2.01 |

- A velocity term per frame penalises the output's own jitter much more than its lag: it made the model smoother and
  later (e2 stopped). Replaced by a slow-band wrist term (`--wrist-slow`).
- Stage 1 feeds back the truth, so no stage 1 term sees the rollout lag.

## 3. Stage 2 (own-output rollouts) from nz2b

`tools/joint/stage2.sh` (nz2b's settings, 8 sequences x 10 s, truncated backpropagation every 2 s), every 250 steps
kept. New loss terms (stage 2 sees the rollout, so they act on the lag): `--wrist-slow` (slow band, < 2.5 Hz, of the
wrists' rotation error: lag counts, jitter does not) and `--lost-zigzag` (wrist zigzag beyond the truth's on frames
with the hand lost).

| run (init, flags, eff. lr) | step | win lag | range | lag | jitter seen | jitter lost | score | render twist |
|---|---|---|---|---|---|---|---|---|
| nz2b | - | 57/169 | 86/88 | 39/14 | 0.88/1.22 | 1.68/2.07 | 177.2 | 0.535 |
| s2a (nz2b, -, 2.5e-4) | 500 | 35/31 | 93/99 | 22/4 | 1.21/1.72 | 2.75/4.74 | 197.0 | 0.44 |
| s2b (nz2b, -, 2.5e-5) | 1000 | 39/68 | 100/101 | 24/7 | 1.11/1.64 | 2.75/4.03 | 179.0 | 0.545 |
| s2c (nz2b, lost-zz 30) | 500 | 58/137 | 84/84 | 44/13 | 0.86/1.23 | 1.27/1.86 | 185.9 | 0.435 |
| s2d (nz2b, lost-zz 30, slow 1) | 1000 | 43/107 | 87/89 | 37/11 | 0.94/1.27 | 1.28/1.72 | 182.4 | 0.445 |
| s2e (s2b, lost-zz 15, slow 1) | 250 | 44/99 | 93/97 | 32/10 | 0.98/1.37 | 1.75/2.50 | 179.9 | 0.535 |
| **s2g (nz2b, lost-zz 10, slow 3)** | 1000 | **35/64** | 96/105 | **25/7** | 1.06/1.53 | 1.72/2.55 | **176.8** | **0.58** |
| **s2h (s2g, same, +750)** | 750 | **34/61** | 100/109 | **24/7** | 1.11/1.54 | **1.54/2.44** | **176.1** | **0.58** |
| s2i (nz2b, lost-zz 10, slow 5) | 1000 | 32/60 | 96/102 | 24/7 | 1.10/1.58 | 1.74/2.75 | 178.8 | 0.535 |
| s2j (s2i, same, +500) | 250 | 32/57 | 97/104 | 25/7 | 1.10/1.56 | 1.66/2.70 | 181.5 | 0.545 |
| s2l (s2h, same, +300) | 150 | 32/63 | 99/112 | 23/7 | 1.11/1.56 | 1.63/2.38 | 176.6 | 0.595 |
| s2g + arm feedback only while lost (run time) | 1000 | 29/13 | 100/104 | 17/1 | 1.55/2.06 | 1.65/3.06 | - | - |

- The rising stage 2 training loss in s2a/s2b was the batch sequence (same seed: identical batches, identical loss
  curves at 10x different lr), not drift; s2a's high lr did degrade the score.
- The lost-hand term alone stops the lag reduction (s2c); with the slow-band wrist term it holds the lost-hand wobble
  near nz2b's while the lag falls (s2g, s2i). From an already de-lagged model it brings the lag back (s2e).
- Real recordings (`real_metrics`): s2g / s2h / s2i hands-v1 lag 16 / 15 / 16 ms (L/R ~24/7; nz2b 26, 39/14),
  seated-v1 5 / 5 / 4 ms (nz2b 12); wrist gap, shoulder width and depth unchanged.
- The stage 2 runs plateau at ~32-36 / 60-65 ms in the window (s2g step 750 = step 1000; s2i 750 = 1000).
- The left hand keeps ~25-40 ms in every variant (also with feedback or history off at run time: 37-39 ms, except hand
  history off: 5 ms); open.

Synthetic sets, lever 0.5 (dir / palm / twist / lag / wiggle / between the hands / fingers / lost-hand wrist):

| set | nz2b | s2g step 1000 | s2h step 750 |
|---|---|---|---|
| held-out | 18.5 / 19.9 / 0.48 / 50 / 1.05 / 8.18 / 9.4 / 9.97 | 17.6 / 19.1 / 0.49 / 30 / 1.16 / 7.53 / 7.9 / 10.35 | 17.7 / 19.1 / 0.51 / 30 / 1.14 / 7.54 / 7.9 / 10.35 |
| interaction | 12.0 / 22.0 / 0.72 / 15 / 0.93 / 5.80 / 8.3 / 5.36 | 10.9 / 15.3 / 0.71 / -5 / 1.00 / 5.43 / 6.6 / 4.85 | 10.8 / 15.4 / 0.71 / -5 / 1.00 / 5.37 / 6.6 / 5.32 |
| close | 14.1 / 17.4 / 0.74 / 80 / 1.04 / 6.33 / 6.2 / 4.43 | 11.2 / 14.3 / 0.81 / 75 / 1.12 / 6.35 / 5.6 / 4.57 | 11.1 / 14.4 / 0.85 / 80 / 1.14 / 6.44 / 5.6 / 4.47 |

s2j and s2l were still running at 21:00 (they finish on their own, with `real_metrics` per kept step in
`$MT_DATA/joint/stage2/<name>/`); both confirm the plateau at their last measured step. s2k was cancelled (could not
be evaluated in time).

## 4. Recommendation

- **s2h step 750** (`$MT_DATA/joint/runs/s2h/step750.pt`: nz2b + 1750 stage 2 steps, `--lost-zigzag 10
  --wrist-slow 3`, effective lr 2.5e-5) as the model to ship instead of nz2b, pending the owner's look at
  `$MT_DATA/videos/hands-v1-lag/nz2b-vs-s2h-750.mp4`: the window lag 57/169 -> 34/61 ms, whole-recording lag
  39/14 -> 24/7, seated-v1 12 -> 5 ms, best render score of all (176.1 vs 177.2), better on the synthetic interaction
  and close sets; costs ~25% more wrist jitter with the hand seen and ~+18% on the right hand while lost.
- Optional run-time "responsive" mode: arm and finger feedback absent while that hand is seen
  (`rollout(..., fb_off)` per frame; scratch implementation, not in the runtime yet): removes most of the rest
  (29/13 ms) for ~40% more jitter with the hand seen.
- Not reached: the left hand's residual ~25-35 ms; hand history off still gives the lowest lag (5/20 ms) at less
  jitter than any trained variant, and costs little on the synthetic sets (section 1), if the owner reconsiders.
- MediaPipe hidden states: not started (training changes helped). Survey: the live service, the recorder and the
  render pipeline all use MediaPipe Tasks, which hides tensors; a spike (`spikes/mp-depth-probe/`) shows how to
  read them with LiteRT (`experimental_preserve_all_tensors`), but palm detection, ROI tracking and the 144 render
  sequences would have to be redone through it.
- Process notes: s2a was stopped on a misread (the rising loss was batch order); stage 1 changes can't see the
  rollout lag; per-frame velocity terms act as anti-jitter.
