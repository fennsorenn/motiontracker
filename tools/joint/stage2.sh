#!/usr/bin/env bash
# Stage 2 pilot (owner 2026-11-28): own-output rollouts from nz2b. Diagnosis the same day: nz2b's hand rotation lag
# comes from the fed-back pose and the hand history together (synthetic clips: 107 ms with both, 19 ms without
# feedback, 41 ms without hand history; the feedback makes the error worse even in-distribution) -- the model was only
# ever trained teacher-forced (stage 1), never on its own late output.
# nz2b's exact settings (zigzag off, close data on, lever-smooth, fast, hand input + residual), --init nz2b/best.pt,
# stage 2 defaults (8 sequences x 10 s, truncated backpropagation every 2 s), every evaluated step kept.
# Afterwards per kept step: mhr_video.py + real_metrics.py on hands-v1 and seated-v1.
# Resumable: markers in $LOG/done/, the training resumes from last.pt.
#   MT_DATA=... [NAME=s2a STEPS=2000 EVAL=250 GPU=cuda:1 LR=5e-4 INIT=nz2b/best.pt EXTRA=...] tools/joint/stage2.sh
# s2a (LR 5e-4 -> 2.5e-4 effective) drifted: own-rollout loss up 6 records in a row, score 177 -> 197 by step 500.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MT_DATA:?set MT_DATA}
NAME=${NAME:-s2a}
STEPS=${STEPS:-2000}
EVAL=${EVAL:-250}
GPU=${GPU:-cuda:1}
LR=${LR:-5e-4}  # train.py halves it when initialising from a checkpoint
INIT=${INIT:-nz2b/best.pt}
EXTRA=${EXTRA:-}
LOG=$DATA/joint/stage2/$NAME
mkdir -p "$LOG/done"
GUARD=${GUARD:-/home/fennsorenn/projects/motiontracker/tools/guarded-run.sh}
CAL=$DATA/joint/calib
RUNS=$DATA/joint/runs
PY=$ROOT/train/.venv/bin/python
LM1=$DATA/videos/hands-v1-full/face.landmarks.jsonl
LM2=$DATA/videos/seated-v1-fingers/runtime.landmarks.jsonl
export MT_DATA
say() { echo "$(date +%T) $*" | tee -a "$LOG/stage2.out"; }
done_() { [ -f "$LOG/done/$1" ]; }
mark() { touch "$LOG/done/$1"; say "$1 done"; }
guard() { "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- "$@"; }

if ! done_ train; then
  extra=(); [ -f "$RUNS/$NAME/last.pt" ] && extra=(--resume)
  say "$NAME start ($GPU, $STEPS steps)"
  (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" -m mttrain.joint.train --name "$NAME" --stage 2 --steps "$STEPS" \
     --init "$RUNS/$INIT" --eval-every "$EVAL" --keep-ckpts --lr "$LR" $EXTRA \
     --pose-hand-calib "$CAL/posehands.json" --hand-loss "$CAL/handloss.json" --pool "$DATA/merger/pool5" --hand-input \
     --hand-enc "$RUNS/jh2/best.pt" --body-enc "$DATA/m1/runs/jb3/best.pt" --no-arm-calib --p-real 0.15 \
     --next --next-weights '{"zigzag": 0.0}' --p-close 0.3 --lever-smooth --fast --hand-residual \
     --device "$GPU" "${extra[@]}") >> "$LOG/train.log" 2>&1 || { say "$NAME FAILED"; exit 1; }
  mark train
fi

if ! done_ real; then
  ok=1
  for rec in hands-v1 seated-v1; do
    LM=$([ $rec = hands-v1 ] && echo "$LM1" || echo "$LM2")
    O=$LOG/real/$rec; mkdir -p "$O"
    for ck in $(ls "$RUNS/$NAME"/step*.pt | sort -V); do
      s=$(basename "$ck" .pt)
      [ -f "$O/$s/joints.npy" ] && continue
      (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" "$ROOT/tools/joint/mhr_video.py" "$LM" "$ck" "$O/$s" \
         --body "$CAL/owner_body_scale.npy") >> "$LOG/real.log" 2>&1 || { say "mhr_video $s $rec FAILED"; ok=0; }
    done
    (cd "$ROOT/train" && "$PY" "$ROOT/tools/joint/real_metrics.py" "$LM" $(ls -d "$O"/step* | sort -V) --json "$LOG/real_$rec.json") \
      > "$LOG/real_$rec.txt" 2>> "$LOG/real.log" || ok=0
  done
  [ $ok = 1 ] && mark real || say "real metrics FAILED (partial results kept)"
fi
say "all done"
