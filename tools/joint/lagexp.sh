#!/usr/bin/env bash
# Lag experiments queue (2026-11-28, owner away: iterate autonomously until 21:00). Stage 1 fine-tunes from nz2b
# (nz2b's settings), each with one change, then tools/joint/lag_window.py on every kept step.
# Experiments are lines in $QUEUE: "name|extra train flags"; the queue file is re-read after every experiment, so
# lines can be appended while it runs. Resumable: markers in $LOG/done/, trainings resume from last.pt.
#   MT_DATA=... [GPU=cuda:0 STEPS=2000 EVAL=500 LR=1e-4 QUEUE=$LOG/queue.txt] tools/joint/lagexp.sh
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MT_DATA:?set MT_DATA}
GPU=${GPU:-cuda:0}
STEPS=${STEPS:-2000}
EVAL=${EVAL:-500}
LR=${LR:-1e-4}  # train.py halves it when initialising from a checkpoint
INIT=${INIT:-nz2b/best.pt}
LOG=$DATA/joint/lagexp
QUEUE=${QUEUE:-$LOG/queue.txt}
mkdir -p "$LOG/done"
GUARD=${GUARD:-/home/fennsorenn/projects/motiontracker/tools/guarded-run.sh}
CAL=$DATA/joint/calib
RUNS=$DATA/joint/runs
PY=$ROOT/train/.venv/bin/python
LM1=$DATA/videos/hands-v1-full/face.landmarks.jsonl
REF=$DATA/videos/hands-v1-night2/nz2b-best
export MT_DATA
say() { echo "$(date +%T) $*" | tee -a "$LOG/lagexp.out"; }
done_() { [ -f "$LOG/done/$1" ]; }
mark() { touch "$LOG/done/$1"; say "$1 done"; }
guard() { "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- "$@"; }

while true; do
  line=$(grep -v '^#' "$QUEUE" 2>/dev/null | while IFS='|' read -r n f; do [ -n "$n" ] && [ ! -f "$LOG/done/eval_$n" ] && { echo "$n|$f"; break; }; done)
  [ -z "$line" ] && { say "queue empty"; break; }
  name=${line%%|*}; flags=${line#*|}
  if ! done_ "train_$name"; then
    extra=(); [ -f "$RUNS/$name/last.pt" ] && extra=(--resume)
    say "$name start ($GPU, $STEPS steps, flags: $flags)"
    (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" -m mttrain.joint.train --name "$name" --stage 1 --steps "$STEPS" \
       --init "$RUNS/$INIT" --eval-every "$EVAL" --keep-ckpts --lr "$LR" \
       --pose-hand-calib "$CAL/posehands.json" --hand-loss "$CAL/handloss.json" --pool "$DATA/merger/pool5" --hand-input \
       --hand-enc "$RUNS/jh2/best.pt" --body-enc "$DATA/m1/runs/jb3/best.pt" --no-arm-calib --p-real 0.15 \
       --next --next-weights '{"zigzag": 0.0}' --p-close 0.3 --lever-smooth --fast --hand-residual \
       $flags --device "$GPU" "${extra[@]}") >> "$LOG/$name.log" 2>&1 || { say "$name FAILED"; touch "$LOG/done/eval_$name"; continue; }
    mark "train_$name"
  fi
  (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" "$ROOT/tools/joint/lag_window.py" "$LM1" $(ls "$RUNS/$name"/step*.pt | sort -V) \
     --ref "$REF" --json "$LOG/win_$name.json") 2>&1 | grep "win lag" > "$LOG/win_$name.txt" || say "lag_window $name FAILED"
  # (the guard sends the child's stdout to stderr: filter the result lines from both)
  cat "$LOG/win_$name.txt" | tee -a "$LOG/lagexp.out"
  grep '"score"' "$RUNS/$name/log.jsonl" | python3 -c "
import sys, json
for l in sys.stdin:
    d = json.loads(l); print('  render eval step', d['step'], 'score', d['score'], 'lag', d.get('lag'), 'wig', d.get('wig'), 'twist', d.get('twist'), 'int_twist', d.get('int_twist'))" | tee -a "$LOG/lagexp.out"
  mark "eval_$name"
done
