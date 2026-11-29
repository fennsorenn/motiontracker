#!/usr/bin/env bash
# Joint model training chain (plan dev-notes/plans/m5-joint-model.md, step 4), resumable: a finished stage leaves
# stage.done; an unfinished one continues from its last.pt. Needs the pretrained encoders (tools/joint/pretrain.sh).
# Run from the repo root:
#
#   MT_DATA=/path/to/data tools/joint/train.sh [eval]
#
# <P>1 (default ja1): stage 1 (teacher-forced feedback mix, encoders frozen) -> ja2: stage 2 (own-output rollouts) -> held-out eval.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MT_DATA:?set MT_DATA}
RUNS=$DATA/joint/runs
LOG=$DATA/joint/train
DEV=${DEV:-cuda:0}
S1=${S1:-10000}
S2=${S2:-3000}
P=${P:-ja}  # run name prefix: <P>1, <P>2
BODY_ENC=${BODY_ENC:-$DATA/m1/runs/jb1/best.pt}
mkdir -p "$LOG"
export MT_DATA OMP_NUM_THREADS=4
GUARD=${GUARD:-/home/fennsorenn/projects/motiontracker/tools/guarded-run.sh}

stage() {  # name stage steps init [extra args...]
  local name=$1 st=$2 steps=$3 init=$4; shift 4
  if [ -f "$RUNS/$name/stage.done" ]; then echo "$(date +%T) $name done already"; return 0; fi
  local args=(--name "$name" --stage "$st" --steps "$steps" --device "$DEV" --body-enc "$BODY_ENC" "$@")
  [ -n "$init" ] && args+=(--init "$init")
  [ -f "$RUNS/$name/last.pt" ] && args+=(--resume)
  echo "$(date +%T) $name start (${args[*]})"
  (cd "$ROOT/train" && "$GUARD" -c 8-15 -l "${MAXLOAD:-32}" -- uv run python -m mttrain.joint.train "${args[@]}") >> "$LOG/$name.log" 2>&1 || {
    echo "$(date +%T) $name FAILED (see $LOG/$name.log)"; return 1; }
  touch "$RUNS/$name/stage.done"
  echo "$(date +%T) $name finished"
}

evaluate() {
  local ck=()
  for r in ${P}1 ${P}2; do [ -f "$RUNS/$r/best.pt" ] && ck+=(--ckpt "$RUNS/$r/best.pt"); done
  echo "$(date +%T) evaluation (${ck[*]})"
  (cd "$ROOT/train" && "$GUARD" -c 8-15 -l "${MAXLOAD:-32}" -- uv run python -m mttrain.joint.eval "${ck[@]}" --out "$LOG/eval.json") \
    > "$LOG/eval.txt" 2>&1 && echo "$(date +%T) evaluation done: $LOG/eval.txt" || echo "$(date +%T) evaluation FAILED"
}

if [ "${1:-}" = "eval" ]; then evaluate; exit; fi
stage ${P}1 1 "$S1" "" && stage ${P}2 2 "$S2" "$RUNS/${P}1/best.pt"
evaluate
echo "$(date +%T) all done"
