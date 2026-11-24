#!/usr/bin/env bash
# Merger v3 overnight runs (plan dev-notes/plans/m4-merger-v3.md): two staged chains in parallel, one per GPU, then
# the comparison on the held-out renders (eval3) against mg3, p3 alone and the base pose. Resumable: a finished stage
# leaves <run>/stage.done; an unfinished one continues from its last.pt. Run from the repo root:
#
#   MT_DATA=/path/to/data tools/merger/v3-night.sh            # both chains, then the evaluation
#   MT_DATA=/path/to/data tools/merger/v3-night.sh eval       # only the evaluation
#
# chain 1 (cuda:1, RTX 4060): mga1-1 8k steps -> mga1-2 6k -> mga1-3 4k (12 s rollouts, cut every 2.5 s), seed 0
# chain 2 (cuda:0, RTX 3090): mga2-1 8k steps -> mga2-2 6k -> mga2-3 4k (16 s rollouts, cut every 4 s), seed 1
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MT_DATA:?set MT_DATA}
RUNS=$DATA/merger/runs
LOG=$DATA/merger/v3-night
mkdir -p "$LOG"
export MT_DATA OMP_NUM_THREADS=4

stage() {  # name stage steps device seed init [extra args...]
  local name=$1 st=$2 steps=$3 dev=$4 seed=$5 init=$6
  shift 6
  if [ -f "$RUNS/$name/stage.done" ]; then echo "$(date +%T) $name done already"; return 0; fi
  local args=(--name "$name" --stage "$st" --steps "$steps" --device "$dev" --seed "$seed" "$@")
  [ -n "$init" ] && args+=(--init "$init")
  [ -f "$RUNS/$name/last.pt" ] && args+=(--resume)
  echo "$(date +%T) $name start (${args[*]})"
  (cd "$ROOT/train" && uv run python -m mttrain.merger.train3 "${args[@]}") >> "$LOG/$name.log" 2>&1 || {
    echo "$(date +%T) $name FAILED (see $LOG/$name.log)"; return 1; }
  touch "$RUNS/$name/stage.done"
  echo "$(date +%T) $name finished"
}

chain1() {
  stage mga1-1 1 8000 cuda:1 0 "" &&
  stage mga1-2 2 6000 cuda:1 0 "$RUNS/mga1-1/best.pt" &&
  stage mga1-3 3 4000 cuda:1 0 "$RUNS/mga1-2/best.pt" --seconds 12 --tbptt 2.5
}
chain2() {
  stage mga2-1 1 8000 cuda:0 1 "" &&
  stage mga2-2 2 6000 cuda:0 1 "$RUNS/mga2-1/best.pt" &&
  stage mga2-3 3 4000 cuda:0 1 "$RUNS/mga2-2/best.pt" --seconds 16 --tbptt 4
}

evaluate() {
  local ck=()
  for r in mga1-2 mga1-3 mga2-3; do [ -f "$RUNS/$r/best.pt" ] && ck+=(--ckpt "$RUNS/$r/best.pt"); done
  echo "$(date +%T) evaluation (${ck[*]})"
  (cd "$ROOT/train" && uv run python -m mttrain.merger.eval3 "${ck[@]}" --levers 0,0.5,1 --out "$LOG/eval.json") \
    > "$LOG/eval.txt" 2>&1 && echo "$(date +%T) evaluation done: $LOG/eval.txt" || echo "$(date +%T) evaluation FAILED"
}

if [ "${1:-}" = "eval" ]; then evaluate; exit; fi
chain1 > "$LOG/chain1.out" 2>&1 &
p1=$!
chain2 > "$LOG/chain2.out" 2>&1 &
p2=$!
wait $p1 $p2
evaluate
echo "$(date +%T) all done"
