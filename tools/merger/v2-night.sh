#!/usr/bin/env bash
# Merger v2 overnight runs (plan dev-notes/plans/m4-merger-deltas.md): two staged chains in parallel, one per GPU,
# then the render evaluation against mg3 and the base pose. Resumable: a finished stage leaves <run>/stage.done; an
# unfinished one continues from its last.pt. Run from the repo root (MT_DATA points at the data directory):
#
#   MT_DATA=/path/to/data tools/merger/v2-night.sh            # both chains, then the evaluation
#   MT_DATA=/path/to/data tools/merger/v2-night.sh eval       # only the evaluation
#
# chain 1 (cuda:1): mgd1-a 12k steps -> mgd1-b 8k -> mgd1-c 10k, rollouts 12 frames (1.2 s), seed 0
# chain 2 (cuda:0): mgd2-a 20k steps -> mgd2-b 10k -> mgd2-c 15k, rollouts 20 frames (2 s), seed 1
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MT_DATA:?set MT_DATA}
RUNS=$DATA/merger/runs
LOG=$DATA/merger/v2-night
mkdir -p "$LOG"
export MT_DATA OMP_NUM_THREADS=4

stage() {  # name stage steps device seed init rollout
  local name=$1 st=$2 steps=$3 dev=$4 seed=$5 init=$6 roll=$7
  if [ -f "$RUNS/$name/stage.done" ]; then echo "$(date +%T) $name done already"; return 0; fi
  local args=(--name "$name" --stage "$st" --steps "$steps" --device "$dev" --seed "$seed" --rollout "$roll")
  [ -n "$init" ] && args+=(--init "$init")
  [ -f "$RUNS/$name/last.pt" ] && args+=(--resume)
  echo "$(date +%T) $name start (${args[*]})"
  (cd "$ROOT/train" && uv run python -m mttrain.merger.train2 "${args[@]}") >> "$LOG/$name.log" 2>&1 || {
    echo "$(date +%T) $name FAILED (see $LOG/$name.log)"; return 1; }
  touch "$RUNS/$name/stage.done"
  echo "$(date +%T) $name finished"
}

chain1() {
  stage mgd1-a A 12000 cuda:1 0 "" 12 &&
  stage mgd1-b B 8000 cuda:1 0 "$RUNS/mgd1-a/best.pt" 12 &&
  stage mgd1-c C 10000 cuda:1 0 "$RUNS/mgd1-b/best.pt" 12
}
chain2() {
  stage mgd2-a A 20000 cuda:0 1 "" 20 &&
  stage mgd2-b B 10000 cuda:0 1 "$RUNS/mgd2-a/best.pt" 20 &&
  stage mgd2-c C 15000 cuda:0 1 "$RUNS/mgd2-b/best.pt" 20
}

evaluate() {
  local ck=()
  for r in mgd1-b mgd1-c mgd2-c; do [ -f "$RUNS/$r/best.pt" ] && ck+=(--ckpt "$RUNS/$r/best.pt"); done
  echo "$(date +%T) evaluation (${ck[*]})"
  (cd "$ROOT/train" && uv run python -m mttrain.merger.eval2 "${ck[@]}" --levers 0,0.5,1 --out "$LOG/eval.json") \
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
