#!/usr/bin/env bash
# Joint model part encoder pretraining (plan dev-notes/plans/m5-joint-model.md, step 3), resumable: a finished run
# leaves stage.done; an unfinished one continues from its last.pt. Run from the repo root:
#
#   MT_DATA=/path/to/data tools/joint/pretrain.sh            # hand (cuda:1) and body (cuda:0) in parallel
#
# hand: data/joint/runs/jh1 (joint.pretrain, p3's hand data); body: data/m1/runs/jb1 (m1's loop, --arch joint-body)
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MT_DATA:?set MT_DATA}
LOG=$DATA/joint/pretrain
mkdir -p "$LOG"
export MT_DATA OMP_NUM_THREADS=4
GUARD=${GUARD:-/home/fennsorenn/projects/motiontracker/tools/guarded-run.sh}  # CPU cap (cores 8-15), memory watchdog

run() {  # name rundir cmd...
  local name=$1 dir=$2; shift 2
  if [ -f "$dir/stage.done" ]; then echo "$(date +%T) $name done already"; return 0; fi
  local extra=(); [ -f "$dir/last.pt" ] && extra=(--resume)
  echo "$(date +%T) $name start"
  (cd "$ROOT/train" && "$GUARD" -c 8-15 -- uv run python "$@" "${extra[@]}") >> "$LOG/$name.log" 2>&1 || { echo "$(date +%T) $name FAILED"; return 1; }
  touch "$dir/stage.done"; echo "$(date +%T) $name finished"
}

run jh1 "$DATA/joint/runs/jh1" -m mttrain.joint.pretrain --name jh1 --calib "$DATA/m4/calib/hands1.json" \
  --scores "$DATA/m4/calib/scores.json" --steps 20000 --device cuda:1 > "$LOG/hand.out" 2>&1 &
p1=$!
run jb1 "$DATA/m1/runs/jb1" -m mttrain.train --arch joint-body --name jb1 --steps 20000 --device cuda:0 > "$LOG/body.out" 2>&1 &
p2=$!
wait $p1 $p2
echo "$(date +%T) all done"
