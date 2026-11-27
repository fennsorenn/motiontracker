#!/usr/bin/env bash
# Lag pilots (owner 2026-11-27, "try the fix first"): nz1's hands trail MediaPipe by 60-100 ms on the owner's recording
# (fz1, mg3, p3: ~16 ms); all next-run pilots already did at 2000 steps, whatever the hand residual / 2.5 Hz term /
# body weights. Suspects (shared by all pilots, new since fz1): the zigzag term, lever-scaled smoothing, close data.
# Pilots as na (2000 steps, --fast --hand-residual), one change each:
#   lz  zigzag weight 0          ll  no --lever-smooth
#   lc  no close data (generator p-close 0, no close3 renders)          l0  all three
# Then, for na and the four: mhr_video.py on hands-v1 (owner proportions) and tools/joint/real_metrics.py (lag and
# screen fit vs MediaPipe), next to fz1 / nz1 for reference.
# Resumable: markers in $LOG/done/; a rerun skips finished steps and resumes trainings from last.pt.
#   MT_DATA=... tools/joint/lagfix.sh
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MT_DATA:?set MT_DATA}
LOG=$DATA/joint/lagfix
mkdir -p "$LOG/done"
GUARD=${GUARD:-/home/fennsorenn/projects/motiontracker/tools/guarded-run.sh}
CAL=$DATA/joint/calib
GPU_A=${GPU_A:-cuda:0}
GPU_B=${GPU_B:-cuda:1}
PY=$ROOT/train/.venv/bin/python
LM=$DATA/videos/hands-v1-full/face.landmarks.jsonl
export MT_DATA
say() { echo "$(date +%T) $*" | tee -a "$LOG/lagfix.out"; }
done_() { [ -f "$LOG/done/$1" ]; }
mark() { touch "$LOG/done/$1"; say "$1 done"; }
guard() { "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- "$@"; }

run_py() {  # name rundir device python-args...
  local name=$1 dir=$2 dev=$3; shift 3
  done_ "$name" && { say "$name done already"; return 0; }
  local extra=(); [ -f "$dir/last.pt" ] && extra=(--resume)
  say "$name start ($dev)"
  (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" "$@" --device "$dev" "${extra[@]}") >> "$LOG/$name.log" 2>&1 \
    || { say "$name FAILED"; return 1; }
  mark "$name"
}
BASE=(--pose-hand-calib "$CAL/posehands.json" --hand-loss "$CAL/handloss.json" --pool "$DATA/merger/pool5" --hand-input
      --hand-enc "$DATA/joint/runs/jh2/best.pt" --body-enc "$DATA/m1/runs/jb3/best.pt" --no-arm-calib --p-real 0.15
      --next --items 512 --fast --hand-residual)
joint() {  # name device extra...
  local name=$1 dev=$2; shift 2
  run_py "$name" "$DATA/joint/runs/$name" "$dev" -m mttrain.joint.train --name "$name" --stage 1 --steps 2000 "${BASE[@]}" "$@"
}
NOZ='{"zigzag": 0.0}'
PA() { joint lz "$GPU_A" --lever-smooth --p-close 0.3 --next-weights "$NOZ"
       joint lc "$GPU_A" --lever-smooth --p-close 0.0 --no-close-renders; }
PB() { joint ll "$GPU_B" --p-close 0.3
       joint l0 "$GPU_B" --p-close 0.0 --no-close-renders --next-weights "$NOZ"; }
if [ "$GPU_A" = "$GPU_B" ]; then PA; PB; else PA & PB & wait; fi
for n in lz ll lc l0; do done_ "$n" || { say "pilot $n missing"; exit 1; }; done

if ! done_ real; then
  O=$LOG/real; mkdir -p "$O"
  ok=1
  for n in fz1 na nz1 lz ll lc l0; do
    [ -f "$O/$n/joints.npy" ] && continue
    (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" "$ROOT/tools/joint/mhr_video.py" "$LM" "$DATA/joint/runs/$n/best.pt" "$O/$n" \
       --body "$CAL/owner_body_scale.npy") >> "$LOG/real.log" 2>&1 || { say "mhr_video $n FAILED"; ok=0; }
  done
  (cd "$ROOT/train" && "$PY" "$ROOT/tools/joint/real_metrics.py" "$LM" "$O"/{fz1,na,nz1,lz,ll,lc,l0} --json "$LOG/real.json") \
    > "$LOG/real.txt" 2>> "$LOG/real.log" || ok=0
  [ $ok = 1 ] && mark real || say "real metrics FAILED"
fi
say "pilot scores: $(for n in lz ll lc l0; do echo -n "$n "; grep -o '"score": [0-9.]*' "$DATA/joint/runs/$n/log.jsonl" | tail -1 | tr '\n' ' '; done)"
cat "$LOG/real.txt" | tee -a "$LOG/lagfix.out"
say "all done"
