#!/usr/bin/env bash
# Joint model, next run (plan dev-notes/plans/m5-joint-model.md, "Next run: loss changes", owner 2026-11-26).
# Resumable: every step leaves a marker in $LOG/done/; a rerun skips finished steps and resumes trainings from last.pt.
#
#   MT_DATA=/path/to/data GPU_A=cuda:0 GPU_B=cuda:1 tools/joint/next.sh
#
# 1. close-framing training renders m4/renders/close3: new hand clips (pairs keypose / pairs / hands, this branch's
#    generator; at close framing only ~1 in 3 keeps the wrists in frame >= 55% of the time, so 88 sources for ~25 clips;
#    generator) re-cut at random webcam-close framing (tools/joint/close_framing.py), rendered and run through MediaPipe
#    (render gt / video / replay from the main checkout, whose repo root holds the data)
# 2. pilots, 2000 steps, two at a time: na (all next-run options), nb (no hand residual), nc (body depth and shoulder
#    weights halved), nd (no 2.5 Hz anti-jitter, zigzag only); an option is dropped / changed if its pilot beats na by
#    more than 3 score points
# 3. long run nz1 (stage 1, 10000 steps)
# 4. evaluation (held-out, interaction, close; nz1 vs fz1), the webcam overlay on the owner's estimated proportions, the
#    avatar comparison video
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MT_DATA:?set MT_DATA}
LOG=$DATA/joint/next
mkdir -p "$LOG/done"
GUARD=${GUARD:-/home/fennsorenn/projects/motiontracker/tools/guarded-run.sh}
MAIN=${MAIN:-/home/fennsorenn/projects/motiontracker}
SESSION=${SESSION:-sessions/2026-11-12T21-56-29-session}
export MT_DATA
CAL=$DATA/joint/calib
GPU_A=${GPU_A:-cuda:0}
GPU_B=${GPU_B:-cuda:1}
PY=$ROOT/train/.venv/bin/python
say() { echo "$(date +%T) $*" | tee -a "$LOG/next.out"; }
done_() { [ -f "$LOG/done/$1" ]; }
mark() { touch "$LOG/done/$1"; say "$1 done"; }
guard() { "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- "$@"; }

# 1. close-framing training renders
SRC=$DATA/m4/renders/close3src
if ! done_ close3src; then
  say "close3 sources start"
  (cd "$ROOT/train" && guard bash -c "
    $PY -m mttrain.render prepare --out $SRC/keypose --pairs --events keypose --n 12 --seconds 20 --seed 41 &&
    $PY -m mttrain.render prepare --out $SRC/pairs --pairs --n 12 --seconds 20 --seed 42 &&
    $PY -m mttrain.render prepare --out $SRC/hands --hands --n 8 --seconds 20 --seed 43 &&
    $PY -m mttrain.render prepare --out $SRC/keypose2 --pairs --events keypose --n 36 --seconds 20 --seed 44 &&
    $PY -m mttrain.render prepare --out $SRC/pairs2 --pairs --n 20 --seconds 20 --seed 45") >> "$LOG/close3.log" 2>&1 \
    && mark close3src || { say "close3 sources FAILED"; exit 1; }
fi
if ! done_ close3; then
  say "close3 renders start"
  C3=$DATA/m4/renders/close3
  { [ -d "$C3" ] || (cd "$ROOT/train" && $PY "$ROOT/tools/joint/close_framing.py" --out "$C3" --src "$SRC/*/seq*" --n 40); } >> "$LOG/close3.log" 2>&1 &&
  (cd "$MAIN/train" && guard bash -c "uv run python -m mttrain.render gt --out $C3 && uv run python -m mttrain.render video --out $C3 &&
    uv run python -m mttrain.render replay --out $C3") >> "$LOG/close3.log" 2>&1 \
    && mark close3 || { say "close3 renders FAILED"; exit 1; }
fi

# 2-3. trainings
run_py() {  # name rundir device python-args...
  local name=$1 dir=$2 dev=$3; shift 3
  done_ "$name" && { say "$name done already"; return 0; }
  local extra=(); [ -f "$dir/last.pt" ] && extra=(--resume)
  say "$name start ($dev)"
  (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" "$@" --device "$dev" "${extra[@]}") >> "$LOG/$name.log" 2>&1 \
    || { say "$name FAILED"; return 1; }
  mark "$name"
}
COMMON=(--pose-hand-calib "$CAL/posehands.json" --hand-loss "$CAL/handloss.json" --pool "$DATA/merger/pool5" --hand-input
        --hand-enc "$DATA/joint/runs/jh2/best.pt" --body-enc "$DATA/m1/runs/jb3/best.pt" --no-arm-calib --p-real 0.15
        --next --lever-smooth --p-close 0.3)
joint() {  # name device steps extra...
  local name=$1 dev=$2 steps=$3; shift 3
  run_py "$name" "$DATA/joint/runs/$name" "$dev" -m mttrain.joint.train --name "$name" --stage 1 --steps "$steps" "${COMMON[@]}" "$@"
}
HALF='{"depth_move": 10.0, "root_z": 2.5, "shoulder": 5.0}'
PA() { joint na "$GPU_A" 2000 --items 512 --fast --hand-residual; joint nc "$GPU_A" 2000 --items 512 --fast --hand-residual --next-weights "$HALF"; }
PB() { joint nb "$GPU_B" 2000 --items 512 --fast; joint nd "$GPU_B" 2000 --items 512 --hand-residual; }
if [ "$GPU_A" = "$GPU_B" ]; then PA; PB; else PA & PB & wait; fi
for n in na nb nc nd; do done_ "$n" || { say "pilot $n missing"; exit 1; }; done
FLAGS=$(cd "$ROOT/train" && $PY - "$DATA/joint/runs" "$HALF" <<'PYEOF'
import json, sys
from pathlib import Path
runs, half = Path(sys.argv[1]), sys.argv[2]
def best(n):
    try:
        return min(json.loads(l)["score"] for l in open(runs / n / "log.jsonl") if '"score"' in l and json.loads(l)["step"] > 0)
    except Exception:
        return float("inf")
a = best("na")
flags = [] if best("nb") < a - 3 else ["--hand-residual"]
flags += ["--next-weights", half] if best("nc") < a - 3 else []
flags += [] if best("nd") < a - 3 else ["--fast"]
print(json.dumps(flags))
print(json.dumps({n: best(n) for n in ("na", "nb", "nc", "nd")}), file=sys.stderr)
PYEOF
)
say "pilot scores: $(for n in na nb nc nd; do echo -n "$n "; grep -o '"score": [0-9.]*' "$DATA/joint/runs/$n/log.jsonl" | tail -1 | tr '\n' ' '; done)"
say "long-run flags: $FLAGS"
echo "$FLAGS" > "$LOG/flags.json"
mapfile -t F < <($PY -c "import json,sys; [print(x) for x in json.load(open('$LOG/flags.json'))]")
joint nz1 "$GPU_A" 10000 "${F[@]}" || exit 1

# 4. evaluation and videos
if ! done_ eval; then
  say "evaluation start"
  ok=1
  for s in held-out interaction close; do
    (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" -m mttrain.joint.eval --sets "$s" --levers 0,0.5,1 \
       --ckpt "$DATA/joint/runs/nz1/best.pt" --ckpt "$DATA/joint/runs/fz1/best.pt" --out "$LOG/eval_$s.json") > "$LOG/eval_$s.txt" 2>&1 || ok=0
  done
  [ $ok = 1 ] && mark eval || say "evaluation FAILED"
fi
if ! done_ overlay; then
  O=$DATA/videos/hands-v1-next; mkdir -p "$O"
  (cd "$ROOT/train" && guard bash -c "
    $PY $ROOT/tools/joint/mhr_video.py $DATA/videos/hands-v1-full/face.landmarks.jsonl $DATA/joint/runs/nz1/best.pt $O/nz1 --body $CAL/owner_body_scale.npy &&
    cd $ROOT && MT_TRANSPARENT=1 blender -b -t 8 --python tools/render/render_blender.py -- $O/nz1/seq.npz $O/nz1/mesh > /dev/null &&
    cd $ROOT/train && $PY $ROOT/tools/joint/webcam_overlay.py $MAIN/$SESSION/video.webm $O/nz1 $O/nz1-overlay.mp4") >> "$LOG/video.log" 2>&1 \
    && mark overlay || say "overlay FAILED"
fi
if ! done_ video; then
  O=$DATA/videos/hands-v1-next
  cp "$DATA/videos/hands-v1-v3cmp/p3.poses.jsonl" "$DATA/videos/hands-v1-final/final.poses.jsonl" "$O/" 2>/dev/null
  (cd "$MAIN/train" && guard "$PY" "$ROOT/tools/joint/track.py" "$DATA/videos/hands-v1-full/face.landmarks.jsonl" "$O" \
     "$DATA/merger/runs/mg3/best.pt" "$DATA/joint/runs/nz1/best.pt" 0.5 next) >> "$LOG/video.log" 2>&1 && \
  (cd "$MAIN" && uv run --project eval python tools/avatar-video/prepare.py $SESSION "$O" --system p3-glide="$O/p3.poses.jsonl" \
     --system fz1-glide="$O/final.poses.jsonl" --system nz1-glide="$O/next.poses.jsonl" && \
   guard bash -c "node tools/avatar-video/render.mjs $O ../volleyball/tools/avatars/models/AvatarSample_F.vrm $SESSION --size 640 && node tools/avatar-video/overlay.mjs $O $SESSION --size 640" && \
   ffmpeg -loglevel error -y -i "$O/compare-landmarks.mp4" -filter_complex "[0]crop=854:640:0:0[w];[0]crop=640:640:854:0,pad=854:640:107:0:color=0xD7D6CB[a];[0]crop=640:640:1494:0,pad=854:640:107:0:color=0xD7D6CB[b];[0]crop=640:640:2134:0,pad=854:640:107:0:color=0xD7D6CB[c];[w][a][b][c]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,scale=1280:960" \
     -c:v libx264 -crf 30 -preset medium -pix_fmt yuv420p -an "$O/compare-2x2-small.mp4") >> "$LOG/video.log" 2>&1 && mark video || say "video FAILED"
fi
say "all done"
