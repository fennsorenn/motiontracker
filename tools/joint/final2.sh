#!/usr/bin/env bash
# Joint model, final overnight run (plan dev-notes/plans/m5-joint-model.md, "Final run"). Resumable: every step leaves
# a marker in $LOG/done/; a rerun skips finished steps and resumes unfinished trainings from their last.pt.
#
#   MT_DATA=/path/to/data tools/joint/final.sh
#
# 1. pools (CPU, one at a time): hand pool m4/pool4, merger pool merger/pool5 (key-pose interactions, thumb fix)
#    body encoder jb3 (cuda:0, arm + pose-hand calibration) in parallel with the hand pool
# 2. hand encoder jh2 (cuda:1, pool4, pose-dependent dropout, realistic hand errors) in parallel with the merger pool
# 3. pilots, 2000 steps each, two at a time: fa (all on), fb (no real renders), fc (no arm calibration), fd (no strong
#    anti-jitter); a component is dropped from the long run if its ablation beats `fa` by more than 3 score points
# 4. long run: fz1 stage 1 (10000 steps) -> fz2 stage 2 (1200 steps, rollouts) from fz1's best
# 5. held-out + interaction evaluation (fz1, fz2 vs base, p3 alone, mg3), hands-v1 track and 2x2 comparison video
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MT_DATA:?set MT_DATA}
LOG=$DATA/joint/final
mkdir -p "$LOG/done"
GUARD=${GUARD:-/home/fennsorenn/projects/motiontracker/tools/guarded-run.sh}
MAIN=${MAIN:-/home/fennsorenn/projects/motiontracker}
export MT_DATA
CAL=$DATA/joint/calib
GPU_A=${GPU_A:-cuda:0}
GPU_B=${GPU_B:-cuda:1}  # = GPU_A when the second card is busy: the pilots then run one after another
JOINT_COMMON=(--pose-hand-calib "$CAL/posehands.json" --hand-loss "$CAL/handloss.json" --pool "$DATA/merger/pool5")
say() { echo "$(date +%T) $*" | tee -a "$LOG/final.out"; }
done_() { [ -f "$LOG/done/$1" ]; }
mark() { touch "$LOG/done/$1"; say "$1 done"; }

pool() {  # name dir extra...
  local name=$1 dir=$2; shift 2
  done_ "$name" && { say "$name done already"; return 0; }
  say "$name start"
  (cd "$ROOT/train" && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MT_FITS=fits-v3 "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- bash -c "
    (uv run python -m mttrain.hands.pool2 --dir $dir --split train --n 200 --seed 20 --name train_s0 $* &&
     uv run python -m mttrain.hands.pool2 --dir $dir --split val --n 60 --seed 2 --name val $*) &
    uv run python -m mttrain.hands.pool2 --dir $dir --split train --n 200 --seed 21 --name train_s1 $* &
    uv run python -m mttrain.hands.pool2 --dir $dir --split train --n 200 --seed 22 --name train_s2 $* &
    uv run python -m mttrain.hands.pool2 --dir $dir --split train --n 200 --seed 23 --name train_s3 $* &
    wait
    uv run python -m mttrain.hands.pool2 --dir $dir --merge train_s0 train_s1 train_s2 train_s3 --name train --split train --n 0 $*") \
    >> "$LOG/$name.log" 2>&1 && [ -f "$dir/train.npz" ] && [ -f "$dir/val.npz" ] || { say "$name FAILED"; return 1; }
  mark "$name"
}

run_py() {  # name rundir device python-args...
  local name=$1 dir=$2 dev=$3; shift 3
  done_ "$name" && { say "$name done already"; return 0; }
  local extra=(); [ -f "$dir/last.pt" ] && extra=(--resume)
  say "$name start ($dev)"
  (cd "$ROOT/train" && OMP_NUM_THREADS=4 "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- uv run python "$@" --device "$dev" "${extra[@]}") \
    >> "$LOG/$name.log" 2>&1 || { say "$name FAILED"; return 1; }
  mark "$name"
}

joint() {  # name device stage steps init extra...
  local name=$1 dev=$2 st=$3 steps=$4 init=$5; shift 5
  local args=(-m mttrain.joint.train --name "$name" --stage "$st" --steps "$steps" "${JOINT_COMMON[@]}" --hand-input
              --hand-enc "$DATA/joint/runs/jh2/best.pt" --body-enc "$DATA/m1/runs/jb3/best.pt" "$@")
  [ -n "$init" ] && args+=(--init "$init")
  run_py "$name" "$DATA/joint/runs/$name" "$dev" "${args[@]}"
}

# 1-2: pools and encoders. GPU 0: jb3 from the start; CPU: hand pool, then (jh2 starts on GPU 1) the merger pool
run_py jb3 "$DATA/m1/runs/jb3" "$GPU_A" -m mttrain.train --arch joint-body --name jb3 --steps 20000 \
  --pose-hand-calib "$CAL/posehands.json" &
PB=$!
pool pool4 "$DATA/m4/pool4" || exit 1
run_py jh2 "$DATA/joint/runs/jh2" "$GPU_B" -m mttrain.joint.pretrain --name jh2 \
  --calib "$DATA/m4/calib/hands1.json" --scores "$DATA/m4/calib/scores.json" --pool "$DATA/m4/pool4" --steps 20000 \
  --hand-loss "$CAL/handloss.json" --realistic &
PH=$!
pool pool5 "$DATA/merger/pool5" --full --no-tremor || exit 1
wait $PB $PH
done_ jb3 && done_ jh2 || { say "encoders missing"; exit 1; }

# 3: pilots (one card: one after another). fe: the anti-jitter terms at 40% (added 2026-11-26 after fa showed ~100 ms
# extra lag at full strength; latency is a hard requirement)
while pgrep -f "joint.train --name f[a-e] " >/dev/null; do sleep 30; done  # a pilot left running by the first launcher
PA() { joint fa "$GPU_A" 1 2000 "" --p-real 0.15 --fast --items 512; joint fd "$GPU_A" 1 2000 "" --p-real 0.15 --items 512; }
PB() { joint fb "$GPU_B" 1 2000 "" --fast --items 512; joint fc "$GPU_B" 1 2000 "" --p-real 0.15 --fast --no-arm-calib --items 512; }
PE() { joint fe "$GPU_A" 1 2000 "" --p-real 0.15 --fast --fast-scale 0.4 --items 512; }
if [ "$GPU_A" = "$GPU_B" ]; then PA; PB; PE; else PA & PB & wait; PE; fi
FLAGS=$(cd "$ROOT/train" && uv run python - "$DATA/joint/runs" <<'EOF2'
import json, sys
from pathlib import Path
runs = Path(sys.argv[1])
def evals(n):
    try:
        return [json.loads(l) for l in open(runs / n / "log.jsonl") if '"score"' in l and json.loads(l)["step"] > 0]
    except Exception:
        return []
def best(n, lag_pen=False):
    e = evals(n)
    if not e:
        return float("inf")
    pen = (lambda r: 0.5 * max(0.0, abs(r["lag"]) - 50)) if lag_pen else (lambda r: 0.0)
    return min(r["score"] + pen(r) for r in e)
a = best("fa")
flags = []
flags += [] if best("fb") < a - 3 else ["--p-real", "0.15"]
flags += ["--no-arm-calib"] if best("fc") < a - 3 else []
# anti-jitter strength: none (fd), 40% (fe), full (fa), lag above 50 ms penalised (0.5 points per ms)
opt = {"none": best("fd", True), "0.4": best("fe", True), "1.0": best("fa", True)}
pick = min(opt, key=opt.get)
flags += [] if pick == "none" else ["--fast", "--fast-scale", pick]
print(" ".join(flags))
print(json.dumps({"plain": {n: best(n) for n in ("fa", "fb", "fc", "fd", "fe")}, "lag-penalised": opt}), file=sys.stderr)
EOF2
)
say "pilot scores: $(for n in fa fb fc fd fe; do echo -n "$n "; grep -o '"score": [0-9.]*' "$DATA/joint/runs/$n/log.jsonl" 2>/dev/null | tail -2 | tr '\n' ' '; done)"
say "long-run flags: $FLAGS"
echo "$FLAGS" > "$LOG/flags.txt"

# 4: long run
read -ra F <<< "$(cat "$LOG/flags.txt")"
joint fz1 "$GPU_A" 1 10000 "" "${F[@]}" || exit 1
joint fz2 "$GPU_A" 2 1200 "$DATA/joint/runs/fz1/best.pt" "${F[@]}" --batch 8 --eval-every 400 || exit 1

# 5: evaluation, track, video
if ! done_ eval; then
  say "evaluation start"
  (cd "$ROOT/train" && OMP_NUM_THREADS=4 "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- uv run python -m mttrain.joint.eval \
     --ckpt "$DATA/joint/runs/fz1/best.pt" --ckpt "$DATA/joint/runs/fz2/best.pt" --ckpt "$DATA/joint/runs/jc1/best.pt" \
     --out "$LOG/eval.json") > "$LOG/eval.txt" 2>&1 && \
  (cd "$ROOT/train" && OMP_NUM_THREADS=4 "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- uv run python -m mttrain.joint.eval --sets interaction \
     --ckpt "$DATA/joint/runs/fz1/best.pt" --ckpt "$DATA/joint/runs/fz2/best.pt" --ckpt "$DATA/joint/runs/jc1/best.pt" \
     --levers 0.5 --out "$LOG/eval_interaction.json") > "$LOG/eval_interaction.txt" 2>&1 && mark eval || say "evaluation FAILED"
fi
if ! done_ video; then
  BEST=$(cd "$ROOT/train" && uv run python - "$DATA/joint/runs" <<'EOF'
import json, sys
from pathlib import Path
runs = Path(sys.argv[1])
sc = {}
for n in ("fz1", "fz2"):
    try:
        sc[n] = json.load(open(runs / n / "best.pt.json"))["score"] if (runs / n / "best.pt.json").exists() else \
            min(json.loads(l)["score"] for l in open(runs / n / "log.jsonl") if '"score"' in l and json.loads(l)["step"] > 0)
    except Exception:
        pass
print(min(sc, key=sc.get) if sc else "fz1")
EOF
)
  say "video with $BEST"
  O=$DATA/videos/hands-v1-final; mkdir -p "$O"
  cp "$DATA/videos/hands-v1-v3cmp/p3.poses.jsonl" "$DATA/videos/hands-v1-v3cmp/mg3.poses.jsonl" "$O/"
  (cd "$MAIN/train" && "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- "$ROOT/train/.venv/bin/python" "$ROOT/tools/joint/track.py" \
     "$DATA/videos/hands-v1-full/face.landmarks.jsonl" "$O" "$DATA/merger/runs/mg3/best.pt" "$DATA/joint/runs/$BEST/best.pt" 0.5 final) \
     >> "$LOG/video.log" 2>&1 && \
  (cd "$MAIN" && S=sessions/2026-11-12T21-56-29-session && \
   uv run --project eval python tools/avatar-video/prepare.py $S "$O" --system p3-glide="$O/p3.poses.jsonl" \
     --system mg3-glide="$O/mg3.poses.jsonl" --system final-glide="$O/final.poses.jsonl" && \
   "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- bash -c "node tools/avatar-video/render.mjs $O ../volleyball/tools/avatars/models/AvatarSample_F.vrm $S --size 640 && node tools/avatar-video/overlay.mjs $O $S --size 640" && \
   ffmpeg -loglevel error -y -i "$O/compare-landmarks.mp4" -filter_complex "[0]crop=854:640:0:0[w];[0]crop=640:640:854:0,pad=854:640:107:0:color=0xD7D6CB[a];[0]crop=640:640:1494:0,pad=854:640:107:0:color=0xD7D6CB[b];[0]crop=640:640:2134:0,pad=854:640:107:0:color=0xD7D6CB[c];[w][a][b][c]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,scale=1280:960" \
     -c:v libx264 -crf 30 -preset medium -pix_fmt yuv420p -an "$O/compare-2x2-small.mp4") >> "$LOG/video.log" 2>&1 && mark video || say "video FAILED"
fi
say "all done"
