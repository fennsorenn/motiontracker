#!/usr/bin/env bash
# Overnight run after the lag diagnosis (owner 2026-11-28: "start another training run to run through the night and
# prepare the review"). Resumable: markers in $LOG/done/; a rerun skips finished steps, trainings resume from last.pt.
#
# 1. waits for the seed-1 lag pilots (tools/joint/lagfix.sh SEED=1 SUF=s1) and decides from both seeds, by a fixed rule
#    on the real-recording metrics (tools/joint/real_metrics.py on hands-v1):
#    - zigzag term off if the no-zigzag pilots (lz) lag >= 10 ms less than the full ones (na), mean of both seeds;
#    - close data off if the no-close pilots (lc) keep the wrist gap >= 0.04 closer to fz1's (x0.76) than na and lag no
#      more than 10 ms more; written with the numbers to $LOG/decision.json.
# 2. nz2 (decided options, cuda:0) and nz2b (the same with the close-data choice flipped: the least certain trade-off,
#    synthetic close-set accuracy vs the real recording's wrist gap and depth; cuda:1), 10000 steps each, every
#    evaluated step kept (--keep-ckpts).
# 3. every kept step of both: mhr_video.py + real_metrics.py on hands-v1 and on seated-v1 (a second real recording,
#    2026-11-01, as a check against tuning to hands-v1); wrist_paths.py (hand encoder / hand head / final wrist lag).
# 4. synthetic evaluation (held-out, interaction, close; nz2, nz2b best and final, fz1, nz1) at levers 0, 0.5, 1.
# 5. videos on hands-v1 for nz2's and nz2b's best and final weights: webcam overlay (owner proportions).
#   MT_DATA=... tools/joint/night2.sh
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${MT_DATA:?set MT_DATA}
LOG=$DATA/joint/night2
mkdir -p "$LOG/done"
GUARD=${GUARD:-/home/fennsorenn/projects/motiontracker/tools/guarded-run.sh}
MAIN=${MAIN:-/home/fennsorenn/projects/motiontracker}
SESSION=${SESSION:-sessions/2026-11-12T21-56-29-session}
CAL=$DATA/joint/calib
RUNS=$DATA/joint/runs
GPU_A=${GPU_A:-cuda:0}
GPU_B=${GPU_B:-cuda:1}
PY=$ROOT/train/.venv/bin/python
LM1=$DATA/videos/hands-v1-full/face.landmarks.jsonl
LM2=$DATA/videos/seated-v1-fingers/runtime.landmarks.jsonl
export MT_DATA
say() { echo "$(date +%T) $*" | tee -a "$LOG/night2.out"; }
done_() { [ -f "$LOG/done/$1" ]; }
mark() { touch "$LOG/done/$1"; say "$1 done"; }
guard() { "$GUARD" -c 8-15 -l "${MAXLOAD:-64}" -- "$@"; }

# 1. decision
if ! done_ decision; then
  say "waiting for the seed-1 pilots"
  while [ ! -f "$DATA/joint/lagfix/s1/done/real" ]; do
    grep -q "FAILED" "$DATA/joint/lagfix/s1/lagfix.out" 2>/dev/null && { say "seed-1 pilots FAILED: deciding from seed 0 only"; break; }
    sleep 60
  done
  (cd "$ROOT/train" && $PY - "$DATA/joint/lagfix" "$LOG/decision.json" <<'PYEOF'
import json, sys
from pathlib import Path
d, out = Path(sys.argv[1]), sys.argv[2]
runs = {}
for f, suf in ((d / "real.json", ""), (d / "s1" / "real.json", "_s1")):
    if f.exists():
        for k, v in json.load(open(f)).items():
            runs[Path(k).name] = v
def mean(base, key):
    xs = [runs[n][key] for n in (base, base + "_s1") if n in runs]
    return sum(xs) / len(xs)
m = {n: {"lag_hand_ms": mean(n, "lag_hand_ms"), "wrist_gap_ratio": mean(n, "wrist_gap_ratio"), "depth_m": mean(n, "depth_m"),
         "seeds": sum(x in runs for x in (n, n + "_s1"))} for n in ("na", "lz", "lc", "l0")}
no_zz = m["lz"]["lag_hand_ms"] <= m["na"]["lag_hand_ms"] - 10
gap = lambda n: abs(m[n]["wrist_gap_ratio"] - 0.76)
no_close = gap("lc") <= gap("na") - 0.04 and m["lc"]["lag_hand_ms"] <= m["na"]["lag_hand_ms"] + 10
dec = {"pilots": m, "zigzag_off": no_zz, "close_off": no_close}
json.dump(dec, open(out, "w"), indent=1)
print(json.dumps(dec))
PYEOF
  ) >> "$LOG/night2.out" 2>&1 && mark decision || { say "decision FAILED"; exit 1; }
fi
ZZ_OFF=$($PY -c "import json; print(int(json.load(open('$LOG/decision.json'))['zigzag_off']))")
CL_OFF=$($PY -c "import json; print(int(json.load(open('$LOG/decision.json'))['close_off']))")
close_flags() { [ "$1" = 1 ] && echo "--p-close 0.0 --no-close-renders" || echo "--p-close 0.3"; }
ZZ=(); [ "$ZZ_OFF" = 1 ] && ZZ=(--next-weights '{"zigzag": 0.0}')
say "decision: zigzag off $ZZ_OFF, close data off $CL_OFF (nz2b flips the close data)"

# 2. trainings
COMMON=(--pose-hand-calib "$CAL/posehands.json" --hand-loss "$CAL/handloss.json" --pool "$DATA/merger/pool5" --hand-input
        --hand-enc "$RUNS/jh2/best.pt" --body-enc "$DATA/m1/runs/jb3/best.pt" --no-arm-calib --p-real 0.15
        --next --lever-smooth --fast --hand-residual --keep-ckpts)
train() {  # name device close_off
  local name=$1 dev=$2 coff=$3
  done_ "$name" && { say "$name done already"; return 0; }
  local extra=(); [ -f "$RUNS/$name/last.pt" ] && extra=(--resume)
  say "$name start ($dev, close off $coff)"
  (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" -m mttrain.joint.train --name "$name" --stage 1 --steps 10000 \
     "${COMMON[@]}" "${ZZ[@]}" $(close_flags "$coff") --device "$dev" "${extra[@]}") >> "$LOG/$name.log" 2>&1 \
    || { say "$name FAILED"; return 1; }
  mark "$name"
}
train nz2 "$GPU_A" "$CL_OFF" & train nz2b "$GPU_B" $((1 - CL_OFF)) & wait
for n in nz2 nz2b; do done_ "$n" || { say "$n missing"; exit 1; }; done

# 3. real-recording metrics per kept step
if ! done_ real; then
  ok=1
  for n in nz2 nz2b; do
    for rec in hands-v1 seated-v1; do
      LM=$([ $rec = hands-v1 ] && echo "$LM1" || echo "$LM2")
      O=$LOG/real/$rec/$n; mkdir -p "$O"
      for ck in $(ls "$RUNS/$n"/step*.pt | sort -V); do
        s=$(basename "$ck" .pt)
        [ -f "$O/$s/joints.npy" ] && continue
        (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" "$ROOT/tools/joint/mhr_video.py" "$LM" "$ck" "$O/$s" \
           --body "$CAL/owner_body_scale.npy") >> "$LOG/real.log" 2>&1 || { say "mhr_video $n $s $rec FAILED"; ok=0; }
      done
      (cd "$ROOT/train" && "$PY" "$ROOT/tools/joint/real_metrics.py" "$LM" $(ls -d "$O"/step* | sort -V) --json "$LOG/real_${rec}_$n.json") \
        > "$LOG/real_${rec}_$n.txt" 2>> "$LOG/real.log" || ok=0
    done
  done
  (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" "$ROOT/tools/joint/wrist_paths.py" "$LM1" "$RUNS/fz1/best.pt" "$RUNS/nz1/best.pt" \
     $(ls "$RUNS/nz2"/step*.pt | sort -V) $(ls "$RUNS/nz2b"/step*.pt | sort -V) --hand-enc "$RUNS/jh2/best.pt") > "$LOG/wrist_paths.txt" 2>> "$LOG/real.log" || ok=0
  [ $ok = 1 ] && mark real || say "real metrics FAILED (partial results kept)"
fi

# 4. synthetic evaluation
if ! done_ eval; then
  ok=1
  for n in nz2 nz2b; do cp "$RUNS/$n/last.pt" "$RUNS/$n/final.pt" 2>/dev/null; done
  for s in held-out interaction close; do
    (cd "$ROOT/train" && OMP_NUM_THREADS=4 guard "$PY" -m mttrain.joint.eval --sets "$s" --levers 0,0.5,1 \
       --ckpt "$RUNS/nz2/best.pt" --ckpt "$RUNS/nz2/final.pt" --ckpt "$RUNS/nz2b/best.pt" --ckpt "$RUNS/nz2b/final.pt" \
       --ckpt "$RUNS/fz1/best.pt" --ckpt "$RUNS/nz1/best.pt" --out "$LOG/eval_$s.json") > "$LOG/eval_$s.txt" 2>&1 || ok=0
  done
  [ $ok = 1 ] && mark eval || say "evaluation FAILED"
fi

# 5. overlay videos (hands-v1, owner proportions)
VID=$DATA/videos/hands-v1-night2; mkdir -p "$VID"
for n in nz2 nz2b; do
  for w in best final; do
    k=${n}-$w
    done_ "ov_$k" && continue
    (cd "$ROOT/train" && guard bash -c "
      $PY $ROOT/tools/joint/mhr_video.py $LM1 $RUNS/$n/$w.pt $VID/$k --body $CAL/owner_body_scale.npy &&
      cd $ROOT && MT_TRANSPARENT=1 blender -b -t 8 --python tools/render/render_blender.py -- $VID/$k/seq.npz $VID/$k/mesh > /dev/null &&
      cd $ROOT/train && $PY $ROOT/tools/joint/webcam_overlay.py $MAIN/$SESSION/video.webm $VID/$k $VID/$k-overlay.mp4") >> "$LOG/video.log" 2>&1 \
      && mark "ov_$k" || say "overlay $k FAILED"
  done
done
say "all done"
