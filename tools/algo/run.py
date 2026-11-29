"""Run the deterministic tracker (`mtcore.algo`) over a recorded landmarks file.

    python tools/algo/run.py <landmarks.jsonl> <out.npz> [--lever 0.5] [--body scale.npy] [--no-filter]

Writes times, G, fingers, root (the joint model's output layout; `tools/joint/mhr_video.py --outputs` reads it).
"""

import argparse
import json
import time

import numpy as np

from mtcore.algo.tracker import AlgoTracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("landmarks")
    ap.add_argument("out")
    ap.add_argument("--lever", type=float, default=0.5)
    ap.add_argument("--body", help="MHR scale parameters (.npy), the performer's proportions")
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--cfg", default="{}", help="JSON overrides of tracker.CFG")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.landmarks) if l.strip()]
    tr = AlgoTracker(body_scale=np.load(a.body) if a.body else None, lever=a.lever, cfg=json.loads(a.cfg),
                     filt=not a.no_filter)
    t0 = time.time()
    times, G, F, root = tr.run(rows)
    dt = (time.time() - t0) / len(rows)
    np.savez(a.out, times=times, G=G.astype(np.float32), fingers=F.astype(np.float32), root=root.astype(np.float32))
    print(f"{len(rows)} frames, {dt * 1000:.1f} ms/frame -> {a.out}")


if __name__ == "__main__":
    main()
