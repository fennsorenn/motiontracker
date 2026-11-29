"""The deterministic tracker on the rendered sets with ground truth, with the joint model's metrics and score
(`mttrain.joint.eval.JointEval`), next to learned checkpoints on the same code path.

    python tools/algo/rendereval.py [--sets held-out,interaction,close] [--ckpt .../s2h/step750.pt ...]
        [--cfg '{...}'] [--lever 0.5] [--out eval.json]

The score is JointEval's without the drift term (drift is measured against the learned hand model on a long real
recording; the tracker has no state that could drift).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mtcore.algo.tracker import AlgoTracker
from mtcore.paths import DATA


def score(m):
    tw = m["twist"]
    nan0 = lambda v: v if v == v else 0.0
    return (m["dir"] + m["palm"] + 20 * m["height_abs"] + 30 * (1 - min(tw, 1.0) if tw == tw else 1.0)
            + abs(m["lag"]) / 10 + 10 * max(0.0, m["wig"] - m["wig_truth"])
            + 2 * m["tip_cm"] + 2 * nan0(m["tip_between_cm"]) + 2 * m["rel2d_cm"] + m["hands_dist_cm"]
            + nan0(m["lost_wrist_cm"]) + 2 * nan0(m["onset_jump_cm"]))


KEYS = ("dir", "palm", "twist", "lag", "wig", "wig_truth", "tip_cm", "tip_between_cm", "rel2d_cm", "fing_deg",
        "hands_dist_cm", "lost_wrist_cm", "onset_jump_cm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="held-out")
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--lever", type=float, default=0.5)
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(4)
    from mttrain.joint.eval import JointEval, load_joint
    from mttrain.joint.renderdata import CLOSE_EVAL, INTERACTION_EVAL
    from mttrain.merger.eval3 import ALL, HELD_OUT
    from mttrain.merger.rendereval import SELECT
    sets = {"held-out": HELD_OUT, "all": ALL, "select": SELECT, "interaction": INTERACTION_EVAL, "close": CLOSE_EVAL}
    cfg = json.loads(a.cfg)
    res = {}
    for sn in a.sets.split(","):
        ev = JointEval(select=sets[sn], name=sn)
        tr = AlgoTracker(cfg=cfg, lever=a.lever, filt=not a.no_filter)
        t0 = time.time()

        def track(i, sq):
            rows = [json.loads(l) for l in open(DATA / sq["name"] / "landmarks.jsonl") if l.strip()]
            _, G, F, root = tr.run(rows)
            f = lambda x: torch.tensor(x, dtype=torch.float32)
            return f(G), f(F), f(root)
        m = ev.system_metrics(track)
        m["score"] = score(m)
        res[f"{sn}/algo"] = m
        print(f"{sn:12s} {'algo':18s} " + " ".join(f"{k} {m[k]:.2f}" for k in KEYS) + f" | score {m['score']:.1f}"
              f" ({time.time() - t0:.0f} s)", flush=True)
        for c in a.ckpt:
            mdl = load_joint(c)
            nm = f"{Path(c).parent.name}/{Path(c).stem}"
            m = ev.model_metrics(mdl, 0.5, drift=False)
            m["score"] = score(m)
            res[f"{sn}/{nm}"] = m
            print(f"{sn:12s} {nm:18s} " + " ".join(f"{k} {m[k]:.2f}" for k in KEYS) + f" | score {m['score']:.1f}", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
