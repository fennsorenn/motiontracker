"""Merger v3 final comparison (plan `dev-notes/plans/m4-merger-v3.md`, "Acceptance"): the held-out renders (not in
`rendereval.SELECT`), corrected twist measure, signed lag; systems: the base pose, p3 alone (the body pose with each
seen wrist fully the hand model's), mg3, and v3 checkpoints at several lever values, plus their predicted poses
(+50 / +100 ms) at lever 0.5; drift on the long recording for v3.

    uv run python -m mttrain.merger.eval3 --ckpt data/merger/runs/mga1-3/best.pt [--ckpt ...] --out eval3.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..skeleton import OUT_JOINTS
from . import batch as BT
from .batch import MERGER, globals_from_locals, locals_from_globals
from .model import OFFSETS, corrected, frame_inputs, load_merger
from .model3 import MergerAbs
from .rendereval import LONG, M1, SELECT, RenderEval, rollout

ALL = [f"m1/renders/contact1/seq{i:02d}" for i in range(8)] + [f"m4/renders/hands1/seq{i:02d}" for i in range(10)] + \
      [f"m4/renders/pairs1/seq{i:02d}" for i in range(10)]
HELD_OUT = [s for s in ALL if s not in SELECT]


def p3_alone(b):
    G = globals_from_locals(b["body"]["rot"][0].clone())
    for s in "lr":
        lost = b["hand"][s]["lost"][0]
        j = BT.J[f"{s}_wrist"]
        G[:, j] = torch.where(lost[:, None, None], G[:, j], b["hand"][s]["G"][0])
    return locals_from_globals(G).numpy().astype(np.float64), torch.stack([b["hand"][s]["fingers"][0] for s in "lr"], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--mg3", default=str(MERGER / "runs" / "mg3" / "best.pt"))
    ap.add_argument("--levers", default="0,0.5,1")
    ap.add_argument("--sets", default="held-out", choices=["held-out", "all", "select"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sel = {"held-out": HELD_OUT, "all": ALL, "select": SELECT}[a.sets]
    rv = RenderEval(select=sel, cache=MERGER / "calib" / f"v3_render_cache_{a.sets}.pt")
    mg3 = load_merger(torch.load(a.mg3, map_location="cpu", weights_only=False)).eval()

    def mg3_track(sq):
        b = sq["b"]
        feats = frame_inputs(b, mg3.nj, mg3.root)
        T = feats.shape[1]
        idx = torch.tensor([[max(0, i - o) for o in OFFSETS] for i in range(T)])
        with torch.no_grad():
            out = mg3(feats[0, idx])
        L = corrected(b["base"][0, :, :mg3.nj], out["res"]).numpy().astype(np.float64)
        return L, torch.stack([b["hand"][s]["fingers"][0] for s in "lr"], 1) + out["fingers_res"]

    systems = {"base": lambda sq: (sq["b"]["base"][0].numpy().astype(np.float64),
                                   torch.stack([sq["b"]["hand"][s]["fingers"][0] for s in "lr"], 1)),
               "p3 alone": lambda sq: p3_alone(sq["b"]), "mg3": mg3_track}
    res = {}
    for name, fn in systems.items():
        res[name] = rv.track_metrics(fn)
        print(name, json.dumps(res[name]), flush=True)
    for c in a.ckpt:
        m = MergerAbs()
        m.load_state_dict(torch.load(c, map_location="cpu", weights_only=False)["model"])
        m.eval()
        nm = Path(c).parent.name
        for lv in [float(x) for x in a.levers.split(",")]:
            r = rv.track_metrics(lambda sq: rollout(m, sq["b"], sq["times"], lv)[:2])
            r.update(rv.drift(m, lv))
            res[f"{nm}@{lv:g}"] = r
            print(f"{nm}@{lv:g}", json.dumps(r), flush=True)
        for ps, lbl in ((1, "+50ms"), (2, "+100ms")):
            r = rv.track_metrics(lambda sq: rollout(m, sq["b"], sq["times"], 0.5, pose_set=ps)[:2])
            res[f"{nm}@0.5{lbl}"] = r
            print(f"{nm}@0.5{lbl}", json.dumps(r), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print()
    print(f"{'system':22s} {'hand dir':>8s} {'palm':>6s} {'twist':>6s} {'lag':>5s} {'wiggle':>12s}  {'height bias by true height':>34s}  drift wrist/fingers (first -> last 16 s)")
    for name, r in res.items():
        hb = " ".join(f"{x:+.2f}" for x in r["height_bias"])
        dr = f"{r['drift_wrist'][0]:.0f}->{r['drift_wrist'][-1]:.0f} / {r['drift_fing'][0]:.0f}->{r['drift_fing'][-1]:.0f}" if "drift_wrist" in r else ""
        print(f"{name:22s} {r['dir']:8.1f} {r['palm']:6.1f} {r['twist']:6.2f} {r['lag']:5.0f} {r['wig']:5.2f} ({r['wig_truth']:.2f})  {hb:>34s}  {dr}")


if __name__ == "__main__":
    main()
