"""Merger v2 evaluation on the rendered sets (plan `dev-notes/plans/m4-merger-deltas.md`, "Comparison"): the
measurements of 2026-11-23 for mg3, the base pose (hand-written combination), and v2 delta checkpoints at several
lever values, all on the same part outputs and against the truth (gt.jsonl, AvatarSample_D):

- wrist height above the shoulder line (shoulder widths), median per true-height bin;
- hand-direction error and palm-normal error (deg, median);
- twist slope against the truth (1 = full range; forearms twisting > 40 deg);
- wrist lag behind the truth (ms) and per-frame wiggle of the hand direction (deg; truth's own in brackets).

    uv run python -m mttrain.merger.eval2 --ckpt data/merger/runs/mgd1-c/best.pt [--ckpt ...] --out eval.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mtcore.convert import vrm_fk
from mtcore.facepose import CanonicalFace
from mtcore.hand_features import palm_frame
from mtcore.mhr import load, positions, skeleton_state
from mtcore.paths import AVATARS, DATA
from mtcore.vrm import load_vrm

from ..gpugen.geom import quat_to_mat
from ..hands.evaluate2 import LearnedPair
from ..hands.model import OUT_IDX
from ..hands.skeleton import HandFK
from ..infer import Runner
from . import batch as BT
from .batch import MERGER, globals_from_locals, locals_from_globals
from .model import OFFSETS, corrected, frame_inputs, load_merger
from .model2 import MergerDelta, prev_vector
from .model import apply_root
from .run import P3, finger_locals, part_outputs

SETS = ["m1/renders/contact1", "m4/renders/hands1", "m4/renders/pairs1"]
import os
if os.environ.get("EVAL2_SETS"):
    SETS = os.environ["EVAL2_SETS"].split(",")
REST = {k: np.asarray(v, float) for k, v in load_vrm(AVATARS / "AvatarSample_D.vrm")[2].items()}
PTS = ["upperChest", "hips"] + [f"{s}{b}" for s in ("left", "right") for b in ("UpperArm", "LowerArm", "Hand",
                                                                               "MiddleProximal", "IndexProximal", "LittleProximal")]
BINS = [(-9, -1.0), (-1.0, -0.5), (-0.5, 0.0), (0.0, 0.3), (0.3, 9)]


def fk_pts(bones):
    loc = {b: np.asarray(q, float) for b, q in bones.items()}
    for b in REST:
        loc.setdefault(b, np.array([0, 0, 0, 1.0]))
    P = vrm_fk(loc, REST)[0]
    return np.array([P[b] for b in PTS])


I = {p: i for i, p in enumerate(PTS)}


def side_vecs(X, s):
    g = lambda b: X[:, I[f"{s}{b}"]]
    fore = g("Hand") - g("LowerArm"); fore /= np.linalg.norm(fore, axis=1, keepdims=True)
    hand = g("MiddleProximal") - g("Hand"); hand /= np.linalg.norm(hand, axis=1, keepdims=True)
    palm = np.cross(g("MiddleProximal") - g("Hand"), g("IndexProximal") - g("LittleProximal"))
    palm /= np.linalg.norm(palm, axis=1, keepdims=True)
    up_arm = g("LowerArm") - g("UpperArm")
    proj = lambda v: v - np.sum(v * fore, 1, keepdims=True) * fore
    a, b = proj(palm), proj(up_arm)
    a /= np.linalg.norm(a, axis=1, keepdims=True); b /= np.linalg.norm(b, axis=1, keepdims=True)
    tw = np.degrees(np.unwrap(np.arctan2(np.sum(np.cross(b, a) * fore, 1), np.sum(a * b, 1))))
    up = X[:, I["upperChest"]] - X[:, I["hips"]]; up /= np.linalg.norm(up, axis=1, keepdims=True)
    sh = (X[:, I["leftUpperArm"]] + X[:, I["rightUpperArm"]]) / 2
    sw = np.linalg.norm(X[:, I["leftUpperArm"]] - X[:, I["rightUpperArm"]], axis=1)
    h = np.sum((g("Hand") - sh) * up, 1) / sw
    return {"tw": tw, "palm": palm, "hand": hand, "h": h, "wrist": g("Hand")}


ang = lambda a, b: np.degrees(np.arccos(np.clip(np.sum(a * b, -1), -1, 1)))


def lag_ms(t, x, y):
    tg = np.arange(t[0] + 500, t[-1], 10.0)
    yi = np.stack([np.interp(tg, t, y[:, c]) for c in range(3)], 1)
    errs = [np.mean(np.linalg.norm(np.stack([np.interp(tg + L, t, x[:, c]) for c in range(3)], 1) - yi, axis=1))
            for L in range(0, 401, 10)]
    return 10 * int(np.argmin(errs))


def delta_track(model, b, lever):
    feats = frame_inputs(b, model.nj, True)[0]
    T = feats.shape[0]
    idx = torch.tensor([[max(0, t - o) for o in OFFSETS] for t in range(T)])
    G = globals_from_locals(b["base"][:, 0])
    st = {"G": G, "fingers": torch.stack([b["hand"][s]["fingers"][:, 0] for s in "lr"], 1),
          "root": b["body"]["root"][:, 0], "up": b["body"]["up"][:, 0]}
    Ls, Fs = [], []
    lt = torch.full((1,), float(lever))
    with torch.no_grad():
        for t in range(T):
            out = model(feats[idx[t]][None], prev_vector(st["G"], st["fingers"], st["root"], st["up"]), lt)
            G = st["G"] @ out["res"]
            root, up = apply_root(st["root"], st["up"], out)
            st = {"G": G, "fingers": st["fingers"] + out["fingers_res"], "root": root, "up": up}
            Ls.append(locals_from_globals(G)[0]); Fs.append(st["fingers"][0])
    return torch.stack(Ls).numpy().astype(np.float64), torch.stack(Fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--mg3", default=str(MERGER / "runs" / "mg3" / "best.pt"))
    ap.add_argument("--levers", default="0,0.5,1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    levers = [float(x) for x in a.levers.split(",")]
    ch = load(); pn = list(ch.parameter_transform.names); jn = list(ch.skeleton.joint_names)
    ck3 = torch.load(a.mg3, map_location="cpu", weights_only=False)
    m1p = Path(ck3["config"]["m1"])
    if not m1p.exists():  # stored relative to the main checkout's train/: resolve inside DATA
        m1p = DATA / Path(*m1p.parts[m1p.parts.index("data") + 1:])
    runner = Runner(m1p, "AvatarSample_D")
    hfk = HandFK(ch)
    pair = LearnedPair(P3, hfk)
    fc = json.load(open(MERGER / "calib" / "face.json"))
    rest = skeleton_state(ch, np.zeros(len(pn)))
    rest_head = quat_to_mat(torch.tensor(rest[jn.index("c_head"), 3:7], dtype=torch.float32)).numpy()
    P0 = positions(ch, np.zeros((1, len(pn)), np.float32))[0]
    F_rest = {s: torch.tensor(palm_frame(P0[hfk.mp21[s]])[1], dtype=torch.float32) for s in "lr"}
    BT.blend_bank()
    conv = runner.pose.conv
    mg3 = load_merger(ck3).eval()
    deltas = {}
    for c in a.ckpt:
        m = MergerDelta(); m.load_state_dict(torch.load(c, map_location="cpu", weights_only=False)["model"]); m.eval()
        deltas[Path(c).parent.name] = m
    acc = {}

    def add(name, X, Xt, t):
        r = acc.setdefault(name, {"h": [], "ht": [], "dir": [], "palm": [], "slope": [], "lag": [], "wig": [], "wig_t": []})
        for s in ("left", "right"):
            v, vt = side_vecs(X, s), side_vecs(Xt, s)
            r["h"].append(v["h"]); r["ht"].append(vt["h"])
            r["dir"].append(ang(v["hand"], vt["hand"])); r["palm"].append(ang(v["palm"], vt["palm"]))
            if np.ptp(vt["tw"]) > 40:
                tp = v["tw"] - np.median(v["tw"] - vt["tw"])
                r["slope"].append(np.linalg.lstsq(np.vstack([vt["tw"], np.ones_like(vt["tw"])]).T, tp, rcond=None)[0][0])
            r["lag"].append(lag_ms(t, v["wrist"], vt["wrist"]))
            w = lambda d: ang(d[1:-1], (d[:-2] + d[2:]) / np.linalg.norm(d[:-2] + d[2:], axis=1, keepdims=True))
            r["wig"].append(np.median(w(v["hand"]))); r["wig_t"].append(np.median(w(vt["hand"])))

    for sd in SETS:
        for d in sorted((DATA / sd).glob("seq*")):
            rows = [json.loads(l) for l in open(d / "landmarks.jsonl") if l.strip()]
            times, b = part_outputs(rows, runner, pair, CanonicalFace(), np.array(fc["offset"]), rest_head, F_rest, BT.ARKIT)
            gt = [json.loads(l) for l in open(d / "gt.jsonl") if l.strip()]
            gt_t = np.array([g["t"] for g in gt])
            t = times * 1000
            k = np.clip(np.searchsorted(gt_t, t + 0.5, side="right") - 1, 0, len(gt) - 1)
            Xt = np.array([fk_pts(gt[i]["bones"]) for i in k])
            T = len(times)
            tracks = {"base": (b["base"][0].numpy().astype(np.float64), torch.stack([b["hand"][s]["fingers"][0] for s in "lr"], 1))}
            feats = frame_inputs(b, mg3.nj, mg3.root)
            idx = torch.tensor([[max(0, i - o) for o in OFFSETS] for i in range(T)])
            with torch.no_grad():
                out = mg3(feats[0, idx])
            L3 = corrected(b["base"][0, :, :mg3.nj], out["res"]).numpy().astype(np.float64)
            tracks["mg3"] = (L3, torch.stack([b["hand"][s]["fingers"][0] for s in "lr"], 1) + out["fingers_res"])
            for name, m in deltas.items():
                for lv in levers:
                    tracks[f"{name}@{lv:g}"] = delta_track(m, b, lv)
            for name, (L, F) in tracks.items():
                bones = runner.vrm(L)
                q = {}
                for kk, s in enumerate("lr"):
                    qq = np.zeros((T, 27), np.float32); qq[:, OUT_IDX] = F[:, kk].numpy(); q[s] = np.clip(qq, hfk.lo, hfk.hi)
                fl = finger_locals(conv, hfk, ch, q)
                X = np.array([fk_pts({**{n: bones[n][i] for n in bones}, **{n: v[i] for n, v in fl.items()}}) for i in range(T)])
                add(name, X, Xt, t)
            print(f"{sd}/{d.name}", flush=True)
    res = {}
    for name, r in acc.items():
        h, ht = np.concatenate(r["h"]), np.concatenate(r["ht"])
        res[name] = {"height": {f"{lo:+.1f}": (float(np.median(h[(ht >= lo) & (ht < hi)])), float(np.median(ht[(ht >= lo) & (ht < hi)])))
                                for lo, hi in BINS if ((ht >= lo) & (ht < hi)).sum() > 20},
                     "dir": float(np.median(np.concatenate(r["dir"]))), "palm": float(np.median(np.concatenate(r["palm"]))),
                     "slope": float(np.median(r["slope"])) if r["slope"] else None, "lag": float(np.median(r["lag"])),
                     "wig": float(np.median(r["wig"])), "wig_truth": float(np.median(r["wig_t"]))}
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{'system':16s} {'hand dir':>8s} {'palm':>6s} {'twist':>6s} {'lag':>5s} {'wiggle':>12s}   wrist height by true height")
    for name, r in res.items():
        hs = "  ".join(f"{v[1]:+.2f}->{v[0]:+.2f}" for v in r["height"].values())
        print(f"{name:16s} {r['dir']:8.1f} {r['palm']:6.1f} {r['slope'] or float('nan'):6.2f} {r['lag']:5.0f} "
              f"{r['wig']:5.2f} ({r['wig_truth']:.2f})   {hs}")


if __name__ == "__main__":
    main()
