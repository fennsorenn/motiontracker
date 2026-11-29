"""Quick per-part analysis of the deterministic tracker on rendered sets (parallel over sequences), for tuning:
hand direction error and zigzag with the hand seen / lost, forearm and upper arm direction errors, spine, head and
finger errors, against the truth's rest-relative globals.

    python tools/algo/analyse.py [--sets held-out] [--cfg '{...}'] [--filter '{...}'] [--workers 8]
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from mtcore.paths import DATA

J = None


def geo(A, B):
    C = np.einsum("...ji,...jk->...ik", A, B)
    return np.degrees(np.arccos(np.clip((np.trace(C, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def ang(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def zig(d):
    m = d[:-2] + d[2:]
    return ang(d[1:-1], m / np.linalg.norm(m, axis=-1, keepdims=True))


def one(args):
    name, Gt, Ft, cfg, fcfg, lever, qscale = args
    from mtcore.algo.filter import PARTS
    from mtcore.algo.tracker import AlgoTracker, OUT_JOINTS
    bs = None
    if cfg.get("_true_body"):  # upper bound: the render's true proportions
        from mtcore.algo.skel import Skel
        sk = Skel()
        z = np.load(DATA / name / "seq.npz")
        bs = z["mp"][0, [i for i, n in enumerate(sk.params) if n.startswith("scale_")]]
    elif cfg.get("_body"):  # a fixed proportions file (MHR scale parameters)
        bs = np.load(cfg["_body"])
    tr = AlgoTracker(cfg=cfg, lever=lever, filt=fcfg is not False, body_scale=bs)
    if fcfg:
        tr.filt.parts.update({k: tuple(v) for k, v in fcfg.items()})
    if tr.filt and cfg.get("_adapt") is not None:
        tr.filt.adapt = cfg["_adapt"]
    if tr.filt and qscale != 1.0:
        tr.filt.parts = {k: (v[0] * qscale,) + tuple(v[1:]) for k, v in tr.filt.parts.items()}
    rows = [json.loads(l) for l in open(DATA / name / "landmarks.jsonl") if l.strip()]
    if cfg.get("_ref"):  # a cached learned system (tools/algo/cache_learned.py)
        z = np.load(f"{cfg['_ref']}/{name.replace('/', '__')}.npz")
        G, F = z["G"].astype(np.float64), z["fingers"].astype(np.float64)
    else:
        _, G, F, root = tr.run(rows)
    s = tr.s
    jx = OUT_JOINTS.index
    out = {}
    for k, side in (("l", "left"), ("r", "right")):
        seen = np.array([bool(r.get(f"{side}Hand")) for r in rows])
        jw = s.j[f"{k}_wrist"]
        d_rest = s.rest_X[s.j[f"{k}_middle1"]] - s.rest_X[jw]
        d_rest /= np.linalg.norm(d_rest)
        hd = G[:, jx(f"{k}_wrist")] @ d_rest
        hdt = Gt[:, jx(f"{k}_wrist")] @ d_rest
        e = ang(hd, hdt)
        z, zt = zig(hd), zig(hdt)
        for nm, m in (("seen", seen), ("lost", ~seen)):
            out.setdefault(f"hand_dir_{nm}", []).append(e[m])
            out.setdefault(f"hand_zig_{nm}", []).append(z[m[1:-1]])
        out.setdefault("hand_zig_truth", []).append(zt)
        # lag of the wrist's rotation speed against the truth's (ms, cross-correlation, as real_metrics.lag)
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "joint"))
        from real_metrics import lag as xlag, rot_speed
        t = np.array([r["t"] for r in rows]) / 1000.0
        dt = float(np.median(np.diff(t)))
        sp, spt = rot_speed(G[:, jx(f"{k}_wrist")], dt), rot_speed(Gt[:, jx(f"{k}_wrist")], dt)
        out.setdefault("lag_wrist", []).append(np.array([xlag(sp, spt, np.ones(len(sp), bool), dt)[0]]))
        spf, spft = rot_speed(G[:, jx(f"{k}_lowarm")], dt), rot_speed(Gt[:, jx(f"{k}_lowarm")], dt)
        out.setdefault("lag_fore", []).append(np.array([xlag(spf, spft, np.ones(len(sp), bool), dt)[0]]))
        for jn, a, b in (("fore", "lowarm", "wrist"), ("upper", "uparm", "lowarm")):
            da = s.rest_X[s.j[f"{k}_{b}"]] - s.rest_X[s.j[f"{k}_{a}"]]
            da /= np.linalg.norm(da)
            e2 = ang(G[:, jx(f"{k}_{a}")] @ da, Gt[:, jx(f"{k}_{a}")] @ da)
            out.setdefault(f"{jn}_dir", []).append(e2)
            if jn == "upper":
                el = np.array([bool(r.get("pose")) and np.asarray(r["pose"])[13 if k == "l" else 14, 3] > 0.7
                               and abs(np.asarray(r["pose2d"])[13 if k == "l" else 14, 1] - 0.5) < 0.48 for r in rows])
                out.setdefault("upper_dir_elbow_seen", []).append(e2[el])
                out.setdefault("upper_dir_elbow_out", []).append(e2[~el])
                out.setdefault("elbow_out_frac", []).append(np.array([1.0 - el.mean()]))
            if jn == "fore":
                out.setdefault("fore_dir_lost", []).append(e2[~seen])
                # the hand relative to the forearm (wrist bend + twist), lost frames
                Lr = np.swapaxes(G[:, jx(f"{k}_lowarm")], -1, -2) @ G[:, jx(f"{k}_wrist")]
                Lt = np.swapaxes(Gt[:, jx(f"{k}_lowarm")], -1, -2) @ Gt[:, jx(f"{k}_wrist")]
                out.setdefault("wrist_local_lost", []).append(geo(Lr, Lt)[~seen])
                out.setdefault("wrist_local_seen", []).append(geo(Lr, Lt)[seen])
        out.setdefault("fing", []).append(np.degrees(np.abs(F[:, "lr".index(k)] - Ft[:, "lr".index(k)]).mean(-1))[seen])
    out["spine"] = [geo(G[:, jx("c_spine3")], Gt[:, jx("c_spine3")])]
    out["head"] = [geo(G[:, jx("c_head")], Gt[:, jx("c_head")])]
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="held-out")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--filter", default="{}", help="JSON part -> [q, r, r_lost, key] overrides, or false")
    ap.add_argument("--lever", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--qscale", type=float, default=1.0, help="scale every part's process noise")
    a = ap.parse_args()
    from mttrain.skeleton import fk
    jobs = []
    for sn in a.sets.split(","):
        data = torch.load(DATA / "joint" / "calib" / f"render_raw_{sn}.pt", weights_only=False)["data"]
        for sq in data["seqs"]:
            t = sq["truth"]
            Gt, _ = fk(t["rot"][None].double(), t["off"][None].double())
            jobs.append((sq["name"], Gt[0].numpy(), t["fingers"].numpy(), json.loads(a.cfg), json.loads(a.filter), a.lever, a.qscale))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs))
    agg = {}
    for _, o in res:
        for k, v in o.items():
            agg.setdefault(k, []).extend(v)
    line = []
    for k in ("hand_dir_seen", "hand_dir_lost", "hand_zig_seen", "hand_zig_lost", "hand_zig_truth", "fore_dir", "fore_dir_lost",
              "wrist_local_seen", "wrist_local_lost", "upper_dir", "upper_dir_elbow_seen", "upper_dir_elbow_out", "elbow_out_frac", "spine", "head", "fing", "lag_wrist", "lag_fore"):
        v = np.concatenate(agg[k]) if agg.get(k) else np.array([np.nan])
        line.append(f"{k} {np.median(v):.2f}")
    print(" | ".join(line), flush=True)


if __name__ == "__main__":
    main()
