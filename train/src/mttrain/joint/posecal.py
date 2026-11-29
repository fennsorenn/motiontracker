"""Calibration of MediaPipe's pose hand points (MP33 15-22: wrist, pinky, index, thumb) against the truth, on the renders
(real Holistic output) and on the synthetic observations (`gpugen`), for the joint model's training data (owner,
2026-11-25: the joint model leaned on these points, which are accurate in synthetic data but poor on real footage;
realistic errors are mostly trailing and twist).

Per side, on frames with the true elbow bent >= 35 deg and the arm's points visible:
- **twist**: roll of the hand-point plane (normal of (index - wrist) x (pinky - wrist)) about the forearm (elbow ->
  wrist), measured from the upper arm, so it is independent of the global frame; observed vs true: circular gain
  (`rendereval.twist_gain`), offset and residual spread (deg), residual autocorrelation at 0.1 s;
- **trailing**: lag (ms) of the wrist bend (forearm vs wrist -> mid of index and pinky) and of the elbow bend behind
  the true ones (`rendereval.lag_signed` on these frame-invariant angles).

    uv run python -m mttrain.joint.posecal --out data/joint/calib/posehands.json
"""

import argparse
import json
import math

import numpy as np
import torch

from mtcore.landmarks import LandmarkModel
from mtcore.mhr import load, skeleton_state
from mtcore.paths import DATA

from ..gpugen.fk import MhrFK
from ..gpugen.geom import Landmarks
from ..merger.rendereval import SELECT, lag_signed, twist_gain

SIDES = {"l": dict(sh=11, el=13, wr=15, pinky=17, index=19, thumb=21), "r": dict(sh=12, el=14, wr=16, pinky=18, index=20, thumb=22)}


def twist_angles(X, s):
    """X (T, 33, 3) -> twist (T,) deg, elbow bend (T,) deg."""
    p = SIDES[s]
    a = X[:, p["wr"]] - X[:, p["el"]]
    a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-9)
    u = X[:, p["sh"]] - X[:, p["el"]]
    r = u - (u * a).sum(1, keepdims=True) * a
    r = r / np.linalg.norm(r, axis=1, keepdims=True).clip(1e-9)
    n = np.cross(X[:, p["index"]] - X[:, p["wr"]], X[:, p["pinky"]] - X[:, p["wr"]])
    if s == "r":
        n = -n
    n = n - (n * a).sum(1, keepdims=True) * a
    n = n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
    ang = np.degrees(np.arctan2((np.cross(r, n) * a).sum(1), (r * n).sum(1)))
    bend = np.degrees(np.arccos(np.clip(-(a * (u / np.linalg.norm(u, axis=1, keepdims=True).clip(1e-9))).sum(1), -1, 1)))
    return ang, 180.0 - bend


def bends(X, s):
    """Frame-invariant scalars (T, 3): elbow bend, wrist bend (forearm vs hand direction), twist (deg / 100)."""
    p = SIDES[s]
    u = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)
    f = u(X[:, p["wr"]] - X[:, p["el"]])
    h = u(0.5 * (X[:, p["index"]] + X[:, p["pinky"]]) - X[:, p["wr"]])
    ua = u(X[:, p["el"]] - X[:, p["sh"]])
    e = np.degrees(np.arccos(np.clip((ua * f).sum(1), -1, 1)))
    w = np.degrees(np.arccos(np.clip((f * h).sum(1), -1, 1)))
    return np.stack([e, w, np.zeros_like(e)], 1) / 100.0


def stats(pairs):
    """pairs: list of (t ms (T,), observed X (T, 33, 3), true X (T, 33, 3), ok (T,) bool) per sequence."""
    out = {}
    for s in "lr":
        gains, res_all, rho, lag_dir, lag_wr = [], [], [], [], []
        for t, Xo, Xt, ok in pairs:
            tw_o, _ = twist_angles(Xo, s)
            tw_t, bend = twist_angles(Xt, s)
            bent = ok & (bend >= 35)
            k = twist_gain(tw_o, tw_t, bent)
            if k is not None:
                gains.append(k)
            if bent.sum() > 20:
                res = (tw_o - tw_t + 180) % 360 - 180
                res_all.append(res[bent])
                rr = res.copy()
                rr[~bent] = np.nan
                dt = np.median(np.diff(t))
                step = max(1, int(round(100 / dt)))
                a, b = rr[:-step], rr[step:]
                m = np.isfinite(a) & np.isfinite(b)
                if m.sum() > 20:
                    rho.append(np.corrcoef(a[m], b[m])[0, 1])
            if ok.sum() > 50 and t[-1] - t[0] > 3000:
                bo, bt = bends(Xo, s), bends(Xt, s)
                lag_wr.append(lag_signed(t, bo * [1, 0, 0], bt * [1, 0, 0]))  # elbow bend: the arm's trailing
                lag_dir.append(lag_signed(t, bo * [0, 1, 0], bt * [0, 1, 0]))  # wrist bend: the hand points' trailing
        r = np.concatenate(res_all) if res_all else np.zeros(1)
        off = math.degrees(np.angle(np.mean(np.exp(1j * np.radians(r)))))
        rc = (r - off + 180) % 360 - 180
        out[s] = {"gain": float(np.median(gains)) if gains else None, "n_gain": len(gains), "offset_deg": round(off, 1),
                  "resid_sd_deg": round(float(np.std(rc)), 1), "resid_mad_deg": round(float(np.median(np.abs(rc))), 1),
                  "rho_0.1s": round(float(np.median(rho)), 3) if rho else None,
                  "lag_wrist_bend_ms": float(np.median(lag_dir)) if lag_dir else None,
                  "lag_elbow_bend_ms": float(np.median(lag_wr)) if lag_wr else None}
    return out


def torso_frame(X):
    """Landmarks (T, 33, 3) -> torso axes (T, 3, 3) rows: lateral (left shoulder - right), up (hips -> shoulders), fwd."""
    lat = X[:, 11] - X[:, 12]
    lat = lat / np.linalg.norm(lat, axis=1, keepdims=True).clip(1e-9)
    up = 0.5 * (X[:, 11] + X[:, 12]) - 0.5 * (X[:, 23] + X[:, 24])
    up = up - (up * lat).sum(1, keepdims=True) * lat
    up = up / np.linalg.norm(up, axis=1, keepdims=True).clip(1e-9)
    return np.stack([lat, up, np.cross(lat, up)], 1)


def arm_dirs(X):
    """(T, 33, 3) -> per side: upper arm and forearm directions in the torso frame (T, 3) each, elbow bend (T,) deg."""
    F = torso_frame(X)
    out = {}
    for s, (sh, el, wr) in (("l", (11, 13, 15)), ("r", (12, 14, 16))):
        ua, fa = X[:, el] - X[:, sh], X[:, wr] - X[:, el]
        ua = ua / np.linalg.norm(ua, axis=1, keepdims=True).clip(1e-9)
        fa = fa / np.linalg.norm(fa, axis=1, keepdims=True).clip(1e-9)
        out[s] = (np.einsum("tij,tj->ti", F, ua), np.einsum("tij,tj->ti", F, fa),
                  np.degrees(np.arccos(np.clip((ua * fa).sum(1), -1, 1))))
    return out


def arm_stats(pairs):
    """Observed vs true arm directions in the torso frame: angle error median / 90th pct, autocorrelation of the
    direction error at 0.1 s, elbow bend error (signed median = bias, spread)."""
    ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
    res = {}
    for part, k in (("upper_arm", 0), ("forearm", 1)):
        errs, rho = [], []
        for t, Xo, Xt, ok in pairs:
            do, dt_ = arm_dirs(Xo), arm_dirs(Xt)
            for s in "lr":
                e = ang(do[s][k], dt_[s][k])
                errs.append(e[ok])
                v = do[s][k] - dt_[s][k]
                step = max(1, int(round(100 / np.median(np.diff(t)))))
                a_, b_ = v[:-step][ok[:-step] & ok[step:]], v[step:][ok[:-step] & ok[step:]]
                if len(a_) > 20:
                    rho.append(np.mean([np.corrcoef(a_[:, c], b_[:, c])[0, 1] for c in range(3)]))
        e = np.concatenate(errs)
        res[part] = {"median_deg": round(float(np.median(e)), 1), "p90_deg": round(float(np.percentile(e, 90)), 1),
                     "rho_0.1s": round(float(np.nanmedian(rho)), 3)}
    be = []
    for t, Xo, Xt, ok in pairs:
        do, dt_ = arm_dirs(Xo), arm_dirs(Xt)
        for s in "lr":
            be.append((do[s][2] - dt_[s][2])[ok])
    be = np.concatenate(be)
    res["elbow_bend"] = {"bias_deg": round(float(np.median(be)), 1), "mad_deg": round(float(np.median(np.abs(be - np.median(be)))), 1)}
    return res


def render_pairs(select):
    ch = load()
    pn = list(ch.parameter_transform.names)
    rest = skeleton_state(ch, np.zeros(len(pn)))
    lm = Landmarks(LandmarkModel(ch, rest))
    fkm = MhrFK(ch, sorted(set(lm.joint.tolist())))
    pairs = []
    for sd in select:
        d = DATA / sd
        rows = [json.loads(l) for l in open(d / "landmarks.jsonl") if l.strip()]
        z = np.load(d / "seq.npz")
        t = np.array([r["t"] for r in rows], float)
        k = np.clip(np.round(t / 1000.0 * float(z["fps"])).astype(int), 0, len(z["mp"]) - 1)
        with torch.no_grad():
            Xt = (lm(fkm(torch.tensor(z["mp"][k], dtype=torch.float32))) / 100.0).numpy()
        Xo = np.zeros_like(Xt)
        ok = np.zeros(len(rows), bool)
        for i, f in enumerate(rows):
            if f.get("pose"):
                p = np.asarray(f["pose"])
                Xo[i] = p[:, :3]
                ok[i] = (p[[11, 12, 13, 14, 15, 16, 17, 18, 19, 20], 3] > 0.5).all()
        pairs.append((t, Xo, Xt, ok))
    return pairs


def synthetic_pairs(n_seq=48, seconds=12.0, fps=15.0, dev="cuda:1", degrade=None, arm=None):
    from .batch import JointBatches
    tb = JointBatches("val", dev, seed=11, m1=DATA / "m1" / "runs" / "m1-v14" / "best.pt", max_seconds=seconds)
    if degrade is not None:
        tb.body.hand_degrade = degrade
    if arm is not None:
        tb.body.arm_degrade = arm
    pairs = []
    with torch.no_grad():
        for _ in range(n_seq // 8):
            K = int(math.ceil(seconds * fps)) + 1
            tb.body.K = K
            mp, _ = tb.sources(8)
            sm = {k: (tb._u(8, lo=v[0], hi=v[1]) if isinstance(v, (tuple, list)) else v) for k, v in tb.smooth.items()}
            ob = tb.body.observe(mp, torch.full((8,), fps, device=dev), drop_rate=0.0, smooth=sm)
            Xt = (tb.body.lm(ob["states"]) / 100.0).cpu().numpy()
            W = ob["feats"][..., :99].reshape(*ob["feats"].shape[:2], 33, 3).cpu().numpy()
            vis = ob["feats"][..., 198:231].cpu().numpy()
            valid = ob["valid"].cpu().numpy()
            times = ob["times"].cpu().numpy()
            for b in range(8):
                v = valid[b]
                ok = (vis[b][v][:, [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]] > 0.5).all(1)
                pairs.append((times[b][v] * 1000.0, W[b][v], Xt[b][v], ok))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--check", help="calibration JSON to apply to the synthetic data (verification)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    rp = render_pairs(SELECT)
    real = stats(rp)
    print("renders", json.dumps(real), flush=True)
    print("renders arms", json.dumps(arm_stats(rp)), flush=True)
    cal = json.load(open(a.check)) if a.check else {}
    sp = synthetic_pairs(dev=a.device, degrade=cal.get("degrade"), arm=cal.get("arm"))
    syn = stats(sp)
    print("synthetic" + (" (degraded)" if cal else ""), json.dumps(syn), flush=True)
    print("synthetic arms", json.dumps(arm_stats(sp)), flush=True)
    if not a.check:
        json.dump({"renders": real, "synthetic": syn, "sets": SELECT}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
