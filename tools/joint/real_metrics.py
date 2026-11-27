"""Label-free metrics on a real recording: a model's output (mhr_video.py dirs) against MediaPipe's own landmarks.

    python tools/joint/real_metrics.py <landmarks.jsonl> <mhr_video out dir>... [--fx 0.65] [--json out.json]

Run mhr_video.py first (no Blender needed: joints.npy, times.npy, joint_names.txt). Per dir:
- lag (ms) of the hand frame (wrist, index and little knuckles: full 3D rotation speed) and of the forearm direction
  (elbow -> wrist), against the same built from MediaPipe's 3D landmarks: the shift that maximises the correlation of
  the two speed signals (frame-invariant, parabolic sub-frame). MediaPipe follows the image with no smoothing, so this
  is the model's delay relative to its input.
- screen fit: projected shoulders, elbows, wrists vs MediaPipe's 2D pose landmarks (median error in image widths), the
  on-screen wrist gap and shoulder width relative to MediaPipe's. MHR's shoulder joint is not MediaPipe's shoulder
  point, so the ratios carry a constant offset; compare models, not the absolute value.
- body depth (spine0 z): median, p5-p95, median frame-to-frame change.
Written 2026-11-27 after nz1: the synthetic sets did not show its hand lag (+60-85 ms vs fz1) or its wrist gap collapse
between steps 5000 and 10000.
"""

import argparse
import json

import numpy as np
from mtcore.lifter_pose import R0

ASP = 4 / 3
MP_POSE = {"sh": (11, 12), "el": (13, 14), "wr": (15, 16)}
MHR = {"sh": "uparm", "el": "lowarm", "wr": "wrist"}


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame(o, a, b):
    x = unit(a - o)
    n = unit(np.cross(a - o, b - o))
    return np.stack([x, np.cross(n, x), n], -1)


def rot_speed(R, dt):
    d = np.einsum("tji,tjk->tik", R[:-1], R[1:])
    return np.r_[0, np.arccos(np.clip((np.trace(d, axis1=1, axis2=2) - 1) / 2, -1, 1))] / dt


def dir_speed(v, dt):
    d = unit(v)
    return np.r_[0, np.arccos(np.clip((d[1:] * d[:-1]).sum(-1), -1, 1))] / dt


def lag(m, r, valid, dt, maxk=6):
    """Model delay (ms) and the peak correlation: m[t] ~ r[t - k]."""
    T = len(m)
    cs = []
    for k in range(-maxk, maxk + 1):
        a, b = m[maxk + k:T - maxk + k], r[maxk:T - maxk]
        v = valid[maxk + k:T - maxk + k] & valid[maxk:T - maxk]
        a, b = a[v] - a[v].mean(), b[v] - b[v].mean()
        cs.append((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
    cs = np.array(cs)
    i = int(np.argmax(cs))
    off = 0.0
    if 0 < i < len(cs) - 1:
        den = cs[i - 1] - 2 * cs[i] + cs[i + 1]
        off = 0.5 * (cs[i - 1] - cs[i + 1]) / den if den != 0 else 0.0
    return float((i - maxk + off) * dt * 1000), float(cs[i])


def mediapipe(rows):
    T = len(rows)
    out = {}
    for s in ("left", "right"):
        sh, el, wr = (MP_POSE[k][0 if s == "left" else 1] for k in ("sh", "el", "wr"))
        fa = np.zeros((T, 3))
        R = np.tile(np.eye(3), (T, 1, 1))
        ok = np.zeros(T, bool)
        for i, r in enumerate(rows):
            P = np.array(r["pose"])[:, :3]
            fa[i] = P[wr] - P[el]
            h = r.get(f"{s}Hand")
            if h:
                H = np.array(h)[:, :3]
                R[i] = frame(H[0], H[5], H[17])
                ok[i] = True
        out[s] = {"fa": fa, "R": R, "ok": ok}
    return out


def pose2d(rows, i, j):
    p = rows[i]["pose2d"][j]
    return np.array(p[:2]) if (len(p) < 4 or p[3] > 0.5) else None


def metrics(rows, mp, d, fx):
    J = np.load(f"{d}/joints.npy") @ R0.T
    names = open(f"{d}/joint_names.txt").read().split()
    n = {k: i for i, k in enumerate(names)}
    times = np.load(f"{d}/times.npy")
    dt = float(np.median(np.diff(times)))
    dt = dt / 1000 if dt > 5 else dt
    T = len(J)
    res = {"lag_hand_ms": [], "lag_hand_r": [], "lag_forearm_ms": [], "lag_forearm_r": []}
    for s in "lr":
        R = frame(J[:, n[f"{s}_wrist"]], J[:, n[f"{s}_index1"]], J[:, n[f"{s}_pinky1"]])
        fa = J[:, n[f"{s}_wrist"]] - J[:, n[f"{s}_lowarm"]]
        hs, fs = rot_speed(R, dt), dir_speed(fa, dt)
        best = None
        for ms in ("left", "right"):  # side naming differs between MediaPipe and the model: keep the matching one
            m = mp[ms]
            okk = m["ok"] & np.r_[False, m["ok"][:-1]]
            lf = lag(fs, dir_speed(m["fa"], dt), np.ones(T, bool), dt)
            lh = lag(hs, rot_speed(m["R"], dt), okk, dt)
            if best is None or lf[1] > best[1][1]:
                best = (lh, lf)
        res["lag_hand_ms"].append(best[0][0]); res["lag_hand_r"].append(best[0][1])
        res["lag_forearm_ms"].append(best[1][0]); res["lag_forearm_r"].append(best[1][1])
    uv = np.stack([0.5 + fx * J[..., 0] / J[..., 2], 0.5 + fx * ASP * J[..., 1] / J[..., 2]], -1)
    best = None
    for swap in (False, True):
        err = {k: [] for k in MP_POSE}
        gap, sw = [], []
        for i in range(T):
            for k, (a, b) in MP_POSE.items():
                for s, j in (("l", a), ("r", b)):
                    side = {"l": "r", "r": "l"}[s] if swap else s
                    m = pose2d(rows, i, j)
                    if m is not None:
                        e = (uv[i, n[f"{side}_{MHR[k]}"]] - m) * [1, 1 / ASP]
                        err[k].append(np.linalg.norm(e))
            for (a, b), key, lst in (((15, 16), "wrist", gap), ((11, 12), "uparm", sw)):
                pa, pb = pose2d(rows, i, a), pose2d(rows, i, b)
                if pa is not None and pb is not None:
                    dm = np.linalg.norm((uv[i, n[f"l_{key}"]] - uv[i, n[f"r_{key}"]]) * [1, 1 / ASP])
                    lst.append(dm / max(np.linalg.norm((pa - pb) * [1, 1 / ASP]), 1e-6))
        tot = np.mean([np.median(v) for v in err.values()])
        if best is None or tot < best[0]:
            best = (tot, {k: float(np.median(v)) for k, v in err.items()}, float(np.median(gap)), float(np.median(sw)))
    z = J[:, n["c_spine0"], 2]
    res = {k: float(np.mean(v)) for k, v in res.items()} | {
        "lag_hand_lr_ms": res["lag_hand_ms"], "err2d": best[1], "wrist_gap_ratio": best[2], "shoulder_width_ratio": best[3],
        "depth_m": float(np.median(z)), "depth_p5_p95": [float(np.percentile(z, 5)), float(np.percentile(z, 95))],
        "depth_step_cm": float(np.median(np.abs(np.diff(z))) * 100)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("landmarks")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--fx", type=float, default=0.65)
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.landmarks) if l.strip()]
    mp = mediapipe(rows)
    out = {}
    for d in a.dirs:
        r = out[d] = metrics(rows, mp, d, a.fx)
        e = r["err2d"]
        print(f"{d.rstrip('/').split('/')[-1]:14s} lag hand {r['lag_hand_ms']:5.0f} ms (L/R {r['lag_hand_lr_ms'][0]:.0f}/{r['lag_hand_lr_ms'][1]:.0f},"
              f" r {r['lag_hand_r']:.2f}) forearm {r['lag_forearm_ms']:4.0f} ms (r {r['lag_forearm_r']:.2f}) | 2D err sh {e['sh']*100:.1f}"
              f" el {e['el']*100:.1f} wr {e['wr']*100:.1f} % | wrist gap x{r['wrist_gap_ratio']:.2f} shoulders x{r['shoulder_width_ratio']:.2f}"
              f" | depth {r['depth_m']:.2f} m ({r['depth_p5_p95'][0]:.2f}-{r['depth_p5_p95'][1]:.2f}), step {r['depth_step_cm']:.1f} cm")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
