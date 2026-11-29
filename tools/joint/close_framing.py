"""Render sequences re-cut at webcam-close framing (owner 2026-11-26): a camera facing the body, fitted per clip so the
median shoulder span, shoulder centre and nose height in the image hit a target framing; then `mttrain.render gt /
video / replay` render it and run MediaPipe on it.

  owner's framing (evaluation set m4/renders/close2): --fixed (shoulder span 0.38, shoulders (0.555, 0.46), nose v 0.24,
  fx 0.65, the real recording's MediaPipe medians); random framing around it (training set m4/renders/close3):
  shoulder span 0.30-0.46, shoulder centre u 0.45-0.62 / v 0.40-0.55, nose v 0.15-0.30, fx 0.50-0.90. Clips whose true
  wrists stay in frame less than --min-in (0.55) are skipped.

    python tools/joint/close_framing.py --out data/m4/renders/close3 --src 'data/m4/renders/close3src/*/seq*' [--n 32]
"""
import argparse
import glob
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from mtcore.landmarks import LandmarkModel
from mtcore.mhr import load, skeleton_state
from mttrain.gpugen.fk import MhrFK
from mttrain.gpugen.geom import Landmarks, project

UP = np.array([0.0, 1.0, 0.0])
OWNER = dict(sw=0.38, shu=0.555, shv=0.46, nv=0.24, fx=0.65)


def camera(X, q):
    m = X.median(0).values.numpy().astype(np.float64)
    p = (m[11] + m[12]) / 2
    lat = m[11] - m[12]; lat[1] = 0; lat /= np.linalg.norm(lat)
    fwd = np.cross(lat, UP); fwd *= np.sign(np.dot(m[0] - p, fwd))  # the nose is in front
    D, h, pitch, s = q
    c = p + fwd * D + UP * h + lat * s
    zc = -fwd * np.cos(pitch) - UP * np.sin(pitch)  # pitch > 0: looking down
    xc = lat - zc * np.dot(lat, zc); xc /= np.linalg.norm(xc)
    return np.stack([xc, np.cross(zc, xc), zc]), c


def stats(X, R, c, fx):
    im = project(X[None], torch.tensor(R, dtype=torch.float32)[None], torch.tensor(c, dtype=torch.float32)[None], torch.tensor([fx]))[0]
    u, v = im[..., 0].numpy(), im[..., 1].numpy()
    w = (u[:, [15, 16]] > 0.03) & (u[:, [15, 16]] < 0.97) & (v[:, [15, 16]] > 0.03) & (v[:, [15, 16]] < 0.97)
    return dict(sw=np.median(np.abs(u[:, 11] - u[:, 12])), shu=np.median((u[:, 11] + u[:, 12]) / 2),
                shv=np.median((v[:, 11] + v[:, 12]) / 2), nv=np.median(v[:, 0]), win=float(w.mean()))


def fit(X, tgt):
    def loss(q):
        R, c = camera(X, q); s = stats(X, R, c, tgt["fx"])
        return sum((s[k] - tgt[k]) ** 2 for k in ("sw", "shu", "shv", "nv"))
    best = None
    for p0 in (0.0, 0.3, -0.3):
        r = minimize(loss, [0.6, 0.0, p0, 0.0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-8, maxiter=3000))
        best = r if best is None or r.fun < best.fun else best
    return best.x, best.fun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", required=True, help="glob of render sequence dirs (seq.npz)")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--fixed", action="store_true", help="the owner's framing for every clip")
    ap.add_argument("--min-in", type=float, default=0.55)
    a = ap.parse_args()
    ch = load(); pn = list(ch.parameter_transform.names)
    lm = Landmarks(LandmarkModel(ch, skeleton_state(ch, np.zeros(len(pn))))); fkm = MhrFK(ch, sorted(set(lm.joint.tolist())))
    rng = np.random.default_rng(a.seed)
    dirs = sorted(Path(p) for p in glob.glob(a.src) if (Path(p) / "seq.npz").exists())
    out = Path(a.out); j = 0
    for d in dirs:
        if j >= a.n:
            break
        z = dict(np.load(d / "seq.npz"))
        with torch.no_grad():
            X = (lm(fkm(torch.tensor(z["mp"][::3], dtype=torch.float32))[None]) / 100.0)[0]
        if a.fixed:
            tgt = dict(OWNER)
        else:
            tgt = dict(sw=rng.uniform(0.30, 0.46), shu=rng.uniform(0.45, 0.62), shv=rng.uniform(0.40, 0.55),
                       nv=rng.uniform(0.15, 0.30), fx=float(rng.uniform(0.50, 0.90)))
            tgt["nv"] = min(tgt["nv"], tgt["shv"] - 0.12)
        q, err = fit(X, tgt); R, c = camera(X, q); st = stats(X, R, c, tgt["fx"])
        ok = st["win"] >= a.min_in and err < 1e-3
        print(f"{d}: fx {tgt['fx']:.2f}, distance {q[0]:.2f} m, pitch {np.degrees(q[2]):+.0f} deg | shoulder span {st['sw']:.2f}, "
              f"nose {st['nv']:.2f} | wrists in frame {st['win']:.0%} {'-> seq%02d' % j if ok else '(skipped)'}", flush=True)
        if not ok:
            continue
        o = out / f"seq{j:02d}"; o.mkdir(parents=True, exist_ok=True)
        z["R"] = R.astype(z["R"].dtype); z["t"] = c.astype(z["t"].dtype); z["fx"] = np.asarray(tgt["fx"], dtype=np.asarray(z["fx"]).dtype)
        np.savez_compressed(o / "seq.npz", **z)
        for f in ("fingers.npz", "contacts.json"):
            if (d / f).exists():
                shutil.copy(d / f, o / f)
        (o / "source.txt").write_text(f"{d}\nfx {tgt['fx']:.3f}, distance {q[0]:.3f} m, height {q[1]:+.3f} m, pitch {np.degrees(q[2]):+.1f} deg, "
                                      f"lateral {q[3]:+.3f} m; framing: shoulder span {st['sw']:.3f}, shoulders ({st['shu']:.3f}, {st['shv']:.3f}), "
                                      f"nose v {st['nv']:.3f}; wrists in frame {st['win']:.2f}\n")
        j += 1
    print(f"{j} sequences -> {out}")


if __name__ == "__main__":
    main()
