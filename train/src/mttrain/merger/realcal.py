"""Sim-to-real check for the merger's inputs (merger v2, plan `dev-notes/plans/m4-merger-deltas.md`): the same
measurements on the rendered sets (real Holistic output, exact truth) and on synthetic `MergerBatches`:

- body model arm joints (upper arm, forearm) and wrist, hand model wrist: median global error (deg);
- signed bias: mean residual rotation (output against truth) in the true torso frame (rotation vector, deg),
  overall and by true arm height (wrist above/below the shoulder);
- lag: time shift of the output against the truth that minimises the error (ms, sub-frame by a parabola).

    uv run python -m mttrain.merger.realcal [--m1 PATH] [--smooth MIN_CUTOFF,BETA,D_CUTOFF] [--no-real] [--out FILE]

Synthetic windows are 40 detector frames (4 s at 10 Hz) so lag is measurable; real sequences are whole renders.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mtcore.mhr import load, positions, skeleton_state
from mtcore.paths import DATA

from ..gpugen.geom import quat_to_mat
from ..skeleton import OUT_JOINTS, fk
from . import batch as B
from .batch import MERGER, geodesic, globals_from_locals

SETS = ["m1/renders/v1", "m1/renders/rest1", "m1/renders/contact1", "m1/renders/head1",
        "m4/renders/hands1", "m4/renders/hands2", "m4/renders/hands3", "m4/renders/pairs1", "m4/renders/pairs2",
        "m4/renders/pairs3"]
JB = ["l_uparm", "l_lowarm", "l_wrist", "r_uparm", "r_lowarm", "r_wrist"]
J = {n: i for i, n in enumerate(OUT_JOINTS)}
HEIGHT_BINS = [(-9, -0.25), (-0.25, 0.1), (0.1, 9)]  # wrist above the shoulder, metres (below / around / above)


def logmap(R):
    """Rotations (..., 3, 3) -> rotation vectors (..., 3) (radians)."""
    c = ((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6)
    a = torch.acos(c)
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    return v * (a / (2 * torch.sin(a)).clamp_min(1e-6))[..., None]


def measures(G, Gt, Hand, valid_h, P_t, dt_ms):
    """G, Gt (S, T, NJ, 3, 3) body output and truth globals; Hand {l, r}: (S, T, 3, 3) hand model wrist;
    valid_h {l, r}: (S, T) hand seen; P_t (S, T, NJ, 3) true positions; dt_ms frame step -> dict of per-frame
    arrays and per-sequence lags."""
    out = {}
    torso = Gt[..., J["c_spine3"], :, :]
    for s in "lr":
        sh, wr = P_t[..., J[f"{s}_uparm"], :], P_t[..., J[f"{s}_wrist"], :]
        up = (P_t[..., J["c_spine3"], :] - P_t[..., J["root"], :])
        up = up / up.norm(dim=-1, keepdim=True)
        out[f"{s}_height"] = ((wr - sh) * up).sum(-1)
    for j in JB:
        s = j[0]
        for src, Gs in (("body", G[..., J[j], :, :]),) + ((("hand", Hand[s]),) if j.endswith("wrist") else ()):
            e = torch.rad2deg(geodesic(Gs, Gt[..., J[j], :, :]))
            r = logmap(Gs @ Gt[..., J[j], :, :].transpose(-1, -2))  # world-frame residual
            r = (torso.transpose(-1, -2) @ r[..., None])[..., 0]  # in the true torso frame
            mask = valid_h[s] if src == "hand" else torch.ones_like(e, dtype=torch.bool)
            out[f"{src}:{j}"] = {"err": e, "res": torch.rad2deg(r), "mask": mask}
            lags = []
            for q in range(Gs.shape[0]):  # per sequence: shift minimising the mean error
                m = mask[q]
                errs = []
                for L in range(0, 6):
                    a = Gs[q, L:][m[L:]]
                    b = Gt[q, :Gs.shape[1] - L, J[j]][m[L:]]
                    e_ = torch.rad2deg(geodesic(a, b))
                    e_ = e_[torch.isfinite(e_)]  # synthetic windows start with padded frames
                    errs.append(e_.mean().item() if len(e_) > 5 else np.nan)
                errs = np.array(errs)
                if np.isnan(errs).any():
                    continue
                k = int(np.argmin(errs))
                if 0 < k < 5:  # parabola through the minimum and its neighbours
                    y0, y1, y2 = errs[k - 1], errs[k], errs[k + 1]
                    den = y0 - 2 * y1 + y2
                    k = k + (0.5 * (y0 - y2) / den if den > 0 else 0.0)
                lags.append(k * dt_ms)
            out[f"{src}:{j}"]["lag"] = lags
    return out


def summarize(meas):
    res = {}
    for k, v in meas.items():
        if not isinstance(v, dict):
            continue
        s = k.split(":")[1][0]
        e, r, m = v["err"], v["res"], v["mask"]
        m = m & torch.isfinite(e) & torch.isfinite(r).all(-1)
        h = meas[f"{s}_height"]
        row = {"err_p50": float(e[m].median()), "bias": r[m].mean(0).tolist(),
               "lag_ms": float(np.median(v["lag"])) if v["lag"] else None}
        for lo, hi in HEIGHT_BINS:
            mb = m & (h >= lo) & (h < hi)
            if mb.sum() > 50:
                row[f"bias_h{lo:+.2f}"] = r[mb].mean(0).tolist()
                row[f"err_h{lo:+.2f}"] = float(e[mb].median())
        res[k] = row
    return res


def real(m1, sets=SETS):
    from .run import part_outputs, P3
    from ..infer import Runner
    from ..hands.evaluate2 import LearnedPair
    from ..hands.skeleton import HandFK
    from mtcore.facepose import CanonicalFace
    from mtcore.hand_features import palm_frame
    ch = load(); pn = list(ch.parameter_transform.names); jn = list(ch.skeleton.joint_names)
    runner = Runner(m1, "AvatarSample_D")
    hfk = HandFK(ch)
    pair = LearnedPair(P3, hfk)
    fc = json.load(open(MERGER / "calib" / "face.json"))
    rest = skeleton_state(ch, np.zeros(len(pn)))
    rest_head = quat_to_mat(torch.tensor(rest[jn.index("c_head"), 3:7], dtype=torch.float32)).numpy()
    P0 = positions(ch, np.zeros((1, len(pn)), np.float32))[0]
    F_rest = {s: torch.tensor(palm_frame(P0[hfk.mp21[s]])[1], dtype=torch.float32) for s in "lr"}
    B.blend_bank()
    idxJ = [jn.index(j) for j in OUT_JOINTS]
    rest_g = quat_to_mat(torch.tensor(rest[idxJ, 3:7], dtype=torch.float32))
    acc = []
    for sd in sets:
        for d in sorted((DATA / sd).glob("seq*")):
            rows = [json.loads(l) for l in open(d / "landmarks.jsonl") if l.strip()]
            if len(rows) < 40:
                continue
            times, b = part_outputs(rows, runner, pair, CanonicalFace(), np.array(fc["offset"]), rest_head, F_rest, B.ARKIT)
            z = np.load(d / "seq.npz")
            k = np.clip(np.round(times * float(z["fps"])).astype(int), 0, len(z["mp"]) - 1)
            st = skeleton_state(ch, z["mp"][k].astype(np.float64))
            Gt = torch.tensor(z["R"], dtype=torch.float32) @ quat_to_mat(torch.tensor(st[:, idxJ, 3:7], dtype=torch.float32)) @ rest_g.transpose(-1, -2)
            Pt = torch.tensor((st[:, idxJ, :3] / 100.0) @ z["R"].T, dtype=torch.float32)
            G = globals_from_locals(b["body"]["rot"][0])
            Hand = {s: b["hand"][s]["G"][0] for s in "lr"}
            seen = {s: ~b["hand"][s]["lost"][0] for s in "lr"}
            acc.append((G, Gt, Hand, seen, Pt, float(np.median(np.diff(times))) * 1000))
    return acc


def synthetic(m1, smooth, n=6, Bsz=48, device="cuda", seed=5, v2calib=None, gap=False):
    B.K = 40  # long windows so lag is measurable
    mb = B.MergerBatches("val", device, seed=seed, m1=m1, smooth=smooth, v2calib=v2calib)
    acc = []
    for _ in range(n):
        b = mb.sample(Bsz, gap=gap)
        G = globals_from_locals(b["body"]["rot"]).cpu()
        Gt = globals_from_locals(b["target"]["rot"]).cpu()
        _, Pt = fk(b["target"]["rot"], b["target"]["off"])
        Hand = {s: b["hand"][s]["G"].cpu() for s in "lr"}
        seen = {s: ~b["hand"][s]["lost"].bool().cpu() for s in "lr"}
        acc.append((G, Gt, Hand, seen, Pt.cpu(), 100.0))
    return acc


def pooled(acc):
    meas = {}
    for G, Gt, Hand, seen, Pt, dt in acc:
        if G.dim() == 4:  # one real sequence (T, NJ, 3, 3) -> (1, T, ...)
            G, Gt, Pt = G[None], Gt[None], Pt[None]
            Hand = {s: v[None] for s, v in Hand.items()}; seen = {s: v[None] for s, v in seen.items()}
        m = measures(G, Gt, Hand, seen, Pt, dt)
        for k, v in m.items():
            if isinstance(v, dict):
                d = meas.setdefault(k, {"err": [], "res": [], "mask": [], "lag": []})
                d["err"].append(v["err"].flatten()); d["res"].append(v["res"].reshape(-1, 3))
                d["mask"].append(v["mask"].flatten()); d["lag"] += v["lag"]
            else:
                meas.setdefault(k, []).append(v.flatten())
    out = {}
    for k, v in meas.items():
        out[k] = {"err": torch.cat(v["err"]), "res": torch.cat(v["res"]), "mask": torch.cat(v["mask"]), "lag": v["lag"]} \
            if isinstance(v, dict) else torch.cat(v)
    return summarize(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", default=str(DATA / "m1" / "runs" / "m1-v14" / "best.pt"))
    ap.add_argument("--smooth", default=None, help="min_cutoff,beta,d_cutoff for the synthetic landmarks")
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--real-cache", default=str(MERGER / "calib" / "realcal_real.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--v2calib", default=None, help="v2 calibration file for the synthetic side (with --gap: degraded as in training)")
    ap.add_argument("--gap", action="store_true", help="synthetic body outputs degraded (batch.degrade) as in training")
    ap.add_argument("--write-v2", default=None,
                    help="write the v2 calibration (smoothing ranges, signed bias by arm height, extra noise) from "
                         "the real side and this run's synthetic side (raw, with --smooth) to this file")
    a = ap.parse_args()
    smooth = None
    if a.smooth:
        mc, be, dc = (float(x) for x in a.smooth.split(","))
        smooth = {"min_cutoff": mc, "beta": be, "d_cutoff": dc}
    res = {}
    cache = Path(a.real_cache)
    if not a.no_real or not cache.exists():
        res["real"] = pooled(real(Path(a.m1)))
        json.dump(res["real"], open(cache, "w"), indent=1)
    else:
        res["real"] = json.load(open(cache))
    smooth_arg = smooth
    if a.v2calib:  # the calibration's randomized smoothing
        smooth_arg = {k: tuple(v) for k, v in json.load(open(a.v2calib))["smooth"].items()}
    res["synthetic"] = pooled(synthetic(Path(a.m1), smooth_arg, device=a.device, v2calib=a.v2calib, gap=a.gap))
    res["smooth"] = smooth
    print(f"{'measure':22s} {'real':>28s}   {'synthetic':>28s}")
    for k in res["real"]:
        r, s = res["real"][k], res["synthetic"].get(k, {})
        f = lambda x: f"err {x.get('err_p50', float('nan')):5.1f} lag {x.get('lag_ms') or float('nan'):5.0f} bias {np.round(x.get('bias', [np.nan]*3), 1).tolist()}"
        print(f"{k:22s} {f(r):>28s}   {f(s):>28s}")
        for hb in [f"{lo:+.2f}" for lo, _ in HEIGHT_BINS]:
            if f"bias_h{hb}" in r or f"bias_h{hb}" in s:
                g = lambda x: f"err {x.get(f'err_h{hb}', float('nan')):5.1f} bias {np.round(x.get(f'bias_h{hb}', [np.nan]*3), 1).tolist()}"
                print(f"{'   height ' + hb:22s} {g(r):>28s}   {g(s):>28s}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    if a.write_v2:
        write_v2(res, Path(a.write_v2))


SMOOTH_RANGES = {"min_cutoff": (0.8, 2.0), "beta": (0.0, 1.0), "d_cutoff": (1.0, 1.0)}  # real lag 52-124 ms, varies


def write_v2(res, path):
    """Signed bias (real minus synthetic, torso frame, by true wrist height) and the extra random noise still
    missing, per body arm joint -> merger v2 calibration (`batch.MergerBatches(v2calib=...)`)."""
    out = {"smooth": SMOOTH_RANGES, "height_bins": HEIGHT_BINS, "bias": {}, "extra_sd_deg": {}}
    for j in JB:
        r, s = res["real"][f"body:{j}"], res["synthetic"][f"body:{j}"]
        bins = []
        for lo, _ in HEIGHT_BINS:
            k = f"bias_h{lo:+.2f}"
            rb = np.array(r.get(k, r["bias"])); sb = np.array(s.get(k, s["bias"]))
            bins.append((rb - sb).tolist())
        out["bias"][j] = bins
        mean_bias = float(np.linalg.norm(np.mean(bins, 0)))
        extra = max(r["err_p50"] ** 2 - s["err_p50"] ** 2 - mean_bias ** 2, 0.0) ** 0.5
        out["extra_sd_deg"][j] = extra
    json.dump(out, open(path, "w"), indent=1)
    print("->", path, json.dumps(out["extra_sd_deg"]))


if __name__ == "__main__":
    main()
