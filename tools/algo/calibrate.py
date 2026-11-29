"""Calibrate the deterministic tracker's constants on rendered sequences with ground truth (the render `select` set;
held-out sets stay for evaluation). Writes `$MT_DATA/algo/calib.json`, read by `mtcore.algo.tracker` as CFG overrides.

    python tools/algo/calibrate.py [--sets select] [--out .../calib.json]

- offsets: where MediaPipe's points sit relative to MHR's joints (shoulders, hips, elbows, wrists, ear midpoint,
  hand wrist and knuckles), in the joint's rest-world axes (cm), least squares over all frames (2D residuals,
  linearised at the true depth);
- face_depth_k: head depth = k * fx / face-fit scale; hand_depth_k: wrist depth = k * fx * (world spread / image
  spread) of the hand landmarks;
- mp_dz_gain: true depth difference (elbow/wrist - shoulder) over MediaPipe's world one (median ratio, |dz| > 5 cm);
  sh_dz_gain likewise for the two shoulders.
"""

import argparse
import json

import numpy as np
import torch

from mtcore.algo.tracker import ASPECT, img
from mtcore.facepose import CanonicalFace, fit as face_fit
from mtcore.paths import DATA
from mttrain.skeleton import OUT_JOINTS, fk

# name -> (MediaPipe source, index or pair, MHR joint, side-dependent?)
POINTS = {"sh": ("pose", (11, 12), "uparm"), "el": ("pose", (13, 14), "lowarm"), "wr": ("pose", (15, 16), "wrist"),
          "hip": ("pose", (23, 24), "upleg"), "ear": ("pose", (7, 8), "c_head"),
          "h0": ("hand", 0, "wrist"), "h5": ("hand", 5, "index1"), "h9": ("hand", 9, "middle1"), "h13": ("hand", 13, "ring1"), "h17": ("hand", 17, "pinky1")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="select")
    ap.add_argument("--out", default=str(DATA / "algo" / "calib.json"))
    a = ap.parse_args()
    from mtcore.algo.skel import Skel
    sk = Skel()
    data = torch.load(DATA / "joint" / "calib" / f"render_raw_{a.sets}.pt", weights_only=False)["data"]
    canon = CanonicalFace()
    A = {}  # name/side -> list of (M (2, 3), b (2,))
    k_face, k_hand, g_dz, g_sh = [], [], [], []
    from mtcore.algo.tracker import AlgoTracker, frame3
    F_rest = AlgoTracker(skel=sk, filt=False).F_rest
    Cs = {"l": [], "r": []}
    for sq in data["seqs"]:
        t = sq["truth"]
        Gt, Pt = fk(t["rot"][None].double(), t["off"][None].double())
        Gt, Pt = Gt[0].numpy(), Pt[0].numpy() + t["root"].numpy()[:, None]
        fx = t["fx"]
        rows = [json.loads(l) for l in open(DATA / sq["name"] / "landmarks.jsonl") if l.strip()]
        J = OUT_JOINTS.index
        for i, f in enumerate(rows):
            pose = np.asarray(f["pose"]) if f.get("pose") else None
            u = img(np.asarray(f["pose2d"])[:, :2]) if f.get("pose2d") else None
            for nm, (src, ix, jn) in POINTS.items():
                for s, side in (("l", "left"), ("r", "right")):
                    if src == "pose":
                        if u is None:
                            continue
                        if nm == "ear":
                            if s == "r" or min(pose[7, 3], pose[8, 3]) < 0.8:
                                continue
                            uu, j = 0.5 * (u[7] + u[8]), J("c_head")
                        else:
                            m = ix[0] if s == "l" else ix[1]
                            if pose[m, 3] < 0.9 or abs(u[m, 0]) > 0.48 or abs(u[m, 1]) > 0.48 / ASPECT:
                                continue
                            j_name = f"{s}_{jn}"
                            if j_name not in OUT_JOINTS:
                                continue
                            uu, j = u[m], J(j_name)
                        X, G = Pt[i, j], Gt[i, j]
                    else:
                        H2 = f.get(f"{side}Hand2d")
                        if not H2:
                            continue
                        uu = img(np.asarray(H2)[ix, :2])
                        if jn == "wrist":
                            X, G = Pt[i, J(f"{s}_wrist")], Gt[i, J(f"{s}_wrist")]
                        else:  # knuckles: from the wrist with the rest-world hand offsets (fingers barely move them)
                            jw = sk.j[f"{s}_wrist"]
                            d = (sk.rest_X[sk.j[f"{s}_{jn}"]] - sk.rest_X[jw]) / 100.0
                            X, G = Pt[i, J(f"{s}_wrist")] + Gt[i, J(f"{s}_wrist")] @ d, Gt[i, J(f"{s}_wrist")]
                    z = X[2]
                    A.setdefault(f"{nm}_{s}", []).append((G[:2] / 1.0, uu * z / fx - X[:2]))
            if f.get("face") and len(f["face"]) >= 468:
                r = face_fit(canon, np.asarray(f["face"])[:468, :3])
                k_face.append(Pt[i, J("c_head"), 2] * r["scale"] / fx)
            for s, side in (("l", "left"), ("r", "right")):
                H, H2 = f.get(f"{side}Hand"), f.get(f"{side}Hand2d")
                if H and H2:
                    H = np.asarray(H)[:, :3]
                    uu = img(np.asarray(H2)[:, :2])
                    sw = np.linalg.norm(H[:, :2] - H[:, :2].mean(0), axis=1).mean()
                    si = np.linalg.norm(uu - uu.mean(0), axis=1).mean()
                    k_hand.append(Pt[i, J(f"{s}_wrist"), 2] / (fx * sw / si))
                    Cs[s].append(frame3(H[0], H[5], H[17]).T @ Gt[i, J(f"{s}_wrist")] @ F_rest[s])
                if pose is not None:
                    m_sh, m_el, m_wr = (11, 13, 15) if s == "l" else (12, 14, 16)
                    for m, jn in ((m_el, "lowarm"), (m_wr, "wrist")):
                        dz_t = Pt[i, J(f"{s}_{jn}"), 2] - Pt[i, J(f"{s}_uparm"), 2]
                        dz_m = pose[m, 2] - pose[m_sh, 2]
                        if abs(dz_t) > 0.05 and pose[m, 3] > 0.9:
                            g_dz.append(dz_t / dz_m if abs(dz_m) > 1e-3 else np.nan)
            if pose is not None:
                dz_t = Pt[i, J("l_uparm"), 2] - Pt[i, J("r_uparm"), 2]
                dz_m = pose[11, 2] - pose[12, 2]
                if abs(dz_t) > 0.03:
                    g_sh.append(dz_t / dz_m if abs(dz_m) > 1e-3 else np.nan)
    out = {"offsets": {}}
    for key, lst in sorted(A.items()):
        M = np.concatenate([m for m, _ in lst])
        b = np.concatenate([v for _, v in lst])
        o = np.zeros(3)
        for _ in range(20):  # robust: Cauchy-weighted least squares (hand swaps, flips)
            e = np.linalg.norm((b - M @ o).reshape(-1, 2), axis=1)
            w = np.repeat(1.0 / (1.0 + (e / 0.02) ** 2), 2)
            o, *_ = np.linalg.lstsq(M * w[:, None], b * w, rcond=None)
        res0 = np.median(np.linalg.norm(b.reshape(-1, 2), axis=1))
        res1 = np.median(np.linalg.norm((b - M @ o).reshape(-1, 2), axis=1))
        out["offsets"][key] = [round(float(v), 4) for v in o]
        print(f"{key:8s} n={len(lst):5d} offset (m) {np.round(o, 3)}  2D residual {res0 * 100:.1f} -> {res1 * 100:.1f} cm")
    out["hand_rot_offset"] = {}
    for s in "lr":
        C3 = np.array(Cs[s])
        C = np.eye(3)
        for _ in range(10):  # robust mean rotation: drop frames > 45 deg off the current estimate (flips, swaps)
            d = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", C3, C) - 1) / 2, -1, 1)))
            U, _, Vt = np.linalg.svd(C3[d < 45].mean(0) if (d < 45).sum() > 10 else C3.mean(0))
            C = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        out["hand_rot_offset"][s] = C.round(5).tolist()
        print(f"hand rotation offset {s}: {np.degrees(np.arccos((np.trace(C) - 1) / 2)):.1f} deg, inliers {np.mean(d < 45):.2f}")
    out["face_depth_k"] = float(np.median(k_face))
    out["hand_depth_k"] = float(np.median(k_hand))
    g = np.array(g_dz)
    out["mp_dz_gain"] = float(np.nanmedian(g))
    out["sh_dz_gain"] = float(np.nanmedian(np.array(g_sh)))
    print(f"face_depth_k {out['face_depth_k']:.4f} (iqr {np.percentile(k_face, 25):.4f}-{np.percentile(k_face, 75):.4f})"
          f"  hand_depth_k {out['hand_depth_k']:.3f} (iqr {np.percentile(k_hand, 25):.3f}-{np.percentile(k_hand, 75):.3f})"
          f"  mp_dz_gain {out['mp_dz_gain']:.2f} (iqr {np.nanpercentile(g, 25):.2f}-{np.nanpercentile(g, 75):.2f}, n={len(g)})"
          f"  sh_dz_gain {out['sh_dz_gain']:.2f} (n={len(g_sh)})")
    # where a lost hand rests relative to its forearm (forearm twist, wrist bend): the truth's median on frames
    # with that hand lost
    rest = {"l": [], "r": []}
    names = ("lowarm_twist", "wrist_ry", "wrist_rz")
    for sq in data["seqs"]:
        z = np.load(DATA / sq["name"] / "seq.npz")
        rows = [json.loads(l) for l in open(DATA / sq["name"] / "landmarks.jsonl") if l.strip()]
        t = np.array([r["t"] for r in rows]) / 1000.0
        kk = np.clip(np.round(t * float(z["fps"])).astype(int), 0, len(z["mp"]) - 1)
        for s, side in (("l", "left"), ("r", "right")):
            lost = np.array([not r.get(f"{side}Hand") for r in rows])
            rest[s].append(z["mp"][kk][lost][:, [sk.p[f"{s}_{n}"] for n in names]])
    out["rest_wrist"] = {s: [round(float(v), 4) for v in np.median(np.concatenate(rest[s]), 0)] for s in "lr"}
    print("rest wrist (deg, twist / ry / rz):", {s: np.round(np.degrees(v), 1).tolist() for s, v in out["rest_wrist"].items()})
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
