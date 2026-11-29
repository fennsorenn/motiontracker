"""Hand rotation lag, range and jitter on the owner's recording (2026-11-28 lag experiments).

    python tools/joint/lag_window.py <landmarks.jsonl> <ckpt or outputs .npz>... [--names a,b] [--lever 0.5] [--fb-off parts]
        [--window 53,58] [--ref <mhr_video dir>] [--json out.json]

Per checkpoint (own-output rollout, as live), per hand:
- `win_lag` / `win_range`: in the window (default 53-58 s of hands-v1: fast ~170 deg forearm rolls), the hand's
  rotation-speed lag against MediaPipe's hand-landmark frame (real_metrics.lag) and the p5-p95 range of the wrist's
  twist about the forearm (forearm from --ref: a mhr_video.py output on the same recording);
- `lag`: the same lag over the whole recording;
- `jit_seen` / `jit_lost`: median frame-to-frame zigzag of the wrist rotation (deg: angle to the midpoint of its
  neighbours) with the hand seen / lost; `jit_forearm`, `jit_chest` likewise.
Reference values (lever 0.5): nz2b win_lag 57/169 ms, win_range 86/88 deg, lag 39/14, jit_seen 0.88/1.22,
jit_lost 1.68/2.07.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from real_metrics import lag, rot_speed, unit  # noqa: E402
from wrist_paths import mp_frames  # noqa: E402

from mtcore.facepose import CanonicalFace  # noqa: E402
from mtcore.mhr import load, skeleton_state  # noqa: E402
from mttrain.gpugen.geom import quat_to_mat  # noqa: E402
from mttrain.joint.eval import load_joint, raw_inputs, rollout, seq_history  # noqa: E402
from mttrain.joint.model import HAND_WRISTS  # noqa: E402
from mttrain.merger import batch as BT  # noqa: E402
from mttrain.merger.batch import MERGER  # noqa: E402
from mttrain.skeleton import OUT_JOINTS  # noqa: E402


def geo(A, B):
    C = np.einsum("...ji,...jk->...ik", A, B)
    return np.degrees(np.arccos(np.clip((np.trace(C, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def zigzag(R):
    U, _, Vt = np.linalg.svd(R[:-2] + R[2:])
    return geo(R[1:-1], U @ Vt)


def twist(R, fa, up, ax=2):
    x = unit(fa)
    y = unit(up - (up * x).sum(-1, keepdims=True) * x)
    z = np.cross(x, y)
    v = R[:, :, ax]
    return np.degrees(np.unwrap(np.arctan2((v * z).sum(-1), (v * y).sum(-1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("landmarks")
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--names")
    ap.add_argument("--lever", type=float, default=0.5)
    ap.add_argument("--fb-off", default="")
    ap.add_argument("--window", default="53,58")
    ap.add_argument("--ref", default=None, help="mhr_video.py dir on the same recording (forearm for the twist)")
    ap.add_argument("--json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    rows = [json.loads(l) for l in open(a.landmarks) if l.strip()]
    ch = load()
    pn, jn = list(ch.parameter_transform.names), list(ch.skeleton.joint_names)
    rest = skeleton_state(ch, np.zeros(len(pn)))
    rest_head = quat_to_mat(torch.tensor(rest[jn.index("c_head"), 3:7], dtype=torch.float32)).numpy()
    fc = json.load(open(MERGER / "calib" / "face.json"))
    BT.blend_bank()
    times, body, hands, head = raw_inputs(rows, BT.ARKIT, CanonicalFace(), np.array(fc["offset"]), rest_head)
    hist = seq_history(times, body, hands, head)
    t = times.numpy()
    t = t / 1000 if t[-1] > 1e4 else t
    dt = float(np.median(np.diff(t)))
    lo, hi = (float(v) for v in a.window.split(","))
    w = (t >= lo) & (t <= hi)
    mp = mp_frames(rows)
    seen = np.array([[bool(r.get(f"{s}Hand")) for s in ("left", "right")] for r in rows])
    ref = a.ref
    JJ = np.load(f"{ref}/joints.npy")
    jn_ref = {k: i for i, k in enumerate(open(f"{ref}/joint_names.txt").read().split())}
    names = a.names.split(",") if a.names else [f"{Path(c).parent.name}/{Path(c).stem}" for c in a.ckpts]
    off = tuple(x for x in a.fb_off.split(",") if x)
    out = {}
    for nm, ck in zip(names, a.ckpts):
        if ck.endswith(".npz"):  # precomputed outputs (e.g. tools/algo/run.py)
            G = np.load(ck)["G"].astype(np.float64)
        else:
            with torch.no_grad():
                o = rollout(load_joint(ck), {"times": times, "hist": hist}, a.lever, fb_off=off)[0]
            G = o["G"].double().numpy()
        r = {k: [] for k in ("win_lag", "win_range", "lag", "jit_seen", "jit_lost", "jit_forearm")}
        for k, s in enumerate("lr"):
            R = G[:, HAND_WRISTS[k]]
            sp = rot_speed(R, dt)
            best = max(mp.values(), key=lambda x: lag(sp, rot_speed(x[0], dt), x[1], dt)[1])
            ms = rot_speed(best[0], dt)
            r["win_lag"].append(lag(sp, ms, best[1] & w, dt)[0])
            r["lag"].append(lag(sp, ms, best[1], dt)[0])
            fa = JJ[:, jn_ref[f"{s}_wrist"]] - JJ[:, jn_ref[f"{s}_lowarm"]]
            up = JJ[:, jn_ref[f"{s}_uparm"]] - JJ[:, jn_ref[f"{s}_lowarm"]]
            v = twist(R, fa, up)
            r["win_range"].append(float(np.percentile(v[w], 95) - np.percentile(v[w], 5)))
            z = zigzag(R)
            r["jit_seen"].append(float(np.median(z[seen[1:-1, k]])))
            r["jit_lost"].append(float(np.median(z[~seen[1:-1, k]])))
            r["jit_forearm"].append(float(np.median(zigzag(G[:, OUT_JOINTS.index(f"{s}_lowarm")]))))
        r["jit_chest"] = float(np.median(zigzag(G[:, OUT_JOINTS.index("c_spine3")])))
        out[nm] = r
        f2 = lambda x: "/".join(f"{v:.0f}" for v in x)
        f3 = lambda x: "/".join(f"{v:.2f}" for v in x)
        print(f"{nm:22s} win lag {f2(r['win_lag']):>9s} ms range {f2(r['win_range']):>7s} deg | lag {f2(r['lag']):>7s} ms"
              f" | jitter seen {f3(r['jit_seen'])} lost {f3(r['jit_lost'])} forearm {f3(r['jit_forearm'])}"
              f" chest {r['jit_chest']:.2f}", flush=True)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
