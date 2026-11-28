"""Where the wrist rotation's lag comes from, on a real recording (2026-11-28 diagnosis).

    python tools/joint/wrist_paths.py <landmarks.jsonl> <joint ckpt>... [--hand-enc runs/jh2/best.pt] [--lever 0.5]

Lag (ms) of the hand's full 3D rotation speed against MediaPipe's hand-landmark frame (wrist, index and little
knuckles), at three points of the chain:
- `hand enc`: the pretrained hand encoder with its own pretraining head (jh2), alone: hand landmarks only, no trunk;
- `aux`: the joint model's hand head (the trunk's hand tokens -> wrist orientation);
- `final`: the joint model's output wrist (with --hand-residual: aux x the trunk's correction).
Also the rotation between aux and final (how much the correction moves, deg) and its own speed lag.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from real_metrics import frame, lag, rot_speed  # noqa: E402

from mtcore.facepose import CanonicalFace  # noqa: E402
from mtcore.mhr import load, skeleton_state  # noqa: E402
from mttrain.gpugen.geom import quat_to_mat  # noqa: E402
from mttrain.joint.eval import load_joint, raw_inputs, rollout, seq_history  # noqa: E402
from mttrain.joint.model import HAND_WRISTS  # noqa: E402
from mttrain.joint.pretrain import HandPretrain  # noqa: E402
from mttrain.merger import batch as BT  # noqa: E402
from mttrain.merger.batch import MERGER  # noqa: E402


def mp_frames(rows):
    T = len(rows)
    out = {}
    for s in ("left", "right"):
        R = np.tile(np.eye(3), (T, 1, 1))
        ok = np.zeros(T, bool)
        for i, r in enumerate(rows):
            h = r.get(f"{s}Hand")
            if h:
                H = np.array(h)[:, :3]
                R[i] = frame(H[0], H[5], H[17])
                ok[i] = True
        out[s] = (R, ok & np.r_[False, ok[:-1]])
    return out


def lag_vs_mp(Rk, mp, dt):
    """Rk (T, 3, 3) -> best (lag ms, r) over the two MediaPipe sides."""
    sp = rot_speed(Rk, dt)
    return max((lag(sp, rot_speed(R, dt), ok, dt) for R, ok in mp.values()), key=lambda x: x[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("landmarks")
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--hand-enc")
    ap.add_argument("--lever", type=float, default=0.5)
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
    tn = times.numpy()
    dt = float(np.median(np.diff(tn)))
    dt = dt / 1000 if dt > 5 else dt
    mp = mp_frames(rows)
    fmt = lambda x: f"{x[0]:5.0f} ms (r {x[1]:.2f})"
    if a.hand_enc:
        m = HandPretrain()
        m.load_state_dict(torch.load(a.hand_enc, map_location="cpu", weights_only=False)["model"])
        m.eval()
        h, age, valid = hist
        with torch.no_grad():
            o = torch.cat([m(h["hands"][i:i + 256], age[i:i + 256], valid[i:i + 256])["rot"] for i in range(0, len(tn), 256)])
        print(f"{'hand enc ' + Path(a.hand_enc).parent.name:16s} " + "  ".join(f"{s} {fmt(lag_vs_mp(o[:, k].double().numpy(), mp, dt))}" for k, s in enumerate("LR")))
    for ck in a.ckpts:
        model = load_joint(ck)
        aux = []
        fwd = model.forward

        def wrap(*args, **kw):
            out = fwd(*args, **kw)
            aux.append(out[0]["aux"]["wrist"].detach())
            return out
        model.forward = wrap
        with torch.no_grad():
            o = rollout(model, {"times": times, "hist": hist}, a.lever, fb=True)[0]
        A = torch.cat(aux).double().numpy()  # (T, 2, 3, 3)
        G = o["G"].double().numpy()
        line = []
        for k, s in enumerate("LR"):
            Rf = G[:, HAND_WRISTS[k]]
            la, lf = lag_vs_mp(A[:, k], mp, dt), lag_vs_mp(Rf, mp, dt)
            C = np.einsum("tji,tjk->tik", A[:, k], Rf)  # aux -> final
            ang = np.degrees(np.arccos(np.clip((np.trace(C, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            line.append(f"{s}: aux {fmt(la)} final {fmt(lf)} aux->final {np.median(ang):4.1f} deg")
        print(f"{Path(ck).parent.name:16s} " + " | ".join(line))


if __name__ == "__main__":
    main()
