"""Live bundle of a joint model (`mtcore.joint_live.LiveJoint`): the model as ONNX (one output frame per call, pose
set 0 and its feedback vector) plus `joint.json` (history and feedback layout). The skeleton table, avatar, face and
blendshape data come from the merger bundle at run time (`mtcore.merged.LiveOutput`).

    uv run python -m mttrain.joint.export --ckpt data/joint/runs/s2h/step750.pt --out data/joint/runs/s2h/live
        [--check data/videos/hands-v1-full/face.landmarks.jsonl]

--check: runs the bundle through `LiveJoint` over a recording and compares with the offline rollout
(`mttrain.joint.eval.rollout`, own-output feedback) frame by frame.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mtcore.paths import DATA

from ..merger.model import NF, NJ
from .eval import load_joint
from .model import DENSE_S, FB_AGES, FB_DIM, FB_PARTS, INTERP_AGES, N_FB, fb_vector

DENSE_N = 10  # dense history samples (30 fps up to DENSE_S, as eval.DENSE_N); fewer frames live: padded, invalid
INPUTS = ["body", "hands", "head", "age", "valid", "fb", "fb_age", "fb_present", "lever"]
OUTPUTS = ["G", "fingers", "root", "up", "fb_vec"]


class _JointFlat(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, body, hands, head, age, valid, fb, fb_age, fb_present, lever):
        o = self.m(body, hands, head, age, valid, fb, fb_age, fb_present, lever)[0]
        st = {k: o[k] for k in ("G", "fingers", "root", "up")}
        return o["G"], o["fingers"], o["root"], o["up"], fb_vector(st)


def export(ckpt, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = load_joint(ckpt)
    from .model import BODY_DIM, HAND_DIM, HEAD_DIM
    S, A = DENSE_N + len(INTERP_AGES), len(FB_AGES)
    x = (torch.zeros(1, S, BODY_DIM), torch.zeros(1, S, 2, HAND_DIM), torch.zeros(1, S, HEAD_DIM), torch.zeros(1, S),
         torch.ones(1, S, dtype=torch.bool), torch.zeros(1, A, FB_DIM), torch.zeros(1, A),
         torch.zeros(1, A, N_FB, dtype=torch.bool), torch.full((1,), 0.5))
    torch.onnx.export(_JointFlat(m).eval(), x, str(out / "joint.onnx"), input_names=INPUTS, output_names=OUTPUTS,
                      opset_version=17, dynamo=False)
    meta = {"source": {"run": Path(ckpt).parent.name, "checkpoint": Path(ckpt).name},
            "dense_s": DENSE_S, "dense_n": DENSE_N, "interp_ages": list(INTERP_AGES),
            "fb_ages": [None] + list(FB_AGES[1:]), "fb_parts": list(FB_PARTS), "fb_dim": FB_DIM, "nj": NJ, "nf": NF,
            "lever": 0.5}
    (out / "joint.json").write_text(json.dumps(meta, indent=1))
    return out


def check(ckpt, bundle, landmarks, merger=DATA / "merger" / "runs" / "mg3" / "live", n=None):
    """Live bundle vs the offline rollout on a recording: max rotation difference (deg) and finger difference."""
    from mtcore.joint_live import LiveJoint
    from mtcore.lifter_pose import mat_to_quat  # noqa: F401 (import check)
    from ..merger import batch as BT
    from .eval import raw_inputs, rollout, seq_history
    from mtcore.facepose import CanonicalFace
    rows = [json.loads(l) for l in open(landmarks) if l.strip()][:n]
    mj = json.loads((Path(merger) / "merger.json").read_text())
    BT.blend_bank()
    f = mj["face"]
    times, body, hands, head = raw_inputs(rows, BT.ARKIT, CanonicalFace(), np.array(f["offset"]), np.array(f["rest_head"], np.float32))
    ref = rollout(load_joint(ckpt), {"times": times, "hist": seq_history(times, body, hands, head)}, 0.5)[0]
    live = LiveJoint(merger, bundle)
    G, F = [], []
    for r in rows:
        obs = {k: (np.asarray(v) if k != "blendshapes" else v) for k, v in r.items() if k != "t" and v}
        live.step(r["t"] / 1000.0, obs)
        G.append(live.last["G"])
        F.append(live.last["fingers"])
    G, F = np.stack(G), np.stack(F)
    C = np.einsum("tnji,tnjk->tnik", ref["G"].numpy().astype(np.float64), G)
    ang = np.degrees(np.arccos(np.clip((np.trace(C, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    return {"frames": len(rows), "rot_mean_deg": float(ang.mean()), "rot_max_deg": float(ang.max()),
            "fingers_max": float(np.abs(ref["fingers"].numpy() - F).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check")
    ap.add_argument("--frames", type=int)
    a = ap.parse_args()
    out = export(a.ckpt, a.out)
    print(f"-> {out}")
    if a.check:
        print(json.dumps(check(a.ckpt, out, a.check, n=a.frames)))


if __name__ == "__main__":
    main()
