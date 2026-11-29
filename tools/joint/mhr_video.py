"""The joint model's output on the MHR body itself (no avatar, no retargeting): the predicted joint rotations, fingers and
root position skin MHR's template mesh, written as a render sequence (`seq.npz`) for `tools/render/render_blender.py`,
seen from a camera at the webcam's place (the model's camera frame).

    python tools/joint/mhr_video.py <landmarks.jsonl> <ckpt> <out dir> [--lever 0.5] [--fx 0.65]
then:  blender -b -t 8 --python tools/render/render_blender.py -- <out>/seq.npz <out>/frames
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mtcore.facepose import CanonicalFace
from mtcore.lifter_pose import R0, mat_to_quat
from mtcore.mhr import load, skeleton_state
from mtcore.paths import DATA
from mttrain.gpugen.geom import quat_to_mat
from mttrain.hands.model import OUT_IDX
from mttrain.hands.skeleton import HandFK
from mttrain.joint.eval import load_joint, raw_inputs, rollout, seq_history
from mttrain.merger import batch as BT
from mttrain.merger.batch import MERGER
from mttrain.skeleton import OUT_JOINTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("landmarks")
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--lever", type=float, default=0.5)
    ap.add_argument("--fx", type=float, default=0.65)
    ap.add_argument("--seq", help="a render sequence dir: its body proportions and camera (model vs truth on the same view)")
    ap.add_argument("--body", help="body proportions: .npy of the MHR scale parameters (default: MHR's mean body, or --seq's)")
    ap.add_argument("--fb-off", default="", help="feedback parts always absent, comma-separated (model.FB_PARTS names)")
    ap.add_argument("--outputs", help="precomputed model outputs (npz: times, G, fingers, root) instead of running the model")
    a = ap.parse_args()
    torch.set_num_threads(4)
    rows = [json.loads(l) for l in open(a.landmarks) if l.strip()]
    ch = load()
    pn, jn = list(ch.parameter_transform.names), list(ch.skeleton.joint_names)
    parents = list(ch.skeleton.joint_parents)
    rest = skeleton_state(ch, np.zeros(len(pn)))
    rest_g = quat_to_mat(torch.tensor(rest[:, 3:7], dtype=torch.float64)).numpy()
    rest_head = rest_g[jn.index("c_head")].astype(np.float32)
    fc = json.load(open(MERGER / "calib" / "face.json"))
    BT.blend_bank()
    if a.outputs:
        zo = np.load(a.outputs)
        times = torch.tensor(zo["times"])
        G, F, root = zo["G"].astype(np.float64), zo["fingers"], zo["root"].astype(np.float64)
    else:
        times, body, hands, head = raw_inputs(rows, BT.ARKIT, CanonicalFace(), np.array(fc["offset"]), rest_head)
        o = rollout(load_joint(a.ckpt), {"times": times, "hist": seq_history(times, body, hands, head)}, a.lever, fb=True, fb_off=tuple(x for x in a.fb_off.split(",") if x))[0]
        G, F, root = o["G"].numpy().astype(np.float64), o["fingers"].numpy(), o["root"].numpy().astype(np.float64)
    T = len(times)
    # fingers into the model parameters (body at rest): the finger joints' rotations relative to their parents
    hfk = HandFK(ch)
    mp = np.zeros((T, len(pn)), np.float32)
    zs = np.load(Path(a.seq) / "seq.npz") if a.seq else None
    if zs is not None:  # the truth's body proportions (scale parameters) at the landmark frames
        k = np.clip(np.round(times.numpy() * float(zs["fps"])).astype(int), 0, len(zs["mp"]) - 1)
        sc = np.array([n.startswith("scale_") for n in pn])
        mp[:, sc] = zs["mp"][k][:, sc]
    if a.body:
        mp[:, np.array([n.startswith("scale_") for n in pn])] = np.load(a.body)
    for k, s in enumerate("lr"):
        q = np.zeros((T, 27), np.float32)
        q[:, OUT_IDX] = F[:, k]
        mp[:, hfk.idx[s]] = np.clip(q, hfk.lo, hfk.hi)
    st_f = skeleton_state(ch, mp)  # (T, J, 8)
    Qf = quat_to_mat(torch.tensor(st_f[..., 3:7], dtype=torch.float64)).numpy()
    Pf = st_f[..., :3].astype(np.float64)
    out_idx = {jn.index(j): k for k, j in enumerate(OUT_JOINTS)}
    Gw = np.zeros((T, len(jn), 3, 3))
    Pw = np.zeros((T, len(jn), 3))
    for j in range(len(jn)):  # MHR lists parents before children
        p = parents[j]
        if j in out_idx:  # predicted: camera-axes rest-relative global -> MHR world rotation (as `lifter_pose.mhr_globals`)
            Gw[:, j] = R0.T @ G[:, out_idx[j]] @ rest_g[j]
        elif p < 0:
            Gw[:, j] = Qf[:, j]
        else:
            Gw[:, j] = Gw[:, p] @ (np.swapaxes(Qf[:, p], -1, -2) @ Qf[:, j])
        if p < 0:
            Pw[:, j] = Pf[:, j]
        else:
            off = (np.swapaxes(Qf[:, p], -1, -2) @ (Pf[:, j] - Pf[:, p])[..., None])[..., 0]
            Pw[:, j] = Pw[:, p] + (Gw[:, p] @ off[..., None])[..., 0]
    # the model's root (camera frame, metres) -> world cm at the root joint
    r = jn.index(OUT_JOINTS[0])
    Pw += ((R0.T @ root[..., None])[..., 0] * 100.0 - Pw[:, r])[:, None]
    state = np.concatenate([Pw, mat_to_quat(Gw), st_f[..., 7:8]], -1).astype(np.float32)
    verts = np.asarray(ch.skin_points(state)) / 100.0
    ref = np.load(DATA / "m4" / "renders" / "pairs1" / "seq00" / "seq.npz")
    if a.seq:
        rows_t = None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if zs is not None:  # the model's camera frame is the render camera: model world = R^T (camera) + t
        Rc, tc = zs["R"].astype(np.float64), zs["t"].astype(np.float64)
        C = (verts @ R0.T)  # back to the model's camera frame (verts were built in R0-world)
        verts = C @ Rc + tc
        cam = dict(R=Rc, t=tc, fx=float(zs["fx"]), skin=zs["skin"], wall=zs["wall"])
    else:
        cam = dict(R=R0, t=np.zeros(3), fx=a.fx, skin=ref["skin"], wall=ref["wall"])
    joints = Pw / 100.0  # joint positions, same frame as the vertices
    if zs is not None:
        joints = (joints @ R0.T) @ Rc + tc
    np.save(out / "joints.npy", joints.astype(np.float32))
    np.save(out / "parents.npy", np.asarray(parents))
    (out / "joint_names.txt").write_text("\n".join(jn) + "\n")
    np.savez_compressed(out / "seq.npz", verts=verts.astype(np.float32), faces=np.asarray(ch.mesh.faces, dtype=np.int32),
                        fps=10.0, clip="joint-output", **cam)
    np.save(out / "times.npy", times.numpy())
    print(f"{T} frames, root depth median {np.median(root[:, 2]):.2f} m -> {out / 'seq.npz'}")


if __name__ == "__main__":
    main()
