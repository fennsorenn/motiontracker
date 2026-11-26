"""The joint model on perfect landmarks of a render sequence: body landmarks (image and MediaPipe-style world) and both
hands' points projected from the truth (no MediaPipe errors, every hand seen); the head from MediaPipe's face mesh.
Writes the outputs (times, G, fingers, root) for `mhr_video.py --outputs`.

    python tools/joint/perfect_inputs.py <render seq dir> <ckpt> <out.npz> [--lever 0.5]
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from mtcore.facepose import CanonicalFace
from mtcore.features import frame_features as body_features
from mtcore.landmarks import LandmarkModel
from mtcore.mhr import load, skeleton_state
from mttrain.gpugen.fk import MhrFK
from mttrain.gpugen.geom import Landmarks, project, quat_to_mat, world_landmarks
from mttrain.hands.model2 import frame_features as hand_features
from mttrain.hands.observe2 import MIRROR_X, canonical_t, image_t
from mttrain.hands.skeleton import HandFK
from mttrain.joint.eval import load_joint, raw_inputs, rollout, seq_history
from mttrain.merger import batch as BT
from mttrain.merger.batch import MERGER

ap = argparse.ArgumentParser(); ap.add_argument("seq"); ap.add_argument("ckpt"); ap.add_argument("out"); ap.add_argument("--lever", type=float, default=0.5)
a = ap.parse_args()
torch.set_num_threads(4)
d = Path(a.seq)
rows = [json.loads(l) for l in open(d / "landmarks.jsonl") if l.strip()]
z = np.load(d / "seq.npz")
ch = load(); pn = list(ch.parameter_transform.names); jn = list(ch.skeleton.joint_names)
rest = skeleton_state(ch, np.zeros(len(pn)))
rest_head = quat_to_mat(torch.tensor(rest[jn.index("c_head"), 3:7], dtype=torch.float32)).numpy()
fc = json.load(open(MERGER / "calib" / "face.json")); BT.blend_bank()
times, _, _, head = raw_inputs(rows, BT.ARKIT, CanonicalFace(), np.array(fc["offset"]), rest_head)  # head from MediaPipe
k = np.clip(np.round(times.numpy() * float(z["fps"])).astype(int), 0, len(z["mp"]) - 1)
mp = torch.tensor(z["mp"][k], dtype=torch.float32)
lm = Landmarks(LandmarkModel(ch, rest)); hfk = HandFK(ch)
fkm = MhrFK(ch, list(range(len(jn))))
with torch.no_grad():
    st = fkm(mp)[None]  # (1, T, J, 8)
    X = lm(st) / 100.0
    R = torch.tensor(z["R"], dtype=torch.float32)[None]; t = torch.tensor(z["t"], dtype=torch.float32)[None]; fx = torch.tensor([float(z["fx"])])
    image = project(X, R, t, fx)[0].numpy()
    world = world_landmarks(X, R, t)[0].numpy()
    T = len(times)
    body = torch.tensor(body_features(times.numpy(), world, image, np.ones((T, 33)), np.ones(T, bool)))
    hp = torch.stack([st[0, :, hfk.mp21[s], :3] for s in "lr"], 1) / 100.0  # (T, 2, 21, 3) world
    C = torch.einsum("tsni,ji->tsnj", hp - t[0], R[0])
    img = image_t(C, fx[0])
    canon = torch.stack([canonical_t(C[:, 0]), canonical_t(C[:, 1] * MIRROR_X)], 1)
    lost = torch.zeros(T, 2, dtype=torch.bool); score = torch.ones(T, 2)
    hands = torch.stack([hand_features(img[:, i], canon[:, i], lost[:, i], i == 1, score[:, i]) for i in range(2)], 1)
o = rollout(load_joint(a.ckpt), {"times": times, "hist": seq_history(times, body, hands, head)}, a.lever, fb=True)[0]
np.savez(a.out, times=times.numpy(), G=o["G"].numpy(), fingers=o["fingers"].numpy(), root=o["root"].numpy())
print("perfect-landmark outputs:", T, "frames ->", a.out)
