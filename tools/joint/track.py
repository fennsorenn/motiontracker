"""Joint model pose track for the comparison video (AvatarSample_F, as the other tracks): own-output rollout at a lever."""
import json, sys
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(4)
from mtcore.facepose import CanonicalFace
from mtcore.mhr import load, skeleton_state
from mttrain.gpugen.geom import quat_to_mat
from mttrain.merger import run as RUN
from mttrain.merger import batch as BT
from mttrain.merger.batch import MERGER, locals_from_globals
from mttrain.joint.eval import raw_inputs, seq_history, rollout, load_joint
lm, out, mg3, ck, lever, name = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
rows = [json.loads(l) for l in open(lm) if l.strip()]
r = RUN.infer(mg3, rows, "AvatarSample_F")
runner, fk, ch = r["runner"], r["fk"], r["ch"]
pn = list(ch.parameter_transform.names); jn = list(ch.skeleton.joint_names)
rest = skeleton_state(ch, np.zeros(len(pn)))
rest_head = quat_to_mat(torch.tensor(rest[jn.index("c_head"), 3:7], dtype=torch.float32)).numpy()
fc = json.load(open(MERGER / "calib" / "face.json"))
BT.blend_bank()
times, body, hands, head = raw_inputs(rows, BT.ARKIT, CanonicalFace(), np.array(fc["offset"]), rest_head)
sq = {"times": times, "hist": seq_history(times, body, hands, head)}
m = load_joint(ck)
o = rollout(m, sq, lever, fb=True)[0]
L = locals_from_globals(o["G"]).numpy().astype(np.float64); F = o["fingers"]
T = len(times)
q = {}
for k, s in enumerate("lr"):
    qq = np.zeros((T, 27), np.float32); qq[:, RUN.OUT_IDX] = F[:, k].numpy(); q[s] = np.clip(qq, fk.lo, fk.hi)
bones = runner.vrm(L); fl = RUN.finger_locals(runner.pose.conv, fk, ch, q)
with open(out / f"{name}.poses.jsonl", "w") as fo:
    for i, tt in enumerate(times.numpy()):
        ob = {n: bones[n][i].round(6).tolist() for n in RUN.OUTPUT_BONES if n in bones}
        ob.update({n: v[i].round(6).tolist() for n, v in fl.items()})
        fo.write(json.dumps({"t": round(float(tt) * 1000, 1), "bones": ob}) + "\n")
print(name, T, "frames")
