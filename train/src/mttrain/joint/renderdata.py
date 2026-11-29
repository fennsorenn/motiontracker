"""Real detector output in the joint model's training mix (owner 2026-11-25, final run): rendered sequences (real
MediaPipe Holistic on Blender renders of MHR bodies, exact truth) as batches in `JointBatches.sample`'s format, at the
renders' 10 Hz. The sets used for selection and evaluation stay out (`EVAL`: contact1, hands1, pairs1 and keypose1
seq08-11).

Per sequence, precomputed once: the raw inputs and their history (`joint.eval.raw_inputs` / `seq_history`), and the
truth at every landmark frame (targets, +50 / +100 ms ahead, the feedback ages behind) from the model parameters.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

from mtcore.paths import DATA

TRAIN_SETS = ["m1/renders/fov1", "m1/renders/rest1", "m1/renders/v1", "m1/renders/head1", "m4/renders/body1",
              "m4/renders/body2", "m4/renders/hands2", "m4/renders/hands3", "m4/renders/pairs2", "m4/renders/pairs3"] + \
             [f"m4/renders/keypose1/seq{i:02d}" for i in range(8)] + \
             ["m4/renders/close3"]  # next run (owner 2026-11-26): webcam-close framing, new hand clips (tools/joint/close_framing.py)
CLOSE_EVAL = [f"m4/renders/close2/seq{i:02d}" for i in range(9)]  # the owner's framing (evaluation only)
INTERACTION_EVAL = [f"m4/renders/keypose1/seq{i:02d}" for i in range(8, 12)]


def seq_dirs(entries=TRAIN_SETS):
    out = []
    for e in entries:
        d = DATA / e
        out += [d] if (d / "seq.npz").exists() else sorted(p for p in d.glob("seq*") if (p / "landmarks.jsonl").exists())
    return out


class RenderBatches:
    def __init__(self, tb, entries=TRAIN_SETS, cache=None):
        """tb: a `JointBatches` (its body generator's FK, targets and landmarks; its finger indices)."""
        from mtcore.facepose import CanonicalFace
        from mtcore.mhr import skeleton_state
        from ..gpugen.geom import quat_to_mat
        from ..hands.model import OUT_IDX
        from ..merger import batch as BT
        from ..merger.batch import MERGER, globals_from_locals
        from .eval import raw_inputs, seq_history
        from .model import FB_AGES
        self.dev, self.gen = tb.dev, tb.gen
        cache = Path(cache or DATA / "joint" / "calib" / "render_train_cache.pt")
        dirs = seq_dirs(entries)
        key = [str(d) for d in dirs]
        if cache.exists() and torch.load(cache, weights_only=False)["key"] == key:
            self.seqs = torch.load(cache, weights_only=False)["seqs"]
            return
        ch = tb.body_ch
        pn, jn = list(ch.parameter_transform.names), list(ch.skeleton.joint_names)
        rest = skeleton_state(ch, np.zeros(len(pn)))
        rest_head = quat_to_mat(torch.tensor(rest[jn.index("c_head"), 3:7], dtype=torch.float32)).numpy()
        fc = json.load(open(MERGER / "calib" / "face.json"))
        BT.blend_bank()
        args = (BT.ARKIT, CanonicalFace(), np.array(fc["offset"]), rest_head)
        body = tb.body
        self.seqs = []
        for d in dirs:
            rows = [json.loads(l) for l in open(d / "landmarks.jsonl") if l.strip()]
            times, bodyf, handf, headf = raw_inputs(rows, *args)
            z = np.load(d / "seq.npz")
            fps_src, mp = float(z["fps"]), torch.tensor(z["mp"], dtype=torch.float32, device=self.dev)
            R = torch.tensor(z["R"], dtype=torch.float32, device=self.dev)[None]
            t = torch.tensor(z["t"], dtype=torch.float32, device=self.dev)[None]

            def truth_at(tq):
                k = torch.round(tq * fps_src).long()
                ok = (k >= 0) & (k <= len(mp) - 1)
                m = mp[k.clamp(0, len(mp) - 1)]
                with torch.no_grad():
                    st = body.fk(m)[None]
                    rot, pos, off = body.targets(st, R)
                    root, up = body.targets.root(st, R, t)
                    cof = body.targets.contact_offsets(st, R, body.lm(st))
                fing = torch.stack([m[:, tb.fing[s]] for s in "lr"], 1)
                return {"rot": rot[0], "pos": pos[0], "off": off[0], "root": root[0], "up": up[0], "cof": cof[0],
                        "fingers": fing, "valid": ok}
            tt = times.to(self.dev)
            now = truth_at(tt)
            fut = {h: truth_at(tt + h) for h in (0.05, 0.1)}
            prev = torch.cat([tt[:1] - 0.1, tt[:-1]])
            ages = [tt - prev] + [torch.full_like(tt, a) for a in FB_AGES[1:]]
            fb = []
            for a in ages:
                s = truth_at(tt - a)
                fb.append({"G": globals_from_locals(s["rot"]), "fingers": s["fingers"][..., OUT_IDX], "root": s["root"],
                           "up": s["up"]})
            hist, age, valid = seq_history(times, bodyf, handf, headf)
            inside = (handf[:, :, 72] < 0.5)  # the hand's truth is scored as seen when the detector found it
            cpu = lambda x: {k: v.cpu() for k, v in x.items()}
            self.seqs.append({"name": str(d), "fx": float(z["fx"]), "times": times, "x": {**hist, "age": age, "valid": valid},
                              "target": cpu(now), "future": {h: cpu(f) for h, f in fut.items()},
                              "fb_truth": [cpu(f) for f in fb], "fb_age": torch.stack(ages, 1).cpu(), "inside": inside})
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"key": key, "seqs": self.seqs}, cache)

    def sample(self, B, seconds):
        """B windows of `seconds` at the renders' 10 Hz -> a batch like `JointBatches.sample` (fps 10)."""
        fps = 10.0
        K = int(math.ceil(seconds * fps)) + 1
        picks = []
        for _ in range(B):
            while True:
                s = self.seqs[int(torch.randint(len(self.seqs), (1,), generator=self.gen, device=self.dev))]
                T = len(s["times"])
                if T > K:
                    break
            a = int(torch.randint(T - K + 1, (1,), generator=self.gen, device=self.dev))
            picks.append((s, a))
        dev = self.dev
        st = lambda f: torch.stack([f(s, a) for s, a in picks]).to(dev)
        x = {k: st(lambda s, a, k=k: s["x"][k][a:a + K]) for k in picks[0][0]["x"]}
        tg = {k: st(lambda s, a, k=k: s["target"][k][a:a + K]) for k in ("rot", "pos", "off", "root", "up", "cof", "fingers")}
        tg["inside"] = st(lambda s, a: s["inside"][a:a + K])
        fut = {h: {k: st(lambda s, a, h=h, k=k: s["future"][h][k][a:a + K]) for k in picks[0][0]["future"][h]}
               for h in (0.05, 0.1)}
        nA = len(picks[0][0]["fb_truth"])
        fb_truth = [{k: st(lambda s, a, i=i, k=k: s["fb_truth"][i][k][a:a + K]) for k in picks[0][0]["fb_truth"][i]}
                    for i in range(nA)]
        return {"x": x, "fb_truth": fb_truth, "fb_age": st(lambda s, a: s["fb_age"][a:a + K]),
                "t": st(lambda s, a: s["times"][a:a + K]), "fps": fps,
                "fx": torch.tensor([s["fx"] for s, _ in picks], device=dev), "future": fut, "target": tg}
