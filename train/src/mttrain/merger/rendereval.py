"""Checkpoint selection for merger v3 on the renders (plan `dev-notes/plans/m4-merger-v3.md`): v2's synthetic
validation did not predict real behaviour, so checkpoints are scored on rendered sequences (real MediaPipe output,
ground truth) and on drift over a long real recording.

- Selection subset `SELECT` (the rest of the renders stays held out for the final comparison, `eval2`).
- Per sequence: a cold-start rollout on the merger's own output (as live), history by age; then, as `eval2`:
  wrist height by true height, hand direction, palm, twist gain (corrected measure: true elbow bent >= 35 deg,
  circular fit), wrist lag, wiggle.
- Drift on the long recording (hands-v1, 128 s, no truth): the merger's wrist globals and fingers against p3's per
  16 s window; the growth from the first to the last window.
- Part outputs are cached (`data/merger/calib/v3_render_cache.pt`).
"""

import json
from pathlib import Path

import numpy as np
import torch

from mtcore.facepose import CanonicalFace
from mtcore.hand_features import palm_frame
from mtcore.mhr import load, positions, skeleton_state
from mtcore.paths import DATA

from ..gpugen.geom import quat_to_mat
from ..hands.evaluate2 import LearnedPair
from ..hands.model import OUT_IDX
from ..hands.skeleton import HandFK
from ..infer import Runner
from . import batch as BT
from .batch import MERGER, geodesic, globals_from_locals, locals_from_globals
from .batch3 import by_age
from .eval2 import BINS, I, ang, fk_pts, side_vecs
from .model import OFFSETS, frame_inputs
from .model3 import base_state, prev_vector
from .run import P3, finger_locals, part_outputs

SELECT = [f"m1/renders/contact1/seq0{i}" for i in range(4)] + [f"m4/renders/hands1/seq0{i}" for i in range(5)] + \
         [f"m4/renders/pairs1/seq0{i}" for i in range(5)]
LONG = DATA / "videos" / "hands-v1-full" / "face.landmarks.jsonl"
M1 = DATA / "m1" / "runs" / "m1-v14" / "best.pt"
CACHE = MERGER / "calib" / "v3_render_cache.pt"
AGES = torch.tensor(OFFSETS, dtype=torch.float32) * 0.1


def twist_gain(tw, twt, bent):
    """Circular gain fit of output twist against true twist (deg) on bent-elbow frames; None if < 40 deg of true range."""
    if bent.sum() <= 20 or np.ptp(twt[bent]) <= 40:
        return None
    a, g = np.radians(tw[bent]), np.radians(twt[bent])
    best = None
    for k in np.arange(-0.5, 2.001, 0.01):
        r = a - k * g
        cost = np.mean(1 - np.cos(r - np.angle(np.mean(np.exp(1j * r)))))
        if best is None or cost < best[0]:
            best = (cost, k)
    return best[1]


def lag_signed(t, x, y, lo=-200, hi=400):
    """Lag (ms) of x behind y (positions (T, 3), times t ms): the shift in [lo, hi] (10 ms steps) that best aligns
    them; negative = x leads (predicted poses)."""
    tg = np.arange(t[0] + 500, t[-1] - max(0, -lo), 10.0)
    yi = np.stack([np.interp(tg, t, y[:, c]) for c in range(3)], 1)
    errs = [np.mean(np.linalg.norm(np.stack([np.interp(tg + L, t, x[:, c]) for c in range(3)], 1) - yi, axis=1))
            for L in range(lo, hi + 1, 10)]
    return lo + 10 * int(np.argmin(errs))


@torch.no_grad()
def rollout(model, b, times, lever, pose_set=0):
    """Cold start from the base pose, then own output, history by age. Returns locals (T, NJ, 3, 3), fingers
    (T, 2, NF), globals (T, NJ, 3, 3) of pose set `pose_set` (0 = now, 1 = +50 ms, 2 = +100 ms; the state fed back is
    always set 0)."""
    feats = frame_inputs(b, model.nj, True)[0]
    t = torch.tensor(times, dtype=torch.float32)
    T = len(t)
    idx = by_age(t[None], t[None], AGES)[0]  # (T, O)
    st = base_state(b, 0)
    st = {k: v for k, v in st.items()}
    Ls, Fs, Gs = [], [], []
    lt = torch.full((1,), float(lever))
    for i in range(T):
        dt = torch.tensor([float(t[i] - t[i - 1]) if i else 0.1])
        oo = model(feats[idx[i]][None], prev_vector(st), lt, dt)
        o = oo[0]
        st = {"G": o["G"], "fingers": o["fingers"], "root": o["root"], "up": o["up"]}
        Gs.append(oo[pose_set]["G"][0]); Fs.append(oo[pose_set]["fingers"][0])
    G = torch.stack(Gs)
    return locals_from_globals(G).numpy().astype(np.float64), torch.stack(Fs), G


class RenderEval:
    def __init__(self, select=SELECT, long=LONG, m1=M1, cache=CACHE):
        torch.set_num_threads(4)
        ch = self.ch = load()
        pn = list(ch.parameter_transform.names)
        jn = list(ch.skeleton.joint_names)
        self.runner = Runner(m1, "AvatarSample_D")
        self.hfk = HandFK(ch)
        self.conv = self.runner.pose.conv
        key = {"select": list(select), "long": str(long), "m1": str(m1)}
        if Path(cache).exists() and torch.load(cache, weights_only=False)["key"] == key:
            self.data = torch.load(cache, weights_only=False)["data"]
            return
        pair = LearnedPair(P3, self.hfk)
        fc = json.load(open(MERGER / "calib" / "face.json"))
        rest = skeleton_state(ch, np.zeros(len(pn)))
        rest_head = quat_to_mat(torch.tensor(rest[jn.index("c_head"), 3:7], dtype=torch.float32)).numpy()
        P0 = positions(ch, np.zeros((1, len(pn)), np.float32))[0]
        F_rest = {s: torch.tensor(palm_frame(P0[self.hfk.mp21[s]])[1], dtype=torch.float32) for s in "lr"}
        BT.blend_bank()
        self.data = {"seqs": [], "long": None}
        for sd in select:
            d = DATA / sd
            rows = [json.loads(l) for l in open(d / "landmarks.jsonl") if l.strip()]
            times, b = part_outputs(rows, self.runner, pair, CanonicalFace(), np.array(fc["offset"]), rest_head, F_rest, BT.ARKIT)
            gt = [json.loads(l) for l in open(d / "gt.jsonl") if l.strip()]
            gt_t = np.array([g["t"] for g in gt])
            k = np.clip(np.searchsorted(gt_t, times * 1000 + 0.5, side="right") - 1, 0, len(gt) - 1)
            Xt = np.array([fk_pts(gt[i]["bones"]) for i in k])
            self.data["seqs"].append({"name": sd, "times": times, "b": b, "Xt": Xt})
        rows = [json.loads(l) for l in open(long) if l.strip()]
        times, b = part_outputs(rows, self.runner, pair, CanonicalFace(), np.array(fc["offset"]), rest_head, F_rest, BT.ARKIT)
        self.data["long"] = {"times": times, "b": b}
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"key": key, "data": self.data}, cache)

    def points(self, L, F):
        bones = self.runner.vrm(L)
        q = {}
        for kk, s in enumerate("lr"):
            qq = np.zeros((len(L), 27), np.float32)
            qq[:, OUT_IDX] = F[:, kk].numpy()
            q[s] = np.clip(qq, self.hfk.lo, self.hfk.hi)
        fl = finger_locals(self.conv, self.hfk, self.ch, q)
        return np.array([fk_pts({**{n: bones[n][i] for n in bones}, **{n: v[i] for n, v in fl.items()}}) for i in range(len(L))])

    def __call__(self, model, lever=0.5):
        model.eval()
        m = self.track_metrics(lambda sq: rollout(model, sq["b"], sq["times"], lever)[:2])
        m.update(self.drift(model, lever))
        m["score"] = (m["dir"] + m["palm"] + 20 * m["height_abs"] + 30 * (1 - min(m["twist"], 1.0) if m["twist"] == m["twist"] else 1.0)
                      + abs(m["lag"]) / 10 + 10 * max(0.0, m["wig"] - m["wig_truth"]) + max(0.0, m["drift_growth"]))
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}

    def track_metrics(self, track):
        """track(seq) -> (locals (T, NJ, 3, 3) numpy, fingers (T, 2, NF) torch) for every sequence -> metrics."""
        r = {"h": [], "ht": [], "dir": [], "palm": [], "twist": [], "lag": [], "wig": [], "wig_t": []}
        for sq in self.data["seqs"]:
            L, F = track(sq)
            X, Xt, t = self.points(L, F), sq["Xt"], sq["times"] * 1000
            for s in ("left", "right"):
                v, vt = side_vecs(X, s), side_vecs(Xt, s)
                r["h"].append(v["h"]); r["ht"].append(vt["h"])
                r["dir"].append(ang(v["hand"], vt["hand"])); r["palm"].append(ang(v["palm"], vt["palm"]))
                g = lambda Y, bn: Y[:, I[f"{s}{bn}"]]
                ua, fa = g(Xt, "LowerArm") - g(Xt, "UpperArm"), g(Xt, "Hand") - g(Xt, "LowerArm")
                bent = np.degrees(np.arccos(np.clip(np.sum(ua * fa, 1) / np.linalg.norm(ua, axis=1) / np.linalg.norm(fa, axis=1), -1, 1))) >= 35
                k = twist_gain(v["tw"], vt["tw"], bent)
                if k is not None:
                    r["twist"].append(k)
                r["lag"].append(lag_signed(t, v["wrist"], vt["wrist"]))
                w = lambda d: ang(d[1:-1], (d[:-2] + d[2:]) / np.linalg.norm(d[:-2] + d[2:], axis=1, keepdims=True))
                r["wig"].append(np.median(w(v["hand"]))); r["wig_t"].append(np.median(w(vt["hand"])))
        h, ht = np.concatenate(r["h"]), np.concatenate(r["ht"])
        height = [float(np.median(h[(ht >= lo) & (ht < hi)]) - np.median(ht[(ht >= lo) & (ht < hi)]))
                  for lo, hi in BINS if ((ht >= lo) & (ht < hi)).sum() > 20]
        m = {"dir": float(np.median(np.concatenate(r["dir"]))), "palm": float(np.median(np.concatenate(r["palm"]))),
             "twist": float(np.median(r["twist"])) if r["twist"] else float("nan"), "lag": float(np.median(r["lag"])),
             "wig": float(np.median(r["wig"])), "wig_truth": float(np.median(r["wig_t"])),
             "height_bias": [round(x, 3) for x in height], "height_abs": float(np.mean(np.abs(height)))}
        return m

    def drift(self, model, lever):
        lg = self.data["long"]
        b, times = lg["b"], lg["times"]
        _, F, G = rollout(model, b, times, lever)
        Gp = globals_from_locals(b["body"]["rot"][0].clone())
        for s in "lr":
            lost = b["hand"][s]["lost"][0]
            Gp[:, BT.J[f"{s}_wrist"]] = torch.where(lost[:, None, None], Gp[:, BT.J[f"{s}_wrist"]], b["hand"][s]["G"][0])
        wj = [BT.J["l_wrist"], BT.J["r_wrist"]]
        e_w = torch.rad2deg(geodesic(G[:, wj], Gp[:, wj])).mean(-1).numpy()
        Fp = torch.stack([b["hand"][s]["fingers"][0] for s in "lr"], 1)
        e_f = torch.rad2deg(torch.abs(F - Fp).mean((-1, -2))).numpy()
        win = [(times >= a) & (times < a + 16) for a in np.arange(times[0], times[-1] - 8, 16)]
        ww = [float(e_w[m].mean()) for m in win if m.any()]
        wf = [float(e_f[m].mean()) for m in win if m.any()]
        return {"drift_wrist": [round(x, 1) for x in ww], "drift_fing": [round(x, 1) for x in wf],
                "drift_growth": float(max(ww[-1] - ww[0], 0) + max(wf[-1] - wf[0], 0))}
