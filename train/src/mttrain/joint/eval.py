"""Joint model evaluation on the renders (plan `dev-notes/plans/m5-joint-model.md`, steps 4-5): real MediaPipe output
with ground truth, as merger v3's `merger.rendereval` (same sequences, metrics and drift check), plus
- **fingertip screen-space error** (owner's acceptance): the five fingertips of each hand projected with the render
  camera, error in metres at the true depth; and the error of the vectors between the two hands' fingertips;
- the joint model's own inputs from the recorded landmarks (`raw_inputs`, the features the training batches
  simulate) and its rollout on its own output (`rollout`; cold start without feedback, `fb=False`: never any).

    uv run python -m mttrain.joint.eval --ckpt data/joint/runs/ja1/best.pt [--sets held-out] --out eval.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mtcore.facepose import CanonicalFace, fit
from mtcore.features import frame_features as body_features
from mtcore.hand_features import canonical
from mtcore.mhr import load, skeleton_state
from mtcore.paths import DATA

from ..gpugen.fk import MhrFK
from ..gpugen.geom import Targets
from ..hands.imagecal import image_points
from ..hands.model import OUT_IDX
from ..hands.model2 import frame_features as hand_features
from ..hands.scorecal import hand_score
from ..hands.skeleton import HandFK
from ..merger import batch as BT
from ..merger.batch import MERGER, globals_from_locals, locals_from_globals, geodesic
from ..merger.losses3 import HandPoints, WRIST
from ..merger.model import N_BLEND
from ..merger.rendereval import LONG, SELECT, RenderEval
from ..skeleton import OUT_JOINTS, fk
from .batch import BODY_PRESENT, HAND_LOST, HEAD_SEEN, history
from .losses import fingertip_screen, rel_tips
from ..merger.losses3 import points
from .model import DENSE_S, FB_AGES, N_FB, JointModel, fb_vector

JOINT = DATA / "joint"
DENSE_N = int(np.floor(DENSE_S * 30.0 + 1e-6)) + 1


def raw_inputs(rows, names, canon, face_offset, rest_head):
    """Recorder-format frames -> times (T,) s, body (T, 232), hands (T, 2, 74), head (T, 62) float32 tensors."""
    T = len(rows)
    times = np.array([r["t"] for r in rows]) / 1000.0
    world, image, vis = np.zeros((T, 33, 3)), np.zeros((T, 33, 3)), np.zeros((T, 33))
    present = np.zeros(T, bool)
    img, can, lost, score = np.zeros((T, 2, 21, 3)), np.zeros((T, 2, 21, 3)), np.ones((T, 2), bool), np.zeros((T, 2))
    head = np.zeros((T, 6 + 2 + 1 + 1 + N_BLEND + 1))
    for i, f in enumerate(rows):
        if f.get("pose") and f.get("pose2d"):
            p = np.asarray(f["pose"])
            world[i], vis[i], image[i] = p[:, :3], p[:, 3], np.asarray(f["pose2d"])[:, :3]
            present[i] = True
        for k, (side, S) in enumerate((("l", "left"), ("r", "right"))):
            score[i, k] = hand_score(f, side)
            if f.get(f"{S}Hand2d") and f.get(f"{S}Hand"):
                img[i, k] = image_points(f[f"{S}Hand2d"], "l")
                can[i, k] = canonical(np.array(f[f"{S}Hand"]), side)
                lost[i, k] = False
        if f.get("face") and len(f["face"]) >= 468:
            r = fit(canon, np.asarray(f["face"])[:468, :3])
            G = r["R"] @ face_offset.T @ rest_head.T
            head[i, :6] = G[:, :2].T.reshape(-1)
            head[i, 6:8], head[i, 8], head[i, 9] = r["centre"], np.log(r["scale"]), 1.0
        bs = f.get("blendshapes")
        if bs:
            head[i, 10:10 + N_BLEND] = [bs.get(n, 0.0) for n in names]
            head[i, -1] = 1.0
    body = body_features(times, world, image, vis, present)
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    I, C, L, Sc = t(img), t(can), torch.tensor(lost), t(score)
    hands = torch.stack([hand_features(I[:, k], C[:, k], L[:, k], k == 1, Sc[:, k]) for k in range(2)], 1)
    return t(times), t(body), hands, t(head)


def seq_history(times, body, hands, head):
    """Whole-sequence history tensors (T, S, ...) as the training batches build them."""
    T = len(times)
    parts = {"body": body[None], "hands": hands[None], "head": head[None]}
    ok = {"body": body[None, :, BODY_PRESENT] > 0.5, "hands": (hands[None, ..., HAND_LOST] < 0.5).all(-1),
          "head": head[None, :, HEAD_SEEN] > 0.5}
    h, age, valid = history(times[None], times[None], torch.arange(T)[None], parts, ok, DENSE_N)
    return {k: v[0] for k, v in h.items()}, age[0], valid[0]


@torch.no_grad()
def rollout(model, sq, lever, fb=True, dev="cpu", fb_off=()):
    """Own-output rollout over a sequence's raw inputs -> list over pose sets of dicts G (T, NJ, 3, 3), fingers
    (T, 2, NF), root (T, 3). fb_off: feedback parts (`model.FB_PARTS` names) always fed back as absent (2026-11-28:
    the hands' lag rides on the fed-back wrist)."""
    from .model import FB_PARTS
    keep = torch.tensor([n not in fb_off for n in FB_PARTS], device=dev)
    h, age, valid = sq["hist"]
    times = sq["times"]
    T = len(times)
    lv = torch.full((1,), float(lever), device=dev)
    vecs = []  # fed-back output vectors per frame
    outs = []
    for i in range(T):
        ti = float(times[i])
        ages = [ti - float(times[i - 1]) if i else 1 / 30] + list(FB_AGES[1:])
        fbv, pres = [], []
        for a in ages:
            tq = ti - a
            ok = fb and i > 0 and tq >= float(times[0]) - 1e-6
            if ok:
                j = int(np.searchsorted(times[:i].numpy(), tq, side="right")) - 1
                j = max(0, min(j, i - 1))
                if j + 1 <= i - 1 and times[j + 1] > times[j]:
                    w = float((tq - times[j]) / (times[j + 1] - times[j]))
                    w = min(max(w, 0.0), 1.0)
                    v = vecs[j] * (1 - w) + vecs[j + 1] * w
                else:
                    v = vecs[j]
            else:
                v = torch.zeros_like(vecs[0]) if vecs else None
            fbv.append(v)
            pres.append(ok)
        if fbv[0] is None:
            from .model import FB_DIM
            fbv = [torch.zeros(FB_DIM, device=dev)] * len(ages)
        o = model(h["body"][i:i + 1].to(dev), h["hands"][i:i + 1].to(dev), h["head"][i:i + 1].to(dev),
                  age[i:i + 1].to(dev), valid[i:i + 1].to(dev), torch.stack(fbv)[None],
                  torch.tensor([ages], dtype=torch.float32, device=dev),
                  torch.tensor(pres, device=dev)[None, :, None].expand(1, len(ages), N_FB) & keep, lv)
        vecs.append(fb_vector({k: o[0][k] for k in ("G", "fingers", "root", "up")})[0])
        outs.append(o)
    return [{k: torch.cat([o[s][k] for o in outs]).cpu() for k in ("G", "fingers", "root", "up")} for s in range(len(outs[0]))]


class JointEval:
    def __init__(self, select=SELECT, long=LONG, name="select", dev="cpu"):
        self.dev = dev
        self.rv = RenderEval(select=select, long=long, cache=MERGER / "calib" / f"v3_render_cache_{name}.pt")
        self.hp = HandPoints("cpu")
        cache = JOINT / "calib" / f"render_raw_{name}.pt"
        key = {"select": list(select), "long": str(long)}
        if cache.exists() and torch.load(cache, weights_only=False)["key"] == key:
            self.data = torch.load(cache, weights_only=False)["data"]
        else:
            self.data = self._build(select, long)
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"key": key, "data": self.data}, cache)
        for sq in self.data["seqs"] + [self.data["long"]]:
            sq["hist"] = seq_history(sq["times"], sq["body"], sq["hands"], sq["head"])

    def _build(self, select, long):
        ch = load()
        pn = list(ch.parameter_transform.names)
        jn = list(ch.skeleton.joint_names)
        rest = skeleton_state(ch, np.zeros(len(pn)))
        targets = Targets(jn, rest)
        fkm = MhrFK(ch, sorted(set(targets.idx.tolist())))
        hfk = HandFK(ch)
        fing = {s: torch.tensor(hfk.idx[s]) for s in "lr"}
        fc = json.load(open(MERGER / "calib" / "face.json"))
        from ..gpugen.geom import quat_to_mat
        rest_head = quat_to_mat(torch.tensor(rest[jn.index("c_head"), 3:7], dtype=torch.float32)).numpy()
        BT.blend_bank()
        args = (BT.ARKIT, CanonicalFace(), np.array(fc["offset"]), rest_head)
        data = {"seqs": [], "long": None}
        for sd in select:
            d = DATA / sd
            rows = [json.loads(l) for l in open(d / "landmarks.jsonl") if l.strip()]
            times, body, hands, head = raw_inputs(rows, *args)
            z = np.load(d / "seq.npz")
            k = np.clip(np.round(times.numpy() * float(z["fps"])).astype(int), 0, len(z["mp"]) - 1)
            mp = torch.tensor(z["mp"][k], dtype=torch.float32)
            R = torch.tensor(z["R"], dtype=torch.float32)[None]
            st = fkm(mp)[None]
            rot, pos, off = targets(st, R)
            root, _ = targets.root(st, R, torch.tensor(z["t"], dtype=torch.float32)[None])
            # fkm keeps only the target joints; finger truth straight from the parameters
            fingers = torch.stack([mp[:, fing[s]][:, OUT_IDX] for s in "lr"], 1)
            data["seqs"].append({"name": sd, "times": times, "body": body, "hands": hands, "head": head,
                                 "truth": {"rot": rot[0], "off": off[0], "root": root[0], "fingers": fingers,
                                           "fx": float(z["fx"])}})
        rows = [json.loads(l) for l in open(long) if l.strip()]
        times, body, hands, head = raw_inputs(rows, *args)
        data["long"] = {"times": times, "body": body, "hands": hands, "head": head}
        return data

    def tips(self, G, F, root, tr):
        """Fingertip screen errors (cm): per hand median, between the hands median."""
        Gt, Pt = fk(tr["rot"][None], tr["off"][None])
        _, P = fk(locals_from_globals(G)[None], tr["off"][None])
        fx = torch.tensor([tr["fx"]])
        per, btw = fingertip_screen(G[None], P, root[None], F[None], Gt, Pt, tr["root"][None], tr["fingers"][None], fx, self.hp)
        X, Xt = points(G[None], P, self.hp(F[None])), points(Gt, Pt, self.hp(tr["fingers"][None]))
        r2, r3 = rel_tips(X, root[None], Xt, tr["root"][None], fx)
        # wrists in the camera frame (hand-to-hand distance, dropout behaviour)
        W = torch.stack([P[0, :, WRIST[s]] for s in "lr"], 1) + root[:, None]
        Wt = torch.stack([Pt[0, :, WRIST[s]] for s in "lr"], 1) + tr["root"][:, None]
        return per[0], btw[0], r2[0], r3[0], W, Wt

    def system_metrics(self, track):
        """track(i, seq) -> (G (T, NJ, 3, 3), fingers (T, 2, NF), root (T, 3)) -> render metrics + fingertips."""
        res = {}
        cache = {}
        for i, sq in enumerate(self.data["seqs"]):
            cache[sq["name"]] = track(i, sq)

        def tr(rsq):
            G, F, _ = cache[rsq["name"]]
            return locals_from_globals(G).numpy().astype(np.float64), F
        res.update(self.rv.track_metrics(tr))
        per, btw, rel2, rel3, fing, hd, lost_w, onset_j = [], [], [], [], [], [], [], []
        for sq in self.data["seqs"]:
            G, F, root = cache[sq["name"]]
            p, b, r2, r3, W, Wt = self.tips(G, F, root, sq["truth"])
            seen2 = sq["hands"][:, :, 72] < 0.5  # (T, 2)
            seen = seen2.any(-1)
            rel2.append(r2[seen]); rel3.append(r3[seen])
            per.append(p.flatten())
            if any(k in sq["name"] for k in ("pairs", "keypose", "close")):  # two-hand clips (close2/3: hand clips)
                btw.append(b)
            # fingers (deg, frames with that hand seen)
            fing.append(torch.rad2deg((F - sq["truth"]["fingers"]).abs().mean(-1))[seen2])
            # distance between the hands (wrists), error in cm
            hd.append(((W[:, 0] - W[:, 1]).norm(dim=-1) - (Wt[:, 0] - Wt[:, 1]).norm(dim=-1)).abs())
            # dropout: wrist position error while the hand is lost, and the jump at a loss onset (change over the
            # onset frame beyond the truth's change)
            fx = sq["truth"]["fx"]
            for k in range(2):
                # on screen, metres at the true depth; only frames with the true wrist inside the image
                u = fx * W[:, k, :2] / W[:, k, 2:3].clamp_min(0.05)
                ut = fx * Wt[:, k, :2] / Wt[:, k, 2:3].clamp_min(0.05)
                inside = (ut[:, 0].abs() < 0.45) & (ut[:, 1].abs() < 0.45 * 0.75) & (Wt[:, k, 2] > 0.1)
                e = (u - ut) * (Wt[:, k, 2:3] / fx)
                lk = ~seen2[:, k] & inside
                lost_w.append(e.norm(dim=-1)[lk])
                on = torch.nonzero(lk[1:] & ~lk[:-1] & inside[:-1])[:, 0] + 1
                if len(on):
                    onset_j.append((e[on] - e[on - 1]).norm(dim=-1))
        res["tip_cm"] = float(torch.cat(per).median()) * 100
        res["tip_between_cm"] = float(torch.cat(btw).median()) * 100 if btw else float("nan")
        # fingertips relative to the wrist (hand only), frames with a hand seen
        res["rel2d_cm"], res["rel3d_cm"] = float(torch.cat(rel2).median()) * 100, float(torch.cat(rel3).median()) * 100
        md = lambda v: float(torch.cat(v).median()) * 100 if v and len(torch.cat(v)) else float("nan")
        res["fing_deg"] = float(torch.cat(fing).median())
        res["hands_dist_cm"] = md(hd)
        res["lost_wrist_cm"] = md(lost_w)
        res["onset_jump_cm"] = md(onset_j)
        return res

    def drift(self, model, lever, fb=True):
        lg, b = self.data["long"], self.rv.data["long"]["b"]
        times = self.rv.data["long"]["times"]
        o = rollout(model, lg, lever, fb, self.dev)[0]
        G, F = o["G"], o["fingers"]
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

    def model_metrics(self, model, lever=0.5, fb=True, pose_set=0, drift=True):
        model.eval()
        m = self.system_metrics(lambda i, sq: tuple(rollout(model, sq, lever, fb, self.dev)[pose_set][k]
                                                    for k in ("G", "fingers", "root")))
        if drift:
            m.update(self.drift(model, lever, fb))
        return m

    def __call__(self, model, lever=0.5):
        """Selection metrics at `lever` and the score (merger v3's plus the fingertip terms)."""
        m = self.model_metrics(model, lever)
        tw = m["twist"]
        m["score"] = (m["dir"] + m["palm"] + 20 * m["height_abs"] + 30 * (1 - min(tw, 1.0) if tw == tw else 1.0)
                      + abs(m["lag"]) / 10 + 10 * max(0.0, m["wig"] - m["wig_truth"]) + max(0.0, m["drift_growth"])
                      + 2 * m["tip_cm"] + (2 * m["tip_between_cm"] if m["tip_between_cm"] == m["tip_between_cm"] else 0)
                      + 2 * m["rel2d_cm"] + 1 * m["hands_dist_cm"] + 1 * (m["lost_wrist_cm"] if m["lost_wrist_cm"] == m["lost_wrist_cm"] else 0)
                      + 2 * (m["onset_jump_cm"] if m["onset_jump_cm"] == m["onset_jump_cm"] else 0))
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}

    def body_metrics(self, model, lever=0.5):
        """Next-run checks (2026-11-26): depth drift (sd of model / true root depth within a clip, %), depth bias (%),
        shoulder joints relative to the chest (3D error, cm; the true bone lengths), projected shoulder width (model /
        truth, on screen), camera tilt gain (slope of the model's tilt over the
        clips' true tilts, 1 = follows fully)."""
        drift, bias, sh, shw, tilt, tilt_t = [], [], [], [], [], []
        L, R = OUT_JOINTS.index("l_uparm"), OUT_JOINTS.index("r_uparm")
        for sq in self.data["seqs"]:
            o = rollout(model, sq, lever)[0]
            tr = sq["truth"]
            r = (o["root"][:, 2] / tr["root"][:, 2]).numpy()
            drift.append(np.std(r) * 100); bias.append((np.median(r) - 1) * 100)
            _, P = fk(locals_from_globals(o["G"])[None], tr["off"][None]); _, Pt = fk(tr["rot"][None], tr["off"][None])
            C = OUT_JOINTS.index("c_spine3")
            rel = lambda Q: Q[0][:, [L, R]] - Q[0][:, C:C + 1]
            sh.append(float((rel(P) - rel(Pt)).norm(dim=-1).median()) * 100)
            fx = tr["fx"]
            pr = lambda Q, r: fx * (Q[0][:, [L, R], :2] + r[:, None, :2]) / (Q[0][:, [L, R], 2:3] + r[:, None, 2:3])
            w, wt = pr(P, o["root"]), pr(Pt, tr["root"])
            shw.append(float(((w[:, 0] - w[:, 1]).norm(dim=-1) / (wt[:, 0] - wt[:, 1]).norm(dim=-1)).median()))
            up = torch.nn.functional.normalize(o["up"], dim=-1).numpy()
            tilt.append(float(np.degrees(np.arcsin(np.clip(np.median(up[:, 2]), -1, 1)))))
            Rc = np.load(DATA / sq["name"] / "seq.npz")["R"]
            tilt_t.append(float(np.degrees(np.arcsin(np.clip(Rc[2, 1], -1, 1)))))
        tilt, tilt_t = np.array(tilt), np.array(tilt_t)
        gain = float(np.polyfit(tilt_t, tilt, 1)[0]) if np.ptp(tilt_t) > 5 else float("nan")
        return {"depth_drift_pct": float(np.median(drift)), "depth_bias_pct": float(np.median(bias)),
                "shoulder_rel_cm": float(np.median(sh)), "shoulder_img_ratio": float(np.median(shw)), "tilt_gain": gain, "tilt_err_deg": float(np.median(np.abs(tilt - tilt_t)))}

    def lever_check(self, model):
        """Lag and wiggle at lever 0 and 1 (no drift run): a dead lever shows as no difference."""
        r = {}
        for lv in (0.0, 1.0):
            m = self.model_metrics(model, lv, drift=False)
            r[f"lag@{lv:g}"], r[f"wig@{lv:g}"] = m["lag"], m["wig"]
        return r


def load_joint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = JointModel(**ck.get("arch", {}))
    m.load_state_dict(ck["model"])
    return m.eval()


def main():
    from ..merger.eval3 import ALL, HELD_OUT, p3_alone
    from ..merger.model import OFFSETS, corrected, frame_inputs, load_merger
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--mg3", default=str(MERGER / "runs" / "mg3" / "best.pt"))
    ap.add_argument("--levers", default="0,0.5,1")
    ap.add_argument("--sets", default="held-out", choices=["held-out", "all", "select", "interaction", "close"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    from .renderdata import CLOSE_EVAL, INTERACTION_EVAL
    sel = {"held-out": HELD_OUT, "all": ALL, "select": SELECT, "interaction": INTERACTION_EVAL, "close": CLOSE_EVAL}[a.sets]
    ev = JointEval(select=sel, name=a.sets)
    rv = ev.rv
    by_name = {sq["name"]: sq for sq in rv.data["seqs"]}
    m1_root = lambda sq: by_name[sq["name"]]["b"]["body"]["root"][0]
    mg3 = load_merger(torch.load(a.mg3, map_location="cpu", weights_only=False)).eval()

    def mg3_track(i, sq):
        b = by_name[sq["name"]]["b"]
        feats = frame_inputs(b, mg3.nj, mg3.root)
        T = feats.shape[1]
        idx = torch.tensor([[max(0, j - o) for o in OFFSETS] for j in range(T)])
        with torch.no_grad():
            out = mg3(feats[0, idx])
        L = corrected(b["base"][0, :, :mg3.nj], out["res"])
        F = torch.stack([b["hand"][s]["fingers"][0] for s in "lr"], 1) + out["fingers_res"]
        return globals_from_locals(L), F, m1_root(sq)

    def p3_track(i, sq):
        L, F = p3_alone(by_name[sq["name"]]["b"])
        return globals_from_locals(torch.tensor(L, dtype=torch.float32)), F, m1_root(sq)

    def base_track(i, sq):
        b = by_name[sq["name"]]["b"]
        return globals_from_locals(b["base"][0]), torch.stack([b["hand"][s]["fingers"][0] for s in "lr"], 1), m1_root(sq)

    res = {}
    for name, fn in {"base": base_track, "p3 alone": p3_track, "mg3": mg3_track}.items():
        res[name] = ev.system_metrics(fn)
        print(name, json.dumps(res[name]), flush=True)
    body = {}
    for c in a.ckpt:
        m = load_joint(c)
        nm = Path(c).parent.name if Path(c).stem == "best" else f"{Path(c).parent.name}-{Path(c).stem}"  # best and final of one run apart
        for lv in [float(x) for x in a.levers.split(",")]:
            res[f"{nm}@{lv:g}"] = ev.model_metrics(m, lv)
            print(f"{nm}@{lv:g}", json.dumps(res[f"{nm}@{lv:g}"]), flush=True)
        res[f"{nm}@0.5 no feedback"] = ev.model_metrics(m, 0.5, fb=False, drift=False)
        for ps, lbl in ((1, "+50ms"), (2, "+100ms")):
            res[f"{nm}@0.5{lbl}"] = ev.model_metrics(m, 0.5, pose_set=ps, drift=False)
        for k in (f"{nm}@0.5 no feedback", f"{nm}@0.5+50ms", f"{nm}@0.5+100ms"):
            print(k, json.dumps(res[k]), flush=True)
        body[nm] = ev.body_metrics(m)
        print(f"{nm} body", json.dumps(body[nm]), flush=True)
    json.dump({**res, "body": body}, open(a.out, "w"), indent=1)
    print()
    print(f"{'system':24s} {'dir':>6s} {'palm':>6s} {'twist':>6s} {'lag':>5s} {'wiggle':>12s} {'tips cm':>8s} {'between':>8s} {'rel2d':>6s} {'rel3d':>6s}  drift wrist/fingers")
    for name, r in res.items():
        dr = f"{r['drift_wrist'][0]:.0f}->{r['drift_wrist'][-1]:.0f} / {r['drift_fing'][0]:.0f}->{r['drift_fing'][-1]:.0f}" if "drift_wrist" in r else ""
        print(f"{name:24s} {r['dir']:6.1f} {r['palm']:6.1f} {r['twist']:6.2f} {r['lag']:5.0f} {r['wig']:5.2f} ({r['wig_truth']:.2f})"
              f" {r['tip_cm']:8.2f} {r['tip_between_cm']:8.2f} {r['rel2d_cm']:6.2f} {r['rel3d_cm']:6.2f}"
              f" fing {r['fing_deg']:5.1f} hands {r['hands_dist_cm']:5.2f} lost {r['lost_wrist_cm']:5.2f} jump {r['onset_jump_cm']:4.2f}  {dr}")
    for nm, b in body.items():
        print(f"{nm:24s} depth drift {b['depth_drift_pct']:.1f}%, depth bias {b['depth_bias_pct']:+.1f}%, shoulders vs chest {b['shoulder_rel_cm']:.1f} cm, on-screen shoulder width x{b['shoulder_img_ratio']:.3f}, "
              f"tilt gain {b['tilt_gain']:.2f} (median error {b['tilt_err_deg']:.1f} deg)")


if __name__ == "__main__":
    main()
