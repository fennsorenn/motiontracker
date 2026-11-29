"""Training batches for the joint model (plan `dev-notes/plans/m5-joint-model.md`, step 1).

The data of merger v3 (`merger.batch3.BatchesV3`: body sources + the merger pool with hand events, the v2
calibration, mixed detector rates 10-30 fps, the truth ahead for the predicted poses), but the model reads the raw
detector observations instead of the body and hand models' outputs:
- body: the 33 landmarks' frame features (`gpugen.features.frame_features`, as the body model reads them);
- hands: both hands' frame features (`hands.model2.frame_features`, the right hand mirrored);
- head: the simulated face-mesh head pose, centre, scale, seen, plus real recorded blendshapes (unpaired, dropout).

History per target frame (`history`): every detector frame up to `model.DENSE_S` old (newest first, exact ages),
then samples interpolated at `model.INTERP_AGES` (linear between the two neighbouring frames per part; the nearer
frame when either side lacks that part). Neighbouring output frames share almost all inputs, so outputs can't
alternate with the history picks (`PLAN.md` §7.7). 10% of samples start a session inside the history.

Feedback truth (`fb_truth`): the true pose at the previous target frame and at `model.FB_AGES` ages, from which the
training loop builds the fed-back history (truth with noise, perturbed, foreign, garbage, absent).
"""

import json
import math

import torch

from ..gpugen.geom import quat_to_mat
from ..hands.model import OUT_IDX
from ..hands.model2 import frame_features as hand_features
from ..merger.batch import SRC_FPS, HAND_LM, combine, globals_from_locals, push_shift  # noqa: F401
from ..merger.batch3 import HORIZONS, BatchesV3
from ..merger.model import N_BLEND, to6d
from .model import DENSE_S, FB_AGES, INTERP_AGES

BODY_PRESENT = 231  # index of the present flag in the body frame features
HAND_LOST = 72
HEAD_SEEN = 9


def head_features(hG, hc, hs, seen, bs, bs_present):
    s = seen[..., None].float()
    return torch.cat([to6d(hG) * s, hc * s, hs[..., None] * s, s, bs, bs_present[..., None].float()], -1)


def gather_t(x, idx):
    """x (B, T, ...), idx (B, ...) -> (B, ..., x.shape[2:])."""
    B = x.shape[0]
    flat = idx.reshape(B, -1)
    g = x.gather(1, flat.reshape(B, -1, *([1] * (x.dim() - 2))).expand(B, flat.shape[1], *x.shape[2:]))
    return g.reshape(*idx.shape, *x.shape[2:])


def history(times, tt, tgt, parts, ok, dense_n, start=None):
    """times (B, T) frame times (+inf padding), tt (B, K) target times, tgt (B, K) target frame indices,
    parts {name: (B, T, ...)} per-frame features, ok {name: (B, T) bool} part usable per frame, dense_n samples of
    dense history, start (B,) s or None (no frames before it) -> ({name: (B, K, S, ...)}, age (B, K, S),
    valid (B, K, S))."""
    B, K = tt.shape
    dev = times.device
    tz = torch.where(torch.isfinite(times), times, torch.full_like(times, 1e9))
    out = {n: [] for n in parts}
    ages, valids = [], []
    # dense: target frame and the frames before it
    for j in range(dense_n):
        i = tgt - j
        ti = tz.gather(1, i.clamp_min(0))
        age = tt - ti
        v = (i >= 0) & (age <= DENSE_S + 1e-3)
        for n, x in parts.items():
            out[n].append(gather_t(x, i.clamp_min(0)))
        ages.append(torch.where(v, age, torch.zeros_like(age)))
        valids.append(v)
    # interpolated at fixed ages
    T = times.shape[1]
    for a in INTERP_AGES:
        tq = tt - a
        i0 = torch.searchsorted(tz.contiguous(), tq.contiguous(), right=True) - 1
        v = i0 >= 0
        i0c = i0.clamp(0, T - 1)
        i1 = (i0c + 1).clamp(max=T - 1)
        t0, t1 = tz.gather(1, i0c), tz.gather(1, i1)
        w = ((tq - t0) / (t1 - t0).clamp_min(1e-4)).clamp(0, 1)
        w = torch.where(t1 > 1e8, torch.zeros_like(w), w)
        for n, x in parts.items():
            x0, x1 = gather_t(x, i0c), gather_t(x, i1)
            both = ok[n].gather(1, i0c) & ok[n].gather(1, i1)
            near = torch.where((w > 0.5)[(...,) + (None,) * (x.dim() - 2)], x1, x0)
            ww = w[(...,) + (None,) * (x.dim() - 2)]
            lerp = x0 + (x1 - x0) * ww
            out[n].append(torch.where(both[(...,) + (None,) * (x.dim() - 2)], lerp, near))
        ages.append(torch.full_like(tt, a))
        valids.append(v)
    age = torch.stack(ages, 2)
    valid = torch.stack(valids, 2)
    if start is not None:
        valid = valid & ((tt[..., None] - age) >= start[:, None, None] - 1e-4)
    valid[..., 0] = True  # the current frame always exists
    return {n: torch.stack(v, 2) for n, v in out.items()}, age, valid


class JointBatches(BatchesV3):
    """`sample(B, seconds)`: B sequences of `seconds` of target frames at one detector rate (10-30 fps)."""

    def __init__(self, split, device, seed=0, max_seconds=16.0, max_fps=30.0, hand_loss=None, realistic_hands=False, **kw):
        super().__init__(split, device, seed=seed, max_seconds=max_seconds, **kw)
        self.dense_n = int(math.floor(DENSE_S * max_fps + 1e-6)) + 1
        if hand_loss:  # pose-dependent hand dropout (`joint.losscal`)
            self.hands_obs.loss_model = json.load(open(hand_loss))
        self.hands_obs.realistic = realistic_hands  # drifting errors, true palm size (`joint.handcal`)
        # 2026-11-28 lag experiments (off by default):
        # - fb_late (p, max s): per sequence with probability p, the fed-back truth comes from up to `max` s further back
        #   than its stated age (the model's own output trails; teacher-forced feedback never did)
        # - roll: per sequence and side with this probability, forearm roll bursts added to the lowarm twist
        #   (training motions rarely roll fast: p99 308 deg/s; the owner's rolls ~400 deg/s)
        self.fb_late = (0.0, 0.0)
        self.roll = 0.0

    def roll_bursts(self, mp):
        """(B, N, P) MHR parameters at SRC_FPS -> with roll bursts on l/r_lowarm_twist: per event a ramp (stays) or a
        pulse (goes and returns), 35-115 deg over 0.25-0.8 s, ~0.6 events/s; clamped to the batch's own range."""
        B, N, _ = mp.shape
        dev = self.dev
        t = torch.arange(N, device=dev) / SRC_FPS
        dur = N / SRC_FPS
        E = int(math.ceil(0.6 * dur * 2)) + 1
        mp = mp.clone()
        for s in "lr":
            j = self.P[f"{s}_lowarm_twist"]
            x = mp[:, :, j]
            lo, hi = torch.quantile(x.flatten(), 0.005), torch.quantile(x.flatten(), 0.995)
            on = self._u(B, 1) < self.roll
            sig = torch.zeros(B, N, device=dev)
            for _ in range(E):
                act = (self._u(B, 1) < 0.6 * dur / E) & on
                t0 = self._u(B, 1, hi=dur)
                D = self._u(B, 1, lo=0.25, hi=0.8)
                A = self._u(B, 1, lo=0.6, hi=2.0) * torch.where(self._u(B, 1) < 0.5, -1.0, 1.0)
                u = ((t[None] - t0) / D).clamp(0, 1)
                ramp = 0.5 * (1 - torch.cos(math.pi * u))
                pulse = 0.5 * (1 - torch.cos(2 * math.pi * u))
                shape = torch.where(self._u(B, 1) < 0.5, ramp, pulse)
                sig = sig + torch.where(act, A * shape, torch.zeros_like(shape))
            mp[:, :, j] = torch.minimum(torch.maximum(x + sig, lo), hi)
        return mp

    @torch.no_grad()
    def sample(self, B, seconds, fps=None, drop_rate=0.03, p_start=0.1):
        dev = self.dev
        f = fps or self.rate()
        K = int(math.ceil(seconds * f)) + 1
        self.body.K = K
        mp, src = self.sources(B)
        if self.roll > 0:
            mp = self.roll_bursts(mp)
        fpsv = torch.full((B,), f, device=dev)
        amount = torch.where(self._u(B) < 0.3, self._u(B, lo=0.01, hi=0.04), torch.zeros(B, device=dev))
        shift = {}

        def push(X):
            sh = push_shift(X, amount)
            shift["v"] = sh
            X = X.clone()
            for i, s in enumerate("lr"):
                X[..., HAND_LM[s], :] += sh[:, :, i, None]
            return X

        sm = {k: (self._u(B, lo=v[0], hi=v[1]) if isinstance(v, (tuple, list)) else v) for k, v in self.smooth.items()}
        ob = self.body.observe(mp, fpsv, drop_rate=drop_rate, push=push, smooth=sm)
        tgt, R, t, fx = ob["tgt"], ob["R"], ob["t"], ob["fx"]
        Tv = int(ob["valid"].sum(1).max())
        valid_f = ob["valid"][:, :Tv]
        times = torch.where(valid_f, ob["times"][:, :Tv], torch.full_like(ob["times"][:, :Tv], math.inf))
        tz = torch.where(valid_f, ob["times"][:, :Tv], torch.zeros_like(times))
        idx = torch.round(tz * SRC_FPS).long().clamp(max=mp.shape[1] - 1)
        mpd = mp.gather(1, idx[..., None].expand(B, Tv, mp.shape[-1]))
        st = self.fk(mpd.reshape(B * Tv, -1)).reshape(B, Tv, -1, 8)
        hands = torch.stack([st[:, :, self.mp21[s], :3] for s in "lr"], 2) / 100.0
        hands = hands + shift["v"][:, :Tv, :, None]
        body_lm = self.body.lm(ob["states"][:, :Tv]) / 100.0
        self.hands_obs.dt = 1.0 / f
        obs, truth = self.hands_obs(hands, body_lm, self.gen, camera=(R, t, fx))
        self.last_hands = (obs, truth)  # diagnostics (`joint.handcal`)
        hf = torch.stack([hand_features(obs["img"][:, :, i], obs["canon"][:, :, i], obs["lost"][:, :, i], i == 1,
                                        obs["score"][:, :, i]) for i in range(2)], 2)  # (B, Tv, 2, HAND_DIM)
        Gt = quat_to_mat(st[:, :, self.head, 3:7])
        G_head_true = R[:, None] @ Gt @ self.rest_head.T
        hG, hc, hs, hseen = self.head_obs(G_head_true, st[:, :, self.head, :3] / 100.0, R, t, fx, valid_f)
        bs, bs_present = self.blendshapes(B, Tv)
        assert bs.shape[-1] == N_BLEND, bs.shape
        headf = head_features(hG, hc, hs, hseen, bs, bs_present)
        bodyf = ob["feats"][:, :Tv]

        tt = tz.gather(1, tgt)  # (B, K) target times
        start = None
        if p_start > 0:
            cut = self._u(B) < p_start
            lo = tz[:, 0]
            st_t = lo + (tt[:, 0] - lo) * self._u(B)
            start = torch.where(cut, st_t, torch.full_like(st_t, -1e9))
        parts = {"body": bodyf, "hands": hf, "head": headf}
        okp = {"body": bodyf[..., BODY_PRESENT] > 0.5, "hands": (hf[..., HAND_LOST] < 0.5).all(-1),
               "head": headf[..., HEAD_SEEN] > 0.5}
        hist, age, valid = history(times, tt, tgt, parts, okp, self.dense_n, start)

        # truth: targets, ahead (predicted poses), behind (feedback)
        pick = lambda x: x.gather(1, tgt.reshape(B, K, *([1] * (x.dim() - 2))).expand(B, K, *x.shape[2:]))
        true_fingers = torch.stack([pick(mpd)[..., self.fing[s]] for s in "lr"], 2)

        def truth_at(tq):
            sidx = torch.round(tq * SRC_FPS).long()
            ok = (sidx >= 0) & (sidx <= mp.shape[1] - 1)
            m = mp.gather(1, sidx.clamp(0, mp.shape[1] - 1)[..., None].expand(B, K, mp.shape[-1]))
            s_ = self.body.fk(m.reshape(B * K, -1)).reshape(B, K, -1, 8)
            rf, pf, of = self.body.targets(s_, R)
            rootf, upf = self.body.targets.root(s_, R, t)
            return {"rot": rf, "pos": pf, "off": of, "root": rootf, "up": upf, "valid": ok,
                    "fingers": torch.stack([m[..., self.fing[s]] for s in "lr"], 2)}

        future = {h: truth_at(tt + h) for h in HORIZONS}
        prev_t = torch.cat([tt[:, :1] - 1.0 / f, tt[:, :-1]], 1)
        fb_age = torch.stack([tt - prev_t] + [torch.full_like(tt, a) for a in FB_AGES[1:]], 2)  # (B, K, A)
        fb_truth = []
        late = torch.zeros(B, 1, device=dev)
        if self.fb_late[0] > 0:
            late = torch.where(self._u(B, 1) < self.fb_late[0], self._u(B, 1, hi=self.fb_late[1]), late)
        for i in range(fb_age.shape[2]):
            s = truth_at(tt - fb_age[..., i] - late)
            fb_truth.append({"G": globals_from_locals(s["rot"]), "fingers": s["fingers"][..., OUT_IDX], "root": s["root"],
                             "up": s["up"]})
        return {"x": {**hist, "age": age, "valid": valid}, "fb_truth": fb_truth, "fb_age": fb_age,
                "t": tt, "fps": f, "src": src, "push": amount, "R": R, "cam_t": t, "fx": fx, "mp": pick(mpd),
                "future": future,
                "target": {"rot": ob["rot"], "pos": ob["pos"], "off": ob["off"], "cof": ob["cof"],
                           "fingers": true_fingers, "root": ob["root"], "up": ob["up"],
                           "inside": truth["inside"].gather(1, tgt[..., None].expand(B, K, 2))}}
