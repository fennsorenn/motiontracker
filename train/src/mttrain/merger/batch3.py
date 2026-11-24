"""Training batches for merger v3 (plan `dev-notes/plans/m4-merger-v3.md`): as `batch.MergerBatches` with the v2
calibration (realistic part errors), plus
- mixed detector rates: one rate per batch (10-30 fps; live runs at 15-20 fps), all histories picked by age (the hand
  model's 10 Hz window, the merger's `model.OFFSETS` at 0.1 s steps), as the runtime does (`mtcore.merged`);
- long stretches: `seconds` of stepped frames after the merger's 0.8 s history (stage 3: 10-18 s; the sources hold
  20 s);
- the truth at +50 and +100 ms after every target frame (the predicted poses), with a valid mask at the crop's end;
- the target frames' times.
"""

import math

import torch

from ..hands.model2 import HISTORY, scenes
from ..model import pad_joints
from ..gpugen.geom import quat_to_mat
from .batch import FPS, HAND_LM, MERGER, SRC_FPS, MergerBatches, combine, push_shift, unmirror_frame
from .model import OFFSETS

HIST_S = OFFSETS[-1] * 0.1  # the merger's oldest history age (s)
HORIZONS = (0.05, 0.1)  # predicted poses (s ahead)
RATES = ((10.0, 0.3), (15.0, 0.2), (20.0, 0.3), (30.0, 0.2))  # detector rate and its share
# p3's finger error is larger on renders than in these batches (2026-11-24: median 7.6 vs 4.9 deg): the missing part
# as slowly varying noise per finger parameter (sd, deg; time constant FINGER_TAU s)
FINGER_EXTRA_DEG, FINGER_TAU = 6.5, 0.3  # 7.5 gave 8.0 vs 7.6 deg


def by_age(times, tq, ages, tol=0.02):
    """times (B, T) sorted (+inf padding), query times tq (B, K), ages (A,) s -> frame indices (B, K, A) of the newest
    frame at most age - tol old (the runtime's `pick_history`), clamped to the first frame."""
    want = tq[..., None] - ages + tol
    idx = torch.searchsorted(times.contiguous(), want.reshape(len(times), -1).contiguous(), right=True) - 1
    return idx.reshape(want.shape).clamp_min(0)


class BatchesV3(MergerBatches):
    def __init__(self, split, device, seed=0, max_seconds=18.0, v2calib=MERGER / "calib" / "v2-m1-v14.json",
                 finger_extra_deg=FINGER_EXTRA_DEG, **kw):
        self.max_seconds = max_seconds
        self.finger_extra = math.radians(finger_extra_deg)
        k0 = int(math.ceil((HIST_S + max_seconds + HORIZONS[-1]) * FPS)) + 2
        super().__init__(split, device, seed=seed, v2calib=v2calib, k=k0, min_fps=FPS, max_fps=30.0, **kw)

    def rate(self):
        u, c = float(self._u(1)), 0.0
        for f, w in RATES:
            c += w
            if u < c:
                return f
        return RATES[-1][0]

    def sample(self, B, seconds, fps=None, jitter_deg=0.0, gap=True):
        """B sequences with `seconds` of stepped frames after HIST_S of history at one detector rate (random from
        RATES unless given). Returns the merger batch (`MergerBatches.sample`'s keys) over K target frames, plus
        `t` (B, K) target times (s), `fps`, `first` (the first stepped frame: HIST_S of history before it) and
        `future` {horizon: target dict + `valid` (B, K)}, and for checks `mp` (B, K, P) the true MHR parameters at
        the target frames and `R` (B, 3, 3) the camera (world -> camera)."""
        dev = self.dev
        f = fps or self.rate()
        K = int(math.ceil((HIST_S + seconds) * f)) + 1
        assert (HIST_S + seconds) <= self.max_seconds + HIST_S + 1e-6
        self.body.K = K
        mp, src = self.sources(B)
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
        # the body generator ends its crop at `dur` = OFFSETS + K / fps + 0.6: room for the +100 ms truth
        ob = self.body.observe(mp, fpsv, drop_rate=0.0, push=push, smooth=sm)
        tgt, R, t, fx = ob["tgt"], ob["R"], ob["t"], ob["fx"]
        Tv = int(ob["valid"].sum(1).max())
        times = torch.where(ob["valid"], ob["times"], torch.full_like(ob["times"], math.inf))
        tz = torch.where(ob["valid"], ob["times"], torch.zeros_like(ob["times"]))[:, :Tv]
        idx = torch.round(tz * SRC_FPS).long().clamp(max=mp.shape[1] - 1)
        mpd = mp.gather(1, idx[..., None].expand(B, Tv, mp.shape[-1]))
        st = self.fk(mpd.reshape(B * Tv, -1)).reshape(B, Tv, -1, 8)
        hands = torch.stack([st[:, :, self.mp21[s], :3] for s in "lr"], 2) / 100.0
        hands = hands + shift["v"][:, :Tv, :, None]
        body_lm = self.body.lm(ob["states"][:, :Tv]) / 100.0
        obs, truth = self.hands_obs(hands, body_lm, self.gen, camera=(R, t, fx))

        m1_out = self.m1(ob["x"])
        rot, log_s = pad_joints(*m1_out[:2])
        body = {"rot": rot, "log_s": log_s}
        if len(m1_out) > 2:
            root, up = m1_out[2]["root"], m1_out[2]["up"]
            if gap:
                root, up = self.degrade_root(root, up)
            body.update(root=root, root_log_s=m1_out[2]["root_log_s"], up=up)
        if gap:
            rot = self.degrade_v2(rot, ob["rot"], ob["off"])
        rot = self.jitter(rot, jitter_deg)
        # hand model: its HISTORY window at 10 Hz by age, ending at each target frame (newest first)
        tt = tz.gather(1, tgt)  # (B, K) target times
        win = by_age(times[:, :Tv], tt, torch.arange(HISTORY, device=dev) / FPS)  # (B, K, H)
        g = lambda x: x.gather(1, win.reshape(B, -1).reshape(B, K * HISTORY, *([1] * (x.dim() - 2))).expand(
            B, K * HISTORY, *x.shape[2:])).reshape(B * K, HISTORY, *x.shape[2:]) if x.dim() > 2 else \
            x.gather(1, win.reshape(B, -1)).reshape(B * K, HISTORY)
        own, other = scenes(g(obs["img"]), g(obs["canon"]), g(obs["lost"]), g(obs["score"]))
        out = self.p3(own, other)
        BK = B * K
        hand = {}
        a = math.exp(-1.0 / (f * FINGER_TAU))
        for i, s in enumerate("lr"):
            sl = slice(i * BK, (i + 1) * BK)
            fn = self._n(B, K, out["fingers"].shape[-1]) * math.sqrt(1 - a * a)
            fn[:, 0] = fn[:, 0] / math.sqrt(1 - a * a)
            for k in range(1, K):
                fn[:, k] = a * fn[:, k - 1] + fn[:, k]
            out_f = out["fingers"][sl].reshape(B, K, -1) + self.finger_extra * fn
            F = out["rot"][sl] if s == "l" else unmirror_frame(out["rot"][sl])
            hand[s] = {"G": self.jitter((F.transpose(-1, -2) @ self.F_rest[s]).reshape(B, K, 3, 3), jitter_deg),
                       "rot_log_s": out["rot_log_s"][sl].reshape(B, K),
                       "fingers": out_f,
                       "fingers_log_s": out["fingers_log_s"][sl].reshape(B, K, -1),
                       "pos": out["pos"][sl].reshape(B, K, 2), "log_size": out["log_size"][sl].reshape(B, K),
                       "lost": obs["lost"][:, :, i].gather(1, tgt), "score": obs["score"][:, :, i].gather(1, tgt)}
        Gt = quat_to_mat(st[:, :, self.head, 3:7])
        G_head_true = R[:, None] @ Gt @ self.rest_head.T
        hG, hc, hs, hseen = self.head_obs(G_head_true, st[:, :, self.head, :3] / 100.0, R, t, fx, ob["valid"][:, :Tv])
        pick = lambda x: x.gather(1, tgt.reshape(B, K, *([1] * (x.dim() - 2))).expand(B, K, *x.shape[2:]))
        head = {"G": self.jitter(pick(hG), jitter_deg), "centre": pick(hc), "log_scale": pick(hs), "seen": pick(hseen)}
        bs, bs_present = self.blendshapes(B, K)
        base = combine(rot, {s: hand[s]["G"] for s in "lr"}, {s: hand[s]["rot_log_s"] for s in "lr"},
                       head["G"], head["seen"].float() * 0.8)
        true_fingers = torch.stack([pick(mpd)[..., self.fing[s]] for s in "lr"], 2)
        body["rot"] = rot
        # the truth ahead of every target frame
        future = {}
        for h in HORIZONS:
            sidx = torch.round((tt + h) * SRC_FPS).long()
            valid = sidx <= mp.shape[1] - 1
            mpf = mp.gather(1, sidx.clamp(max=mp.shape[1] - 1)[..., None].expand(B, K, mp.shape[-1]))
            stf = self.body.fk(mpf.reshape(B * K, -1)).reshape(B, K, -1, 8)
            rf, pf, of = self.body.targets(stf, R)
            rootf, upf = self.body.targets.root(stf, R, t)
            future[h] = {"rot": rf, "pos": pf, "off": of, "root": rootf, "up": upf, "valid": valid,
                         "fingers": torch.stack([mpf[..., self.fing[s]] for s in "lr"], 2)}
        first = int((tt[:, :] < tt[:, :1] + HIST_S - 1e-3).sum(1).max())
        return {"body": body, "hand": hand, "head": head, "push": amount,
                "blend": {"values": bs, "present": bs_present}, "base": base, "src": src,
                "t": tt, "fps": f, "first": first, "future": future, "mp": pick(mpd), "R": R,
                "target": {"rot": ob["rot"], "pos": ob["pos"], "off": ob["off"], "cof": ob["cof"], "fingers": true_fingers,
                           "root": ob["root"], "up": ob["up"], "seated": torch.ones(B, device=dev),
                           "inside": truth["inside"].gather(1, tgt[..., None].expand(B, K, 2))}}
