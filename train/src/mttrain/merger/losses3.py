"""Merger v3 losses (plan `dev-notes/plans/m4-merger-v3.md`, owner 2026-11-24).

- Main term: positions (m) of the body joints (`skeleton.POS_JOINTS`: head, shoulders, elbows, wrists) and of points
  on each hand (`HAND_PTS`: index, middle, little knuckles; thumb, index, middle, ring, little tips), so twist, palm
  direction and fingers count in metres, like everything else. Hand points: the wrist's position plus its global
  rotation applied to the point's offset from the wrist in MHR's rest (hand FK of the finger parameters).
- Frequency split over each window (truth known past and future; the model stays causal): the position error e(t)
  is split by a Gaussian low-pass (cut-off `FC` Hz) into a slow band (lag, missed range) and a fast band; the fast
  band counts only as the output's fast motion beyond the truth's (jitter), as RMS over the window. Lever weights:
  slow (0.5 + lever), fast (0.5 + 1.5 (1 - lever)). No plain smoothness penalty.
- Onset handling: right after a true movement starts (speed rises past ONSET_HI from below ONSET_LO within the last
  0.2 s), the slow band is weighted down for ONSET_S: no causal model can know yet.
- Rotations: geodesic error of the globals (rad; legs lower), fingers: L1 (rad), root: L1 (m), up: chord; joint
  limits and contacts as `losses`. No learned uncertainty in any of them.
- Predicted sets: the same per-frame terms against the truth ahead (valid frames), weight W_PRED each.
- Confidences: Laplace NLL on the detached error per joint / hand / root.
"""

import math

import torch

from ..hands.skeleton import HandFK
from ..gpugen.fk import MhrFK
from ..hands.model import OUT_IDX
from ..losses import POS_IDX, contact_error, rotvec
from ..skeleton import LEG_IDX, OUT_JOINTS, UPPER_IDX, fk
from .batch import geodesic, locals_from_globals

HAND_PTS = (5, 9, 17, 4, 8, 12, 16, 20)
FC = 2.5  # Hz
ONSET_LO, ONSET_HI, ONSET_S = 0.08, 0.3, 0.1  # m/s, m/s, s
W = {"pos": 5.0, "rot": 1.0, "leg": 0.3, "fing": 1.0, "lim": 1.0, "con": 2.0, "root": 1.0, "up": 1.0,
     "conf": 0.1, "fast": 1.0}
W_PRED = 0.4
WRIST = {s: OUT_JOINTS.index(f"{s}_wrist") for s in "lr"}


class HandPoints(torch.nn.Module):
    """Finger parameters (..., 2, NF) -> offsets of HAND_PTS from the wrist (..., 2, len(HAND_PTS), 3), metres, MHR
    rest axes (the frame `skeleton.fk`'s rest-relative globals act on)."""

    def __init__(self, device):
        super().__init__()
        hfk = HandFK()
        self.n = len(hfk.pn)
        self.idx = {s: torch.tensor(hfk.idx[s], device=device) for s in "lr"}
        self.pts = {s: torch.tensor(hfk.mp21[s][list(HAND_PTS)], device=device) for s in "lr"}
        self.wrist = {s: int(hfk.mp21[s][0]) for s in "lr"}
        keep = sorted({int(j) for s in "lr" for j in list(hfk.mp21[s])})
        self.fk = MhrFK(hfk.ch, keep).to(device)
        self.out_idx = torch.tensor(OUT_IDX, device=device)

    def forward(self, fingers):
        lead = fingers.shape[:-2]
        full = torch.zeros(*lead, self.n, device=fingers.device, dtype=fingers.dtype)
        for i, s in enumerate("lr"):
            full[..., self.idx[s][self.out_idx]] = fingers[..., i, :]
        st = self.fk(full.reshape(-1, self.n)).reshape(*lead, -1, 8)
        return torch.stack([(st[..., self.pts[s], :3] - st[..., self.wrist[s]:self.wrist[s] + 1, :3]) / 100.0
                            for s in "lr"], -3)


def points(G, P, hp):
    """Globals (..., J, 3, 3), positions (..., J, 3), hand point offsets (..., 2, H, 3) -> body + hand points
    (..., len(POS_IDX) + 2 H, 3)."""
    hand = [P[..., WRIST[s], None, :] + (G[..., WRIST[s], None, :, :] @ hp[..., i, :, :, None])[..., 0]
            for i, s in enumerate("lr")]
    return torch.cat([P[..., POS_IDX, :]] + hand, -2)


def lowpass(x, fps, fc=FC):
    """Gaussian low-pass over dim 1 of x (B, T, ...), cut-off fc Hz at `fps`; edges reflected."""
    sig = fps / (2 * math.pi * fc)
    r = max(1, int(math.ceil(3 * sig)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sig) ** 2)
    k = k / k.sum()
    B, T = x.shape[:2]
    y = x.reshape(B, T, -1).transpose(1, 2).reshape(-1, 1, T)
    pad = min(r, T - 1)
    y = torch.nn.functional.pad(y, (pad, pad), mode="reflect") if pad > 0 else y
    if pad < r:
        y = torch.nn.functional.pad(y, (r - pad, r - pad), mode="replicate")
    y = torch.nn.functional.conv1d(y, k[None, None])
    return y.reshape(B, -1, T).transpose(1, 2).reshape(x.shape)


def onset_weight(Pt, fps, low=0.2):
    """True points (B, T, N, 3) -> slow-band weight (B, T, N): `low` within ONSET_S after a speed onset, else 1."""
    v = torch.zeros(Pt.shape[:-1], device=Pt.device)
    v[:, 1:] = (Pt[:, 1:] - Pt[:, :-1]).norm(dim=-1) * fps
    n_back = max(1, int(round(0.2 * fps)))
    n_after = max(1, int(round(ONSET_S * fps)))
    T = v.shape[1]
    slow_before = torch.stack([v.roll(k, 1) for k in range(1, n_back + 1)], 0).min(0).values
    onset = (v > ONSET_HI) & (slow_before < ONSET_LO)
    onset[:, :n_back] = False
    hit = onset.clone()
    for k in range(1, n_after + 1):
        hit[:, k:] |= onset[:, :T - k]
    return torch.where(hit, torch.full_like(v, low), torch.ones_like(v))


def set_losses(o, tg, hp_fn, box, valid=None):
    """Per-frame terms of one pose set o (dict of (B, T, ...)) against targets tg; valid (B, T) or None.
    Returns (dict of per-frame tensors (B, T), points, true points, globals)."""
    G, Gt = o["G"], None
    L = locals_from_globals(G)
    _, P = fk(L, tg["off"])
    Gt, Pt = fk(tg["rot"], tg["off"])
    tf = tg["fingers"][..., OUT_IDX]
    X = points(G, P, hp_fn(o["fingers"]))
    Xt = points(Gt, Pt, hp_fn(tf))
    ang = geodesic(G, Gt)  # (B, T, J) rad
    t = {"rot": ang[..., UPPER_IDX].mean(-1), "leg": ang[..., LEG_IDX].mean(-1),
         "fing": torch.abs(o["fingers"] - tf).mean((-1, -2)),
         "root": torch.abs(o["root"] - tg["root"]).sum(-1), "up": (o["up"] - tg["up"]).norm(dim=-1)}
    rv = rotvec(L)
    t["lim"] = (torch.relu(rv - box[1][:rv.shape[-2]]) + torch.relu(box[0][:rv.shape[-2]] - rv)).sum(-1).mean(-1)
    # confidences on the detached error: joints (rad), fingers per hand, root (m)
    err = torch.cat([ang.detach(), torch.abs(o["fingers"] - tf).mean(-1).detach(),
                     torch.abs(o["root"] - tg["root"]).sum(-1, keepdim=True).detach()], -1)
    t["conf"] = (torch.exp(-o["conf"]) * err + o["conf"]).mean(-1)
    if valid is not None:
        t = {k: v * valid for k, v in t.items()}
    return t, X, Xt, G, Gt, P, Pt


def window_loss(outs, tg, fut, fps, lever, hp_fn, box, cof=None):
    """outs: list over SETS of dicts with (B, T, ...) tensors for T stepped frames; tg: targets over the same frames;
    fut: {horizon: targets + valid}; lever (B,). Returns (loss, parts)."""
    from .model3 import SETS
    lv = lever[:, None]
    parts, total = {}, 0.0
    t, X, Xt, G, Gt, P, Pt = set_losses(outs[0], tg, hp_fn, box)
    e = X - Xt  # (B, T, N, 3)
    slow = lowpass(e, fps)
    ow = onset_weight(Xt, fps)
    l_slow = ((slow.norm(dim=-1) * ow).mean((-1, -2)) * (0.5 + lever)).mean()
    hp = lambda x: x - lowpass(x, fps)
    rms = lambda x: x.norm(dim=-1).pow(2).mean(1).sqrt()  # (B, N)
    excess = torch.relu(rms(hp(X)) - rms(hp(Xt))).mean(-1)
    l_fast = (excess * (0.5 + 1.5 * (1 - lever))).mean()
    total = W["pos"] * (l_slow + W["fast"] * l_fast)
    parts.update(slow=l_slow.item(), fast=l_fast.item(), pos_cm=(e.norm(dim=-1).mean() * 100).item())
    for k in ("rot", "leg", "fing", "lim", "root", "up", "conf"):
        v = t[k].mean()
        total = total + W[k] * v
        parts[k] = v.item()
    if cof is not None:
        ce, cd = contact_error(G, P, Gt, Pt, cof)
        cw = torch.exp(-(cd / 0.15) ** 2)
        l_con = (cw * ce).sum() / cw.sum().clamp_min(1.0)
        total = total + W["con"] * l_con
        parts["con"] = l_con.item()
    for s, h in enumerate(SETS[1:], 1):
        f = fut[h]
        v = f["valid"].float()
        tp, Xp, Xpt, *_ = set_losses(outs[s], f, hp_fn, box, v)
        n = v.sum().clamp_min(1.0)
        lp = (Xp - Xpt).norm(dim=-1).mean(-1)
        l = W["pos"] * (lp * v).sum() / n
        for k in ("rot", "leg", "fing", "lim", "root", "up", "conf"):
            l = l + W[k] * tp[k].sum() / n
        total = total + W_PRED * l
        parts[f"pred{int(h * 1000)}_cm"] = ((lp * v).sum() / n * 100).item()
    return total, parts
