"""Realistic errors of MediaPipe's pose hand points (MP33 17-22) for synthetic observations (joint model, owner
2026-11-25: "realistic pose marker errors are mostly trailing and twist"). Calibrated on the renders by
`joint.posecal` (`data/joint/calib/posehands.json`, key `degrade`):

- **twist**: on real footage the hand points' roll about the forearm barely follows the true twist (circular gain
  about 0); it sits at a per-sequence offset with slow drift. Here the hand points of each side are rotated about the
  forearm (elbow -> wrist, through the wrist) so their twist becomes gain x true + offset + AR(1) drift, the gain
  drawn per sequence; the true-twist part fades out as the elbow straightens (twist undefined there).
- **trailing**: real arm landmarks trail more than the synthetic ones; the arm's points (elbow, wrist, hand points) get
  an extra first-order lag (time constant drawn per sequence).
"""

import math

import torch

SIDES = ((11, 13, 15, (17, 19, 21)), (12, 14, 16, (18, 20, 22)))
ARM = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def _rotate(v, axis, ang):
    """Rodrigues: v (..., 3) about unit axis (..., 3) by ang (...,) rad."""
    c, s = ang.cos()[..., None], ang.sin()[..., None]
    return v * c + torch.cross(axis, v, dim=-1) * s + axis * (axis * v).sum(-1, keepdim=True) * (1 - c)


def degrade(X, times, valid, gen, p):
    """X (B, T, 33, 3) true landmarks (metres), times (B, T) s (padding: valid False), p: the `degrade` dict."""
    B, T = X.shape[:2]
    dev = X.device
    u = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(*s, generator=gen, device=dev)
    n = lambda *s: torch.randn(*s, generator=gen, device=dev)
    X = X.clone()
    tz = torch.where(valid, times, torch.zeros_like(times))
    dt = torch.diff(tz, dim=1, prepend=tz[:, :1]).clamp(0.0, 0.5)
    for k, (sh, el, wr, pts) in enumerate(SIDES):
        a = _unit(X[:, :, wr] - X[:, :, el])
        up = X[:, :, sh] - X[:, :, el]
        r = _unit(up - (up * a).sum(-1, keepdim=True) * a)
        nrm = torch.cross(X[:, :, pts[1]] - X[:, :, wr], X[:, :, pts[0]] - X[:, :, wr], dim=-1)
        nrm = nrm if k == 0 else -nrm
        nrm = _unit(nrm - (nrm * a).sum(-1, keepdim=True) * a)
        tw = torch.atan2((torch.cross(r, nrm, dim=-1) * a).sum(-1), (r * nrm).sum(-1))  # true twist (B, T) rad
        bend = torch.rad2deg(torch.acos((-_unit(up) * a).sum(-1).clamp(-1, 1)))
        bend = 180.0 - bend
        w = ((bend - 15.0) / 20.0).clamp(0, 1)
        g = u(*p["gain"], B)[:, None]
        off = math.radians(p["offset_sd_deg"]) * n(B)[:, None]
        # AR(1) drift, correlation rho per 0.1 s, stationary sd noise_sd_deg
        rho = p["rho_per_0.1s"] ** (dt / 0.1)
        sd = math.radians(p["noise_sd_deg"])
        e = torch.zeros(B, T, device=dev)
        e[:, 0] = sd * n(B)
        z = n(B, T)
        for i in range(1, T):
            e[:, i] = rho[:, i] * e[:, i - 1] + sd * (1 - rho[:, i] ** 2).clamp_min(0).sqrt() * z[:, i]
        delta = w * (g - 1) * tw + off + e  # rotate so the twist becomes g tw + off + e (fully off + e when straight)
        for q in pts:
            X[:, :, q] = X[:, :, wr] + _rotate(X[:, :, q] - X[:, :, wr], a, delta)
    # trailing: extra first-order lag on the arm's points
    tau = u(*p["tau_s"], B)[:, None]
    alpha = 1 - torch.exp(-dt / tau)
    Y = X[:, :, ARM].clone()
    for i in range(1, T):
        Y[:, i] = Y[:, i - 1] + alpha[:, i, None, None] * (X[:, i, ARM] - Y[:, i - 1])
    X[:, :, ARM] = Y
    return X
