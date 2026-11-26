"""Joint model losses (plan `dev-notes/plans/m5-joint-model.md`): merger v3's window loss (`merger.losses3`:
position-led with hand points, frequency split by lever, onset handling, plain rotation / finger / root terms, limits,
contacts, predicted sets, confidences on the detached error), plus

- **screen space** (owner, 2026-11-24: contacts fail visibly even in 2D): every body and hand point in the camera
  frame (root + root-relative position), projected; the image-plane error is scaled back to metres at the true
  point's depth (z / fx), so it weighs like the 3D position term;
- **between the hands in screen space**: the projected vector from each left-hand point to each right-hand point
  against the truth's, weighted up as the true points get close (Gaussian, `PAIR_M`);
- **hand auxiliary** (keeps finger detail flowing through the trunk while the part encoders are frozen): the hand
  tokens' own fingers and wrist rotation against the truth.
"""

import torch

from ..hands.model import OUT_IDX
from ..merger.batch import geodesic
from ..merger.losses3 import WRIST, lowpass, points, set_losses, window_loss
from ..losses import POS_IDX

W_SCR, W_PAIR, W_AUX = 5.0, 5.0, 0.5
# fingertips relative to their own wrist (owner 2026-11-25: hand errors drown in the arm/root position errors, and
# depth is the uncertain part): on screen (the vectors placed on the true wrist, metres at the true depth) and in 3D;
# a 180 deg hand flip adds about as much again as the rest of the loss
W_REL2D, W_REL3D = 25.0, 10.0
# anti-jitter (owner 2026-11-25, final run: wiggle 4-6x the truth's; the fast band was ~1% of the loss): the output's
# high-frequency motion beyond the truth's, on all points (m) and on the fingertip-relative vectors (hand orientation
# jitter), weighted by the lever like the frequency split (lever 0: calm)
W_FAST_X, W_FAST_REL = 80.0, 60.0
TIPS = [3, 4, 5, 6, 7]  # HAND_PTS indices of the five fingertips
PAIR_M = 0.12  # m: pairs of hand points closer than this (true, 3D) count fully
N_BODY = len(POS_IDX)


def cam_points(X, root):
    """Root-relative points (..., N, 3) + root (..., 3) -> camera frame."""
    return X + root[..., None, :]


def project(C, fx):
    """Camera-frame points (B, T, N, 3), fx (B,) -> image-plane coordinates in image widths (B, T, N, 2)."""
    z = C[..., 2:3].clamp_min(0.05)
    return fx[:, None, None, None] * C[..., :2] / z


def screen_terms(o, tg, hp_fn, fx, box):
    """Pose set o and targets tg (dicts of (B, T, ...)) -> (screen error (B, T), pair error (B, T), metres)."""
    _, X, Xt, *_ = set_losses(o, tg, hp_fn, box)
    C, Ct = cam_points(X, o["root"]), cam_points(Xt, tg["root"])
    u, ut = project(C, fx), project(Ct, fx)
    to_m = Ct[..., 2:3].clamp_min(0.05) / fx[:, None, None, None]
    scr = ((u - ut) * to_m).norm(dim=-1).mean(-1)
    H = (X.shape[-2] - N_BODY) // 2
    l, r = slice(N_BODY, N_BODY + H), slice(N_BODY + H, N_BODY + 2 * H)
    d, dt = u[..., l, None, :] - u[..., None, r, :], ut[..., l, None, :] - ut[..., None, r, :]
    m = 0.5 * (to_m[..., l, None, :] + to_m[..., None, r, :])
    w = torch.exp(-((Ct[..., l, None, :] - Ct[..., None, r, :]).norm(dim=-1) / PAIR_M) ** 2)
    pair = (((d - dt) * m).norm(dim=-1) * w).sum((-1, -2)) / w.sum((-1, -2)).clamp_min(1e-3)
    rel2, rel3 = rel_tips(X, o["root"], Xt, tg["root"], fx)
    return scr, pair, w.sum((-1, -2)), rel2, rel3, X, Xt


def fast_excess(X, Xt, fps):
    """(B, T, N, 3) -> (B,): RMS over time of the output's high-pass beyond the truth's, mean over points."""
    hp = lambda x: x - lowpass(x, fps)
    rms = lambda x: (x.pow(2).sum(-1).mean(1) + 1e-10).sqrt()  # epsilon: sqrt(0) has an infinite gradient (a nearly
    # constant output early in training gave NaN gradients with a finite loss, pilot fb 2026-11-26)
    return torch.relu(rms(hp(X)) - rms(hp(Xt))).mean(-1)


def tip_vectors(X):
    H = (X.shape[-2] - N_BODY) // 2
    return torch.cat([X[..., [N_BODY + s * H + k for k in TIPS], :] - X[..., wi:wi + 1, :]
                      for s, wi in ((0, N_BODY - 2), (1, N_BODY - 1))], -2)


def rel_tips(X, root, Xt, roott, fx):
    """Points from `points` (output, truth; root-relative) -> fingertip-minus-wrist error per frame (B, T): on screen
    (both vectors placed on the true wrist, metres at its depth) and in 3D."""
    H = (X.shape[-2] - N_BODY) // 2
    e2, e3 = [], []
    for s, wi in ((0, N_BODY - 2), (1, N_BODY - 1)):  # l_wrist, r_wrist are the last two POS_JOINTS
        tips = [N_BODY + s * H + k for k in TIPS]
        r, rt = X[..., tips, :] - X[..., wi:wi + 1, :], Xt[..., tips, :] - Xt[..., wi:wi + 1, :]
        w = Xt[..., wi:wi + 1, :] + roott[..., None, :]  # true wrist, camera frame
        u, ut = project(w + r, fx), project(w + rt, fx)
        to_m = w[..., 2:3].clamp_min(0.05) / fx[:, None, None, None]
        e2.append(((u - ut) * to_m).norm(dim=-1).mean(-1))
        e3.append((r - rt).norm(dim=-1).mean(-1))
    return 0.5 * (e2[0] + e2[1]), 0.5 * (e3[0] + e3[1])


def aux_loss(aux, tg):
    """Auxiliary hand outputs {fingers (B, T, 2, NF), wrist (B, T, 2, 3, 3)} vs targets."""
    from ..skeleton import fk
    Gt, _ = fk(tg["rot"], tg["off"])
    wt = torch.stack([Gt[..., WRIST[s], :, :] for s in "lr"], -3)
    f = torch.abs(aux["fingers"] - tg["fingers"][..., OUT_IDX]).mean(-1)
    return (f + geodesic(aux["wrist"], wt)).mean()


def joint_loss(outs, tg, fut, fps, lever, hp_fn, box, fx, cof=None, aux=None, fast=(0.0, 0.0)):
    """outs: list over SETS of dicts of (B, T, ...) over T consecutive target frames. fast: weights of the extra
    anti-jitter terms (points, fingertip vectors); (W_FAST_X, W_FAST_REL) in the final run. Returns (loss, parts)."""
    total, parts = window_loss(outs, tg, fut, fps, lever, hp_fn, box, cof)
    scr, pair, wsum, rel2, rel3, X, Xt = screen_terms(outs[0], tg, hp_fn, fx, box)
    if (fast[0] or fast[1]) and X.shape[1] >= 5:
        calm = 0.5 + 1.5 * (1 - lever)
        fx_ = fast_excess(X, Xt, fps)
        fr_ = fast_excess(tip_vectors(X), tip_vectors(Xt), fps)
        total = total + fast[0] * (fx_ * calm).mean() + fast[1] * (fr_ * calm).mean()
        parts.update(fast_x_mm=fx_.mean().item() * 1000, fast_rel_mm=fr_.mean().item() * 1000)
    l_scr = scr.mean()
    near = (wsum > 0.5).float()
    l_pair = (pair * near).sum() / near.sum().clamp_min(1.0)
    l_rel2, l_rel3 = rel2.mean(), rel3.mean()
    total = total + W_SCR * l_scr + W_PAIR * l_pair + W_REL2D * l_rel2 + W_REL3D * l_rel3
    parts.update(scr_cm=l_scr.item() * 100, pair_cm=l_pair.item() * 100, near=near.mean().item(),
                 rel2d_cm=l_rel2.item() * 100, rel3d_cm=l_rel3.item() * 100)
    if aux is not None:
        la = aux_loss(aux, tg)
        total = total + W_AUX * la
        parts["aux"] = la.item()
    return total, parts


def fingertip_screen(G, P, root, fingers, Gt, Pt, roott, fingt, fx, hp_fn):
    """Evaluation: fingertip screen-space error (metres at the true depth) per frame (B, T, 2 hands), and the
    error of the vectors between the hands' fingertips (B, T). Fingertips are HAND_PTS 3..7 (thumb..little tips)."""
    X = points(G, P, hp_fn(fingers))
    Xt = points(Gt, Pt, hp_fn(fingt))
    H = (X.shape[-2] - N_BODY) // 2
    tips = [N_BODY + s * H + k for s in range(2) for k in range(3, 8)]
    C, Ct = cam_points(X, root)[..., tips, :], cam_points(Xt, roott)[..., tips, :]
    u, ut = project(C, fx), project(Ct, fx)
    to_m = Ct[..., 2:3].clamp_min(0.05) / fx[:, None, None, None]
    e = ((u - ut) * to_m).norm(dim=-1)  # (B, T, 10)
    per_hand = torch.stack([e[..., :5].mean(-1), e[..., 5:].mean(-1)], -1)
    d, dt = u[..., :5, None, :] - u[..., None, 5:, :], ut[..., :5, None, :] - ut[..., None, 5:, :]
    m = 0.5 * (to_m[..., :5, None, :] + to_m[..., None, 5:, :])
    between = ((d - dt) * m).norm(dim=-1).mean((-1, -2))
    return per_hand, between
