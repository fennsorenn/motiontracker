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
from ..merger.batch import geodesic, locals_from_globals
from ..merger.losses3 import WRIST, lowpass, points, set_losses, window_loss
from ..losses import POS_IDX
from ..skeleton import OUT_JOINTS

W_SCR, W_PAIR, W_AUX = 5.0, 5.0, 0.5
# fingertips relative to their own wrist (owner 2026-11-25: hand errors drown in the arm/root position errors, and
# depth is the uncertain part): on screen (the vectors placed on the true wrist, metres at the true depth) and in 3D;
# a 180 deg hand flip adds about as much again as the rest of the loss
W_REL2D, W_REL3D = 25.0, 10.0
# anti-jitter (owner 2026-11-25, final run: wiggle 4-6x the truth's; the fast band was ~1% of the loss): the output's
# high-frequency motion beyond the truth's, on all points (m) and on the fingertip-relative vectors (hand orientation
# jitter), weighted by the lever like the frequency split (lever 0: calm)
W_FAST_X, W_FAST_REL = 80.0, 60.0
# next run (owner 2026-11-26, plan "Next run: loss changes"; fz1 drifted the whole body +-10-15% in depth and narrowed
# the shoulders to lower the screen-space terms; weights checked in the pilot):
# - body depth held strictly: depth movement of the root and torso chain beyond the truth's, over several lags,
#   relative to the distance (the training truth almost never moves in depth); plus the per-frame root depth error
# - arms: no new depth term (their screen-space position matters more)
# - shoulder joints anchored: their position relative to the chest in 3D
# - camera tilt: extra weight on the up direction (fz1 followed only 0.46 of the true tilt)
# - frame-level zigzag beyond the truth's (what the wiggle metric sees), at every lever setting; the 2.5 Hz anti-jitter
#   band only toward the calm end of the lever (lever 0 = calm, 1 = responsive)
NEXT = {"depth_move": 20.0, "root_z": 5.0, "shoulder": 10.0, "up": 2.0, "zigzag": 40.0}
DEPTH_LAGS = (0.1, 0.5, 1.4)  # s
TIPS = [3, 4, 5, 6, 7]  # HAND_PTS indices of the five fingertips
PAIR_M = 0.12  # m: pairs of hand points closer than this (true, 3D) count fully
N_BODY = len(POS_IDX)
_J = {n: i for i, n in enumerate(OUT_JOINTS)}
TORSO = [_J[n] for n in ("root", "c_spine0", "c_spine1", "c_spine2", "c_spine3", "c_neck", "c_head", "l_uparm", "r_uparm")]
SHOULDERS, CHEST = [_J["l_uparm"], _J["r_uparm"]], _J["c_spine3"]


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


def zigzag_excess(X, Xt):
    """(B, T, N, 3) -> (B,): RMS over time of each frame's deviation from the midpoint of its neighbours (the top band:
    frame-to-frame zigzag), the output's beyond the truth's, mean over points."""
    zz = lambda x: x[:, 1:-1] - 0.5 * (x[:, :-2] + x[:, 2:])
    rms = lambda x: (x.pow(2).sum(-1).mean(1) + 1e-10).sqrt()
    return torch.relu(rms(zz(X)) - rms(zz(Xt))).mean(-1)


def body_depth_terms(o, tg, fps):
    """Body depth and shoulders of pose set o: (depth movement beyond the truth's, relative; root depth error,
    relative; shoulder joints relative to the chest, m), each a scalar."""
    from ..skeleton import fk
    _, P = fk(locals_from_globals(o["G"]), tg["off"])
    _, Pt = fk(tg["rot"], tg["off"])
    z = o["root"][..., None, 2] + P[..., TORSO, 2]
    zt = tg["root"][..., None, 2] + Pt[..., TORSO, 2]
    zref = zt.mean((1, 2), keepdim=True).clamp_min(0.2)
    T = z.shape[1]
    move = []
    for lag in DEPTH_LAGS:
        k = min(max(1, int(round(lag * fps))), T - 1)
        if k < 1:
            continue
        d = (z[:, k:] - z[:, :-k]) - (zt[:, k:] - zt[:, :-k])
        move.append((d.abs() / zref).mean())
    l_move = torch.stack(move).mean() if move else z.sum() * 0
    l_rootz = (torch.abs(o["root"][..., 2] - tg["root"][..., 2]) / tg["root"][..., 2].clamp_min(0.2)).mean()
    sh, sht = P[..., SHOULDERS, :] - P[..., CHEST:CHEST + 1, :], Pt[..., SHOULDERS, :] - Pt[..., CHEST:CHEST + 1, :]
    l_sh = (sh - sht).norm(dim=-1).mean()
    return l_move, l_rootz, l_sh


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


def wrist_velocity(G, Gt, fps, seen):
    """Output and true global rotations (B, T, NJ, 3, 3), hand seen (B, T, 2) -> mean error of the wrists' angular
    velocity (rad per 0.1 s; frames with the hand seen at both ends). Small-angle vector (vee of the antisymmetric
    part: smooth gradients near zero motion). 2026-11-28: the lag costs little in the position terms (a roll moves the
    hand points by centimetres) -- this makes trailing a moving wrist cost on every moving frame."""
    def omega(R):
        D = R[:, 1:] @ R[:, :-1].transpose(-1, -2)
        return 0.5 * torch.stack([D[..., 2, 1] - D[..., 1, 2], D[..., 0, 2] - D[..., 2, 0], D[..., 1, 0] - D[..., 0, 1]], -1) * fps
    ls = []
    for k, s in enumerate("lr"):
        j = WRIST[s]
        m = (seen[:, 1:, k] & seen[:, :-1, k]).float()
        e = (omega(G[:, :, j]) - omega(Gt[:, :, j])).norm(dim=-1) * 0.1
        ls.append((e * m).sum() / m.sum().clamp_min(1.0))
    return 0.5 * (ls[0] + ls[1])


def wrist_slow(G, Gt, fps, seen):
    """Output and true global rotations (B, T, NJ, 3, 3), hand seen (B, T, 2) -> the slow band (Gaussian low-pass,
    merger.losses3.FC) of the wrists' rotation error (matrix difference, Frobenius ~ 1.41 x angle), mean over frames
    with the hand seen. 2026-11-28: the per-frame velocity term (wrist_velocity) penalised the output's own jitter far
    more than its lag and made the lag worse (e2: 122/203 ms); a trailing wrist is a slow error, jitter is not."""
    ls = []
    for k, s in enumerate("lr"):
        j = WRIST[s]
        e = lowpass((G[:, :, j] - Gt[:, :, j]).flatten(-2), fps).norm(dim=-1)
        m = seen[..., k].float()
        ls.append((e * m).sum() / m.sum().clamp_min(1.0))
    return 0.5 * (ls[0] + ls[1])


def lost_wrist_zigzag(G, Gt, seen):
    """Output and true global rotations (B, T, NJ, 3, 3), hand seen (B, T, 2) -> the wrists' frame-level rotation zigzag
    (Frobenius norm of R_t minus the mean of its neighbours) beyond the truth's, RMS over the frames with the hand
    lost (and its neighbours lost), mean over hands. 2026-11-28: stage 2 (own feedback) removes the hand lag but the
    wrist wobbles while the hand is lost (2x nz2b); this holds it at every lever setting."""
    ls = []
    for k, s in enumerate("lr"):
        j = WRIST[s]
        zz = lambda R: (R[:, 1:-1] - 0.5 * (R[:, :-2] + R[:, 2:])).pow(2).sum((-1, -2))
        lost = (~seen[:, 1:-1, k] & ~seen[:, :-2, k] & ~seen[:, 2:, k]).float()
        n = lost.sum(1).clamp_min(1.0)
        a = ((zz(G[:, :, j]) * lost).sum(1) / n + 1e-10).sqrt()
        b = ((zz(Gt[:, :, j]) * lost).sum(1) / n + 1e-10).sqrt()
        ls.append((torch.relu(a - b) * (lost.sum(1) > 0).float()).mean())
    return 0.5 * (ls[0] + ls[1])


def joint_loss(outs, tg, fut, fps, lever, hp_fn, box, fx, cof=None, aux=None, fast=(0.0, 0.0), nxt=None,
               lever_smooth=False, hand_seen=None):
    """outs: list over SETS of dicts of (B, T, ...) over T consecutive target frames. fast: weights of the extra
    anti-jitter terms (points, fingertip vectors); (W_FAST_X, W_FAST_REL) in the final run. nxt: weights of the next
    run's terms (`NEXT`'s keys; None or missing = off). lever_smooth: the anti-jitter terms only toward the calm end
    (weight (1 - lever)^2) instead of 0.5 + 1.5 (1 - lever). Returns (loss, parts)."""
    nxt = nxt or {}
    total, parts = window_loss(outs, tg, fut, fps, lever, hp_fn, box, cof)
    scr, pair, wsum, rel2, rel3, X, Xt = screen_terms(outs[0], tg, hp_fn, fx, box)
    calm = (1 - lever) ** 2 if lever_smooth else 0.5 + 1.5 * (1 - lever)
    if (fast[0] or fast[1]) and X.shape[1] >= 5:
        fx_ = fast_excess(X, Xt, fps)
        fr_ = fast_excess(tip_vectors(X), tip_vectors(Xt), fps)
        total = total + fast[0] * (fx_ * calm).mean() + fast[1] * (fr_ * calm).mean()
        parts.update(fast_x_mm=fx_.mean().item() * 1000, fast_rel_mm=fr_.mean().item() * 1000)
    if nxt.get("zigzag") and X.shape[1] >= 3:
        zx = zigzag_excess(X, Xt) + zigzag_excess(tip_vectors(X), tip_vectors(Xt))
        total = total + nxt["zigzag"] * (zx * (0.25 + 0.75 * (1 - lever))).mean()
        parts["zigzag_mm"] = zx.mean().item() * 1000
    if nxt.get("depth_move") or nxt.get("root_z") or nxt.get("shoulder"):
        l_move, l_rootz, l_sh = body_depth_terms(outs[0], tg, fps)
        total = total + nxt.get("depth_move", 0.0) * l_move + nxt.get("root_z", 0.0) * l_rootz + nxt.get("shoulder", 0.0) * l_sh
        parts.update(depth_move_pct=l_move.item() * 100, root_z_pct=l_rootz.item() * 100, shoulder_cm=l_sh.item() * 100)
    if nxt.get("wrist_vel") and hand_seen is not None and X.shape[1] >= 2:
        from ..skeleton import fk
        Gt, _ = fk(tg["rot"], tg["off"])
        l_wv = wrist_velocity(outs[0]["G"], Gt, fps, hand_seen)
        total = total + nxt["wrist_vel"] * l_wv
        parts["wrist_vel"] = l_wv.item()
    if nxt.get("wrist_slow") and hand_seen is not None and X.shape[1] >= 3:
        from ..skeleton import fk
        Gt, _ = fk(tg["rot"], tg["off"])
        l_ws = wrist_slow(outs[0]["G"], Gt, fps, hand_seen)
        total = total + nxt["wrist_slow"] * l_ws
        parts["wrist_slow"] = l_ws.item()
    if nxt.get("lost_zz") and hand_seen is not None and X.shape[1] >= 3:
        from ..skeleton import fk
        Gt, _ = fk(tg["rot"], tg["off"])
        l_lz = lost_wrist_zigzag(outs[0]["G"], Gt, hand_seen)
        total = total + nxt["lost_zz"] * l_lz
        parts["lost_zz"] = l_lz.item()
    if nxt.get("up"):
        l_up = (outs[0]["up"] - tg["up"]).norm(dim=-1).mean()
        total = total + nxt["up"] * l_up
        parts["up_extra"] = l_up.item()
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
