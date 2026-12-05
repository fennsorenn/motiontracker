"""Screen refinement (owner 2026-12-04/05; optional step after a tracker's pose, numpy only).

The learned trackers' arms and hands do not land exactly on MediaPipe's on-screen landmarks (crossed or overlapping
hands in contact poses). This step keeps the tracker's pose and, per frame, turns the arm chain (upper arm, forearm,
wrist; three rotations per side) so that the elbows, wrists and hand points project onto the landmarks, while each
point keeps the depth the tracker gave it and the correction stays small (damped least squares, a few Gauss-Newton
steps from the tracker's pose: every frame is fitted on its own).

Two things come before the fit:
- the camera placement: the hip position is re-solved so that the tracker's shoulders project onto the shoulder
  landmarks at the given focal length (the released trackers do not know the camera; their own hip position is used
  only when a shoulder is not seen);
- the pose-wrist anchor (owner 2026-12-04): when one hand hides the other, the hand model's wrist and knuckles for the
  hidden hand jump from frame to frame while its fingertips and the pose model's wrist stay steady. The offset of the
  hand's wrist / knuckles from the pose wrist is low-passed with a cutoff that rises with the arm's speed, and the fit
  target is the pose wrist plus that offset; in motion the cutoff opens and the target is the hand model's own point.

Frames and units as the models: camera axes (x right, y down, z forward), metres; on-screen points centred on the
picture, in image widths (x and y); fx in image widths.
"""

import numpy as np

ASPECT = 4 / 3  # image width / height (as the trackers' features)
HAND_LM = (5, 9, 17, 4, 8, 12, 16, 20)  # MediaPipe hand landmarks fitted (`mttrain.merger.losses3.HAND_PTS`)
HAND_JOINTS = ("index1", "middle1", "pinky1", "thumb_null", "index_null", "middle_null", "ring_null", "pinky_null")
N_ROOT = 3  # of HAND_LM: the knuckles (anchored with the wrist); the rest are fingertips
POSE_LM = {"uparm": (11, 12), "lowarm": (13, 14), "wrist": (15, 16)}  # MediaPipe pose landmark, left / right
DAMP = 0.02  # m per rad of correction (per joint)
W_DEPTH = 1.0  # depth change against screen error
W_ELBOW = 0.5
ITERS, LM = 4, 1e-6
DEFAULT_FX = 1.0  # image widths (53 deg horizontal): used when the camera's focal length is not given
# anchor: cutoff = FMIN + BETA * max(0, speed - DEAD); speed in image widths / s (0.3 Hz, 0.03 Hz per px/s and 15 px/s
# at 640 px wide: fitted by hand on one recording, 10 fps)
FMIN, BETA, DEAD = 0.3, 0.03 * 640, 15 / 640
Z_SMOOTH = 0.5  # Hz: low-pass of the camera distance solved from the shoulders (their width on screen is noisy)


def rodrigues(d):
    """Rotation vectors (..., 3) -> matrices (..., 3, 3)."""
    th = np.linalg.norm(d, axis=-1, keepdims=True)
    k = d / np.maximum(th, 1e-12)
    K = np.zeros(d.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def rotvec(R):
    """Rotation matrices (..., 3, 3) -> rotation vectors (..., 3) (angles below pi)."""
    v = 0.5 * np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    c = 0.5 * (np.trace(R, axis1=-2, axis2=-1)[..., None] - 1)
    th = np.arctan2(s, c)
    return v * np.where(s > 1e-9, th / np.maximum(s, 1e-12), 1.0)


def skew(v):
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1), np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def screen_targets(obs):
    """A detector frame (`Detector.detect` output or a recorder-format row) -> the landmarks used: pose (33, 2) and
    seen (33,), per hand (21, 2) or None; centred, image widths."""
    c = lambda q: np.stack([q[..., 0] - 0.5, (q[..., 1] - 0.5) / ASPECT], -1)
    pose, seen = np.zeros((33, 2)), np.zeros(33, bool)
    p2 = obs.get("pose2d")
    if p2 is not None:
        p2 = np.asarray(p2, dtype=np.float64)
        vis = p2[:, 3] if p2.shape[1] > 3 else (np.asarray(obs["pose"], dtype=np.float64)[:, 3] if obs.get("pose") is not None else np.ones(33))
        inside = (p2[:, 0] >= 0) & (p2[:, 0] <= 1) & (p2[:, 1] >= 0) & (p2[:, 1] <= 1)
        pose, seen = c(p2), inside & (vis > 0.5)
    hands = []
    for S in ("left", "right"):
        h = obs.get(f"{S}Hand2d")
        hands.append(None if h is None else c(np.asarray(h, dtype=np.float64)))
    return pose, seen, hands


class WristAnchor:
    """The pose-wrist anchor for one hand (causal; see the module text)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.f = self.pw = self.tc = self.t = None
        self.v = np.zeros(2)

    def __call__(self, t, hand, pose_wrist):
        """hand (21, 2), pose_wrist (2,) or None -> the hand's root targets (1 + N_ROOT, 2): wrist, knuckles."""
        root = hand[[0] + list(HAND_LM[:N_ROOT])]
        if pose_wrist is None:
            self.reset()
            return root
        off, tc = root - pose_wrist, hand[list(HAND_LM[N_ROOT:])].mean(0)
        if self.f is None:
            self.f, self.v = off.copy(), np.zeros(2)
        else:
            dt = max(t - self.t, 1e-3)
            sp = np.array([np.linalg.norm(pose_wrist - self.pw), np.linalg.norm(tc - self.tc)]) / dt
            self.v = 0.5 * self.v + 0.5 * sp
            fc = FMIN + BETA * max(0.0, self.v.max() - DEAD)
            self.f += (off - self.f) / (1.0 + 1.0 / (2 * np.pi * fc * dt))
        self.pw, self.tc, self.t = pose_wrist, tc, t
        return pose_wrist + self.f


class ScreenRefine:
    def __init__(self, table, fx=None, anchor=True, root_from_shoulders=True, tips=True):
        """table: the bundle's MHR skeleton table (`LifterPose.table`). fx: focal length, image widths (None: DEFAULT_FX).
        tips=False: the fingertips are not fitted (a tracker whose finger pose is not known here, the M1 lifter:
        elbow, wrist and knuckles only)."""
        self.fx = float(fx) if fx else DEFAULT_FX
        self.anchor_on, self.root_from_shoulders, self.tips = anchor, root_from_shoulders, tips
        jn, par = list(table["joint_names"]), list(table["parents"])
        rest = np.asarray(table["rest_state"], dtype=np.float64)
        self.out, self.out_par = list(table["out_joints"]), list(table["out_parent_idx"])
        J = {n: i for i, n in enumerate(self.out)}
        mi = [jn.index(n) for n in self.out]
        # bone offsets of the output joints (rest axes, m): P[k] = P[parent] + G[parent] @ off[k] (`mttrain.skeleton.fk`)
        self.off = np.stack([np.zeros(3) if p < 0 else (rest[mi[k], :3] - rest[mi[p], :3]) / 100.0 for k, p in enumerate(self.out_par)])
        self.fit = [[J[f"{s}_{n}"] for n in ("uparm", "lowarm", "wrist")] for s in "lr"]
        self.shoulders = [J["l_uparm"], J["r_uparm"]]
        anc = []
        for k in range(len(self.out)):
            a, p = {k}, self.out_par[k]
            while p >= 0:
                a.add(p)
                p = self.out_par[p]
            anc.append(a)
        self.below = lambda j, k: j in anc[k]  # joint j is k or above it
        # the hand: the fitted points' MHR joints, their chains up to the wrist, rest rotations and positions
        rest_g = _quat_to_mat(rest[:, 3:7])
        fg = table.get("fingers")
        self.finger_map = None if fg is None else np.asarray(fg["map"], dtype=np.float64)
        fidx = {} if fg is None else {jn.index(j): k for k, j in enumerate(fg["joints"])}
        self.hand = []
        for s in "lr":
            w = jn.index(f"{s}_wrist")
            pts = [jn.index(f"{s}_{n}") for n in HAND_JOINTS]
            need = set()
            for j in pts:
                while j != w:
                    need.add(j)
                    j = par[j]
            order = sorted(need)  # parents come before children in MHR's joint order
            self.hand.append({"wrist_rest": rest_g[w], "order": order, "pts": pts, "w": w,
                              "par": [par[j] for j in order],
                              "loc": [rest_g[par[j]].T @ rest_g[j] for j in order],
                              "vec": [rest_g[par[j]].T @ (rest[j, :3] - rest[par[j], :3]) / 100.0 for j in order],
                              "fi": [fidx.get(j) for j in order]})
        self.anchors = [WristAnchor(), WristAnchor()]
        self.reset()

    def reset(self):
        for a in self.anchors:
            a.reset()
        self.logz, self.t = None, None
        self.info = {}

    # --- geometry -----------------------------------------------------------------------------------------------
    def fk(self, L):
        """Rest-relative local rotations (NJ, 3, 3) -> globals, root-relative positions."""
        G, P = np.zeros_like(L), np.zeros((len(L), 3))
        for k, p in enumerate(self.out_par):
            if p < 0:
                G[k] = L[k]
            else:
                G[k] = G[p] @ L[k]
                P[k] = P[p] + G[p] @ self.off[k]
        return G, P

    def hand_points(self, q):
        """Finger parameters (all, as `LiveOutput.emit` passes to `mhr_globals`; None: rest) -> per side the fitted
        points' offsets from the wrist (len(HAND_JOINTS), 3), metres, rest axes (what the wrist's rest-relative
        global rotation acts on)."""
        E = None
        if q is not None and self.finger_map is not None:
            a = (np.asarray(q, dtype=np.float64).reshape(-1) @ self.finger_map.T).reshape(-1, 3)
            c, s = np.cos(a), np.sin(a)
            o, z = np.ones(len(a)), np.zeros(len(a))
            Rx = np.stack([o, z, z, z, c[:, 0], -s[:, 0], z, s[:, 0], c[:, 0]], -1).reshape(-1, 3, 3)
            Ry = np.stack([c[:, 1], z, s[:, 1], z, o, z, -s[:, 1], z, c[:, 1]], -1).reshape(-1, 3, 3)
            Rz = np.stack([c[:, 2], -s[:, 2], z, s[:, 2], c[:, 2], z, z, z, o], -1).reshape(-1, 3, 3)
            E = Rz @ Ry @ Rx
        out = []
        for h in self.hand:
            R, X = {h["w"]: np.eye(3)}, {h["w"]: np.zeros(3)}  # relative to the wrist joint's own frame
            for j, p, loc, vec, fi in zip(h["order"], h["par"], h["loc"], h["vec"], h["fi"]):
                X[j] = X[p] + R[p] @ vec
                R[j] = R[p] @ loc if E is None or fi is None else R[p] @ loc @ E[fi]
            out.append(np.stack([X[j] for j in h["pts"]]) @ h["wrist_rest"].T)
        return out

    # --- targets ------------------------------------------------------------------------------------------------
    def targets(self, t, obs):
        """-> per side (uv (10, 2), ok (10,)): elbow, wrist, the hand points; shoulders (2, 2) and seen (2,)."""
        pose, seen, hands = screen_targets(obs)
        res = []
        for s in range(2):
            uv, ok = np.zeros((2 + len(HAND_LM), 2)), np.zeros(2 + len(HAND_LM), bool)
            e, w = POSE_LM["lowarm"][s], POSE_LM["wrist"][s]
            uv[0], ok[0] = pose[e], seen[e]
            uv[1], ok[1] = pose[w], seen[w]
            h = hands[s]
            if h is None:
                self.anchors[s].reset()
            else:
                uv[1], ok[1] = h[0], True
                uv[2:], ok[2:] = h[list(HAND_LM)], True
                if not self.tips:
                    ok[2 + N_ROOT:] = False
                if self.anchor_on:
                    uv[1:2 + N_ROOT] = self.anchors[s](t, h, pose[w] if obs.get("pose2d") is not None else None)
            res.append((uv, ok))
        sh = list(POSE_LM["uparm"])
        return res, pose[sh], seen[sh]

    def camera_root(self, t, P, root, sh_uv, sh_ok):
        """The hip position (camera frame) that puts the tracker's shoulders on the shoulder landmarks; the tracker's
        own (None when it has none) where a shoulder is not seen."""
        if not (self.root_from_shoulders and sh_ok.all()):
            return None if root is None else np.asarray(root, dtype=np.float64)
        X, fx = P[self.shoulders], self.fx
        A, b = [], []
        for x, u in zip(X, sh_uv):
            A += [[fx, 0.0, -u[0]], [0.0, fx, -u[1]]]
            b += [u[0] * x[2] - fx * x[0], u[1] * x[2] - fx * x[1]]
        r = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
        if not np.isfinite(r).all() or r[2] < 0.15:
            return None if root is None else np.asarray(root, dtype=np.float64)
        # the distance low-passed (the shoulders' width on screen is noisy), the sideways position rescaled with it
        lz = np.log(r[2])
        if self.logz is None or self.t is None:
            self.logz = lz
        else:
            dt = max(t - self.t, 1e-3)
            self.logz += (lz - self.logz) / (1.0 + 1.0 / (2 * np.pi * Z_SMOOTH * dt))
        z = float(np.exp(self.logz))
        m, mu = X.mean(0), sh_uv.mean(0)
        return np.array([mu[0] * (m[2] + z) / fx - m[0], mu[1] * (m[2] + z) / fx - m[1], z])

    # --- the fit ------------------------------------------------------------------------------------------------
    def solve(self, L, hp, root, tg, iters=ITERS):
        """L (NJ, 3, 3) the tracker's local rotations, hp per side the hand points' offsets, root (3,) camera frame,
        tg per side (uv, ok) -> refined L. One independent 9-parameter fit per side."""
        fx = self.fx
        L1 = L.copy()
        G0, P0 = self.fk(L)
        info = {}
        for s in range(2):
            uv, ok = tg[s]
            if not ok.any():
                continue
            ju, jl, jw = self.fit[s]
            w = np.where(ok, 1.0, 0.0)
            w[0] *= W_ELBOW
            wz = np.ones(len(w))
            wz[0] = W_ELBOW

            def pts(G, P):
                return np.concatenate([P[[jl, jw]], P[jw] + hp[s] @ G[jw].T]) + root

            C0 = pts(G0, P0)
            to_m = np.maximum(C0[:, 2], 0.05) / fx
            Lc = [L[j].copy() for j in (ju, jl, jw)]
            first = last = None
            for it in range(iters + 1):
                Lt = L1.copy()
                Lt[[ju, jl, jw]] = Lc
                G, P = self.fk(Lt)
                C = pts(G, P)
                z = np.maximum(C[:, 2], 0.05)
                u = fx * C[:, :2] / z[:, None]
                r_s = (u - uv) * (to_m * w)[:, None]
                r_z = np.sqrt(W_DEPTH) * wz * (C[:, 2] - C0[:, 2])
                r_d = DAMP * np.concatenate([rotvec(L[j].T @ Lc[i]) for i, j in enumerate((ju, jl, jw))])
                err = float(np.linalg.norm(r_s, axis=-1).sum() / max(w.sum(), 1e-9))
                first = err if first is None else first
                last = err
                if it == iters:
                    break
                Jp = np.zeros((len(C), 3, 9))  # d point / d rotation increments (uparm, lowarm, wrist)
                for i, j in enumerate((ju, jl, jw)):
                    # the elbow moves with the upper arm only, the wrist with the upper arm and the forearm
                    moved = np.array([i == 0, i <= 1] + [True] * len(hp[s]))
                    d = C - (P[j] + root)
                    Jp[:, :, 3 * i:3 * i + 3] = np.where(moved[:, None, None], -skew(d) @ G[j], 0.0)
                Ju = (fx / z)[:, None, None] * (Jp[:, :2] - (C[:, :2] / z[:, None])[:, :, None] * Jp[:, 2:3])
                Js = Ju * (to_m * w)[:, None, None]
                Jz = np.sqrt(W_DEPTH) * wz[:, None] * Jp[:, 2]
                Jm = np.concatenate([Js.reshape(-1, 9), Jz, DAMP * np.eye(9)])
                r = np.concatenate([r_s.reshape(-1), r_z, r_d])
                step = np.linalg.solve(Jm.T @ Jm + LM * np.eye(9), -Jm.T @ r)
                R = rodrigues(step.reshape(3, 3))
                Lc = [Lc[i] @ R[i] for i in range(3)]
            L1[[ju, jl, jw]] = Lc
            info["lr"[s]] = (first, last)
        self.info = info  # per side: screen error before / after, metres
        return L1

    def __call__(self, t, obs, L, q, root):
        """One frame: the tracker's local rotations (NJ, 3, 3), finger parameters (as `mhr_globals` takes them, or
        None), hip position (3,) or None -> refined local rotations."""
        tg, sh_uv, sh_ok = self.targets(t, obs)
        if not any(ok.any() for _, ok in tg):
            self.t = t
            return L
        L = np.asarray(L, dtype=np.float64)
        _, P = self.fk(L)
        root = self.camera_root(t, P, root, sh_uv, sh_ok)
        self.t = t
        if root is None:  # no camera placement this frame (a tracker without a hip position, a shoulder not seen)
            return L
        return self.solve(L, self.hand_points(q), root, tg)


def _quat_to_mat(q):
    from .lifter_pose import quat_to_mat
    return quat_to_mat(q)
