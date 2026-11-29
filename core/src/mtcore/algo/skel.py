"""Numpy MHR skeleton for the deterministic tracker: forward kinematics from MHR model parameters, no pymomentum.

The asset (`skel.npz`, written by `mttrain.algo_asset` from MHR's rig, Apache 2.0) holds joint names, parents,
offsets (cm), pre-rotations (quaternion xyzw), the parameter transform (model parameters -> 7 joint parameters per
joint: tx ty tz rx ry rz log2-scale), parameter names and MHR's [Limits]. Matches pymomentum's
`model_parameters_to_skeleton_state` to ~3e-5 cm (local rotation = pre-rotation * Rz(rz) Ry(ry) Rx(rx)).

Frames: MHR world (y up, the body faces +z, its left at +x). The tracker's camera sits at the world origin looking
at the body's front: `CAM` (world -> camera, camera x right in the mirrored image, y down, z away from the camera).
"""

from pathlib import Path

import numpy as np

from ..paths import DATA

ASSET = DATA / "algo" / "skel.npz"
CAM = np.diag([1.0, -1.0, -1.0])


def quat_to_mat(q):
    q = np.asarray(q, float)
    x, y, z, w = (q[..., i] for i in range(4))
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def euler_xyz(a):
    """Rz(a2) Ry(a1) Rx(a0) for angles (..., 3)."""
    c, s = np.cos(a), np.sin(a)
    cx, cy, cz = c[..., 0], c[..., 1], c[..., 2]
    sx, sy, sz = s[..., 0], s[..., 1], s[..., 2]
    R = np.empty(a.shape[:-1] + (3, 3))
    R[..., 0, 0] = cz * cy
    R[..., 0, 1] = cz * sy * sx - sz * cx
    R[..., 0, 2] = cz * sy * cx + sz * sx
    R[..., 1, 0] = sz * cy
    R[..., 1, 1] = sz * sy * sx + cz * cx
    R[..., 1, 2] = sz * sy * cx - cz * sx
    R[..., 2, 0] = -sy
    R[..., 2, 1] = cy * sx
    R[..., 2, 2] = cy * cx
    return R


class Skel:
    def __init__(self, path=ASSET):
        z = np.load(Path(path), allow_pickle=False)
        self.joints = [str(n) for n in z["joints"]]
        self.params = [str(n) for n in z["params"]]
        self.parent = z["parents"].astype(int)
        self.offset = z["offsets"].astype(float)
        self.pre = quat_to_mat(z["pre"])
        self.M = z["transform"].astype(float)  # (7 J, P)
        self.lo, self.hi = z["lo"].astype(float), z["hi"].astype(float)
        self.J, self.P = len(self.joints), len(self.params)
        self.j = {n: i for i, n in enumerate(self.joints)}
        self.p = {n: i for i, n in enumerate(self.params)}
        self.rest_R, self.rest_X = self.fk(np.zeros(self.P))

    def fk(self, mp, joints=None):
        """Model parameters (..., P) -> world rotations (..., J, 3, 3), positions (..., J, 3) in cm.
        joints: only these joint indices (and their ancestors) are computed; the others are left as zeros."""
        mp = np.asarray(mp, float)
        jp = np.einsum("kp,...p->...k", self.M, mp).reshape(mp.shape[:-1] + (self.J, 7))
        need = np.ones(self.J, bool)
        if joints is not None:
            need[:] = False
            for j in joints:
                while j >= 0 and not need[j]:
                    need[j] = True
                    j = self.parent[j]
        R = np.zeros(mp.shape[:-1] + (self.J, 3, 3))
        X = np.zeros(mp.shape[:-1] + (self.J, 3))
        S = np.ones(mp.shape[:-1] + (self.J,))
        for j in range(self.J):  # parents come before children
            if not need[j]:
                continue
            lr = self.pre[j] @ euler_xyz(jp[..., j, 3:6])
            lt = self.offset[j] + jp[..., j, :3]
            ls = 2.0 ** jp[..., j, 6]
            p = self.parent[j]
            if p < 0:
                R[..., j, :, :], X[..., j, :], S[..., j] = lr, lt, ls
            else:
                R[..., j, :, :] = R[..., p, :, :] @ lr
                X[..., j, :] = X[..., p, :] + S[..., p, None] * np.einsum("...ij,...j->...i", R[..., p, :, :], lt)
                S[..., j] = S[..., p] * ls
        return R, X

    def partial(self, base, idx, joints):
        """FK for a fit: model parameters `base` (P,) with the parameters `idx` replaced by a batch Xb (B, n).
        Joints the fit's parameters don't move (and that are needed) are computed once here; the returned
        function fk(Xb) -> R (B, J, 3, 3), X (B, J, 3) cm recomputes only the moved ones (left zeros: not needed)."""
        base = np.asarray(base, float)
        idx = np.asarray(idx)
        need = np.zeros(self.J, bool)
        for j in joints:
            while j >= 0 and not need[j]:
                need[j] = True
                j = self.parent[j]
        M7 = self.M.reshape(self.J, 7, self.P)
        moved = np.abs(M7[:, :, idx]).sum((1, 2)) > 0
        for j in range(self.J):  # descendants of a moved joint move
            if self.parent[j] >= 0 and moved[self.parent[j]]:
                moved[j] = True
        R0, X0 = self.fk(base, joints=np.where(need & ~moved)[0]) if (need & ~moved).any() else \
            (np.zeros((self.J, 3, 3)), np.zeros((self.J, 3)))
        jp0 = (M7 @ base)  # (J, 7)
        S0 = np.ones(self.J)
        for j in range(self.J):
            if need[j] and not moved[j]:
                p = self.parent[j]
                S0[j] = (S0[p] if p >= 0 else 1.0) * 2.0 ** jp0[j, 6]
        todo = [j for j in range(self.J) if need[j] and moved[j]]
        Mt = {j: M7[j][:, idx] for j in todo}  # (7, n)
        # per moved joint: which of its local rotation / translation / scale depend on the fit (else constant)
        dep = {j: (np.abs(Mt[j][3:6]).sum() > 0, np.abs(Mt[j][:3]).sum() > 0, np.abs(Mt[j][6]).sum() > 0) for j in todo}
        lr0 = {j: self.pre[j] @ euler_xyz(jp0[j, 3:6]) for j in todo}
        lt0 = {j: self.offset[j] + jp0[j, :3] for j in todo}
        b_idx = base[idx]
        pre, off, par = self.pre, self.offset, self.parent

        def fk(Xb):
            B = len(Xb)
            dX = Xb - b_idx
            R = np.broadcast_to(R0, (B,) + R0.shape).copy()
            X = np.broadcast_to(X0, (B,) + X0.shape).copy()
            S = np.broadcast_to(S0, (B, self.J)).copy()
            for j in todo:
                d_r, d_t, d_s = dep[j]
                jp = jp0[j] + dX @ Mt[j].T if (d_r or d_t or d_s) else None  # (B, 7)
                lr = pre[j] @ euler_xyz(jp[:, 3:6]) if d_r else lr0[j]
                lt = off[j] + jp[:, :3] if d_t else lt0[j]
                ls = 2.0 ** jp[:, 6] if d_s else 2.0 ** jp0[j, 6]
                p = par[j]
                if p < 0:
                    R[:, j], X[:, j], S[:, j] = lr, lt, ls
                else:
                    R[:, j] = R[:, p] @ lr
                    Rl = (R[:, p] @ lt[..., None])[..., 0] if d_t else R[:, p] @ lt  # lt (B, 3) or constant (3,)
                    X[:, j] = X[:, p] + S[:, p, None] * Rl
                    S[:, j] = S[:, p] * ls
            return R, X
        return fk

    def idx(self, names):
        return np.array([self.p[n] for n in names])
