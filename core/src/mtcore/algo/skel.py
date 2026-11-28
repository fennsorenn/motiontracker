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
    cx, cy, cz = np.cos(a[..., 0]), np.cos(a[..., 1]), np.cos(a[..., 2])
    sx, sy, sz = np.sin(a[..., 0]), np.sin(a[..., 1]), np.sin(a[..., 2])
    return np.stack([
        np.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], -1),
        np.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], -1),
        np.stack([-sy, cy * sx, cy * cx], -1)], -2)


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

    def idx(self, names):
        return np.array([self.p[n] for n in names])
