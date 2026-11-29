"""Deterministic reference tracker: MediaPipe Holistic frames -> MHR pose (plan `dev-notes/plans/algo-tracker.md`).

Per frame, three small fits of MHR model parameters (fixed bone lengths, MHR's parameter limits as bounds):
1. torso + head: pelvis position and rotation, spine, neck, head <- 2D shoulders, 2D hips (when visible), 2D ear
   midpoint, the face-mesh head rotation (`facepose`), head depth from the face's image size, the shoulders' depth
   difference (weak);
2. each arm: clavicle, upper arm, elbow, forearm twist, wrist <- 2D elbow and wrist, 2D knuckles and the hand
   frame's rotation and depth (from the hand's image size vs its world size) while the hand is seen; MediaPipe's
   pose depth only as a weak term; a hanging rest pose as the prior (dominates when the arm is out of frame);
   palm/back flips: the hand rotation is tried as observed and depth-mirrored, the cheaper fit wins (no hold-off);
3. each hand: the finger parameters <- finger segment directions in the hand's own frame.
Then a constant-velocity Kalman filter per parameter (`filter.py`): measurement noise from visibility / presence,
process noise per part times the responsiveness lever. Nothing filtered is fed back into the measurements; the fits
only start from the previous fit.

Output per frame (as the joint model): G (NJ, 3, 3) rest-relative global rotations in the camera frame for
OUT_JOINTS, fingers (2, NF) MHR finger parameters (OUT_PARAMS order), root (3,) pelvis position in the camera
frame (m).
"""

import json
from pathlib import Path

import numpy as np

from ..facepose import CanonicalFace, fit as face_fit
from .filter import ParamFilter
from .fit import solve
from .skel import ASSET, CAM, Skel

FX = 0.65
ASPECT = 4 / 3

OUT_JOINTS = ["root", "c_spine0", "c_spine1", "c_spine2", "c_spine3", "c_neck", "c_head"]
for _s in "lr":
    OUT_JOINTS += [f"{_s}_clavicle", f"{_s}_uparm", f"{_s}_lowarm", f"{_s}_wrist_twist", f"{_s}_wrist"]
for _s in "lr":
    OUT_JOINTS += [f"{_s}_upleg", f"{_s}_lowleg", f"{_s}_subtalar"]

FINGERS = ("index", "middle", "ring", "pinky")
PARAMS = ("thumb0_ry", "thumb0_rz", "thumb1_rx", "thumb1_ry", "thumb1_rz", "thumb2_rz", "thumb3_rz",
          *[f"{f}1_ry" for f in FINGERS], *[f"{f}{k}_rz" for f in FINGERS for k in (1, 2, 3)],
          *[f"{f}1_rx" for f in FINGERS])
OUT_PARAMS = tuple(p for p in PARAMS if not p.endswith("1_rx") or p.startswith("thumb"))
MP21 = ("wrist", "thumb1", "thumb2", "thumb3", "thumb_null",
        *[j for f in FINGERS for j in (f"{f}1", f"{f}2", f"{f}3", f"{f}_null")])
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4)] + [(a, a + 1) for b in (5, 9, 13, 17) for a in (b, b + 1, b + 2)] + \
             [(0, 5), (0, 17)]

TORSO = ["root_tx", "root_ty", "root_tz", "root_rx", "root_ry", "root_rz",
         "spine_twist0", "spine_lean0", "spine_bend0", "spine_twist1", "spine_lean1", "spine_bend1",
         "neck_twist", "neck_lean", "neck_bend", "head_twist", "head_lean", "head_bend",
         "l_clavicle_ry", "l_clavicle_rz", "r_clavicle_ry", "r_clavicle_rz"]
# the clavicles belong to the torso fit (placed by the 2D shoulders); the arm fit never moves the shoulder
ARM = ["uparm_twist", "uparm_ry", "uparm_rz", "elbow_bend", "lowarm_twist", "wrist_ry", "wrist_rz"]
MP_ARM = {"l": (11, 13, 15), "r": (12, 14, 16)}
I_WRIST = [ARM.index(n) for n in ("lowarm_twist", "wrist_ry", "wrist_rz")]
MP_HIP = {"l": 23, "r": 24}

# defaults, tuned on the render sets (tools/algo); sigmas in image widths, metres, radians
CFG = {
    "sig_2d": 0.008, "sig_2d_hand": 0.005, "sig_head_rot": 0.12, "sig_head_z": 0.06, "sig_sh_dz": 0.03,
    "sig_spine": (0.15, 0.15, 0.25), "spine_bend0": 0.08, "sig_spine_tie": 0.08, "sig_neck_split": 0.15,
    "sig_neckhead": 0.12, "sig_pitch": 0.8,
    "sig_hand_rot": 0.3, "sig_knuckle": 0.005, "sig_hand_z": 0.3, "sig_mp_dz": 0.15, "mp_dz_gain": 2.0,
    "sig_arm_prior_seen": 1.2, "sig_arm_prior_lost": 0.35, "sig_finger": 0.08, "sig_finger_prior": 0.8,
    # the thumb has more axes than MediaPipe's points pin down: priors (mean, sigma) on the redundant ones
    "fingers_2d": True, "sig_finger_2d": 0.004, "sig_finger_3d": 0.25,
    "finger_prior": {"thumb0_ry": (0.15, 0.2), "thumb0_rz": (-0.35, 0.4), "thumb1_rx": (0.0, 0.05)},
    "face_depth_k": None, "hand_depth_k": 1.0, "sh_dz_gain": 1.0, "offsets": {},
    "vis_lo": 0.5, "vis_hi": 0.9,
    # performer proportions when none are given: the owner's (relative to $MT_DATA); MHR's mean body (all scale
    # parameters zero) has ~5 cm shorter upper arms and a longer spine than both the owner and the render bodies
    "body": "joint/calib/owner_body_scale.npy", "sig_clavicle": 0.1,
    # a lost hand: wrist / forearm twist and fingers relax from their last value toward rest with this time constant
    "tau_relax": 0.6, "sig_wrist_hold": 0.05,
    # tracking states per hand (`states`): tracked (hand landmarks, plausible) / pose (hand landmarks missing or
    # implausible: the arm follows the pose wrist, the hand's pose relative to the forearm and the fingers are held
    # `hold_max` s, then relax) / lost (no pose wrist either: the arm goes to rest, the hand as in pose). A hand
    # is implausible when its wrist is more than `gap_max` widths off a visible pose wrist. Every switch blends: the
    # jump between the sources' fits decays with `tau_blend` (covers the pose wrist's lag and offset).
    # back to tracked blends faster (`tau_regain`: the hand is the better source); pose / lost has hysteresis on
    # the pose wrist's weight (`pose_on` / `pose_off`)
    "states": True, "hold_max": 1.0, "tau_blend": 0.25, "tau_regain": 0.1, "gap_max": 0.12, "regain_t": 0.0,
    "pose_on": 0.5, "pose_off": 0.3,
    # candidate choice (observed vs depth-mirrored hand, two initial guesses): fit cost plus distance to the
    # previous choice (only picks between solutions, never pulls one)
    "sel_sig_x": 0.5, "sel_sig_rot": 0.6,
    # solver: stop once an iteration lowers the cost by less than this fraction (fits start from the last frame)
    "rtol": 2e-3,
    # the arm fit also starts from the hanging pose when the fit from the last frame costs more than this (None: always)
    "hang_retry": 60.0,
}
CALIB = "calib.json"  # next to the skeleton asset: tools/algo/calibrate.py


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame3(o, a, b):
    """Rotation with columns x = o->a, z = normal of (a-o, b-o), y = z x x."""
    x = unit(a - o)
    z = unit(np.cross(a - o, b - o))
    return np.stack([x, np.cross(z, x), z], -1)


def rotvec(R):
    """Rotation matrices (..., 3, 3) -> axis-angle (..., 3)."""
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(c)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)
    k = np.where(s[..., None] > 1e-6, th[..., None] / (2 * np.maximum(s[..., None], 1e-9)), 0.5)
    return w * k


def img(p):
    """Normalised image coordinates (..., >=2) -> centred, in frame widths."""
    p = np.asarray(p, float)
    return np.stack([p[..., 0] - 0.5, (p[..., 1] - 0.5) / ASPECT], -1)


def project(X, fx=FX):
    return fx * X[..., :2] / np.maximum(X[..., 2:3], 0.05)


def ramp(v, lo, hi):
    return np.clip((v - lo) / (hi - lo), 0.0, 1.0)


class AlgoTracker:
    def __init__(self, skel=None, body_scale=None, lever=0.5, cfg=None, fx=FX, filt=True, bundle=None):
        """bundle: a live bundle directory (`tools/algo/bundle.py`: skel.npz, calib.json, body_scale.npy, face.json)
        instead of the assets under $MT_DATA."""
        self.bundle = Path(bundle) if bundle else None
        self.s = s = skel or Skel(self.bundle / "skel.npz" if self.bundle else ASSET)
        self.cfg = dict(CFG)
        cal = self.bundle / CALIB if self.bundle else Path(ASSET).parent / CALIB
        if cal.exists():
            self.cfg.update(json.load(open(cal)))
        self.cfg.update(cfg or {})
        if self.bundle and body_scale is None:  # the bundle's proportions, else MHR's mean body (no local fallback)
            f = self.bundle / "body_scale.npy"
            body_scale = np.load(f) if f.exists() else np.zeros(0)
        self.off = {k: np.array(v) for k, v in self.cfg["offsets"].items()}
        self.fx = fx
        self.base = np.zeros(s.P)
        if body_scale is None and self.cfg.get("body"):  # default proportions (MHR scale parameters, .npy)
            p = Path(self.cfg["body"])
            p = p if p.is_absolute() else Path(ASSET).parents[1] / p
            body_scale = np.load(p) if p.exists() else None
        if body_scale is not None and len(body_scale):  # MHR scale_* parameters (performer proportions)
            sc = [i for i, n in enumerate(s.params) if n.startswith("scale_")]
            self.base[sc] = body_scale
        self.lo = np.where(np.isfinite(s.lo), s.lo, -1e3)
        self.hi = np.where(np.isfinite(s.hi), s.hi, 1e3)
        for n in ("root_tx", "root_ty", "root_tz"):
            self.lo[s.p[n]], self.hi[s.p[n]] = -1e4, 1e4
        # the pelvis' orientation (MHR has no limits there): upright-ish, facing the camera
        for n, b in (("root_rx", 1.2), ("root_ry", 1.6), ("root_rz", 0.8)):
            self.lo[s.p[n]], self.hi[s.p[n]] = -b, b
        self.out_j = np.array([s.j[n] for n in OUT_JOINTS])
        self.canon = CanonicalFace()
        self.i_torso = s.idx(TORSO)
        self.i_arm = {k: s.idx([f"{k}_{n}" for n in ARM]) for k in "lr"}
        self.i_fing = {k: s.idx([f"{k}_{n}" for n in PARAMS]) for k in "lr"}
        self.i_fing_fit = {k: s.idx([f"{k}_{n}" for n in PARAMS if not (n.endswith("1_rx") and not n.startswith("thumb"))]) for k in "lr"}
        self.i_out_f = {k: s.idx([f"{k}_{n}" for n in OUT_PARAMS]) for k in "lr"}
        self.jt = {n: s.j[n] for n in s.joints}
        self.hand_j = {k: np.array([s.j[f"{k}_{n}"] for n in MP21]) for k in "lr"}
        self.lever = lever
        self.filt = ParamFilter(s, lever) if filt else None
        self.hang = {k: self._hang_pose(k) for k in "lr"}
        for k in "lr":  # a resting hand's bend relative to the forearm (calibrated)
            if k in self.cfg.get("rest_wrist", {}):
                self.hang[k][I_WRIST] = self.cfg["rest_wrist"][k]
        self.relax = {k: self._relaxed_fingers(k) for k in "lr"}
        self.reset()

    # ---------------------------------------------------------------- set-up poses
    def _hang_pose(self, k):
        """Arm parameters for a resting arm: upper arm hanging, elbow bent, forearm forward and down (lap)."""
        s = self.s
        sg = 1.0 if k == "l" else -1.0
        sh = s.rest_X[s.j[f"{k}_uparm"]]
        el_t = sh + np.array([sg * 2.0, -27.0, 2.0])
        wr_t = el_t + np.array([sg * 2.0, -10.0, 22.0])
        idx = self.i_arm[k]
        jj = [s.j[f"{k}_lowarm"], s.j[f"{k}_wrist"]]

        def res(Xb):
            mp = np.repeat(self.base[None], len(Xb), 0)
            mp[:, idx] = Xb
            _, X = s.fk(mp, joints=jj)
            return np.concatenate([X[:, jj[0]] - el_t, X[:, jj[1]] - wr_t, 5 * Xb[:, [0, 4, 5, 6]]], 1)
        x, _ = solve(res, np.zeros(len(idx)), self.lo[idx], self.hi[idx], iters=30)
        return x

    def _relaxed_fingers(self, k):
        """A relaxed hand: fingers slightly curled, thumb at rest."""
        q = np.zeros(len(PARAMS))
        for f in FINGERS:
            for kk, v in ((1, 0.35), (2, 0.45), (3, 0.3)):
                q[PARAMS.index(f"{f}{kk}_rz")] = v
        return np.clip(q, self.lo[self.i_fing[k]], self.hi[self.i_fing[k]])

    def reset(self):
        s = self.s
        self.x = self.base.copy()
        # the camera sits at the world origin looking along world -z (CAM): body 80 cm in front, pelvis 50 cm below
        self.x[s.p["root_tz"]] = -80.0
        self.x[s.p["root_ty"]] = -s.rest_X[s.j["root"], 1] - 50.0
        for k in "lr":
            self.x[self.i_arm[k]] = self.hang[k]
            self.x[self.i_fing[k]] = self.relax[k]
        self.prev_t = None
        self.prev_Rh = {}
        self.debug = {}
        # per hand: state, time of the last switch, the held hand (wrist group + fingers from the last tracked fit),
        # the blend offset, time the hand has been back (regain hysteresis)
        self.hs = {k: {"state": "lost", "t_loss": None, "held_w": self.hang[k][I_WRIST].copy(),
                       "held_f": self.relax[k].copy(), "off": None, "t_sw": None, "t_back": None} for k in "lr"}
        self.meas = None
        if self.filt:
            self.filt.reset(self.x)

    # ---------------------------------------------------------------- helpers
    def _fkp(self, base, idx, joints):
        """FK for one fit (parameters idx over base): Xb -> world rotations, positions in m (`Skel.partial`)."""
        f = self.s.partial(base, idx, joints)

        def fk(Xb):
            R, X = f(Xb)
            return R, X / 100.0
        return fk

    @staticmethod
    def cam(X):
        """World positions (m) -> camera frame (camera at the world origin)."""
        return X @ CAM.T

    def pt(self, R, Xc, j, key, wj=None):
        """Camera-frame position of a MediaPipe point: joint j (batch column) plus its calibrated offset, carried by
        joint wj's rotation (default j); R world rotations (B, J, 3, 3) and Xc camera positions (B, J, 3) by joint."""
        o = self.off.get(key)
        if o is None:
            return Xc[:, j]
        wj = j if wj is None else wj
        G = CAM @ R[:, wj] @ self.s.rest_R[wj].T
        return Xc[:, j] + np.einsum("bij,j->bi", G, o)

    def g_cam(self, R, j):
        """World rotation of joint j -> rest-relative rotation in the camera frame."""
        return CAM @ R @ self.s.rest_R[j].T

    # ---------------------------------------------------------------- torso + head
    def _torso(self, f, x):
        s, c = self.s, self.cfg
        idx = self.i_torso
        pose2d = np.asarray(f["pose2d"])[:, :2] if ("pose2d" in f) else None
        pose = np.asarray(f["pose"]) if ("pose" in f) else None
        vis = pose[:, 3] if pose is not None else np.zeros(33)
        u = img(pose2d) if pose2d is not None else None
        head = None
        if ("face" in f) and len(f["face"]) >= 468:
            r = face_fit(self.canon, np.asarray(f["face"])[:468, :3])
            head = r
        jj = [s.j["l_uparm"], s.j["r_uparm"], s.j["l_upleg"], s.j["r_upleg"], s.j["c_head"]]
        w_sh = np.array([ramp(vis[11], c["vis_lo"], c["vis_hi"]), ramp(vis[12], c["vis_lo"], c["vis_hi"])]) if pose is not None else np.zeros(2)
        inside = lambda p: float(abs(p[0]) < 0.5 and abs(p[1]) < 0.5 / ASPECT)
        w_hip = np.array([ramp(vis[i], c["vis_lo"], c["vis_hi"]) * inside(u[i]) for i in (23, 24)]) if pose is not None else np.zeros(2)
        ear = 0.5 * (u[7] + u[8]) if u is not None else None
        w_ear = min(vis[7], vis[8]) if pose is not None else 0.0
        z_head = None
        if head is not None and c["face_depth_k"]:
            z_head = c["face_depth_k"] * self.fx / head["scale"]
        R_head = head["R"] @ self.face_offset_T if head is not None else None
        sh_dz = (pose[11, 2] - pose[12, 2]) * c["sh_dz_gain"] if pose is not None else None
        i_tw = [TORSO.index(n) for n in ("spine_twist0", "spine_lean0", "spine_bend0")]
        i_tw1 = [TORSO.index(n) for n in ("spine_twist1", "spine_lean1", "spine_bend1")]
        i_nk = [TORSO.index(n) for n in ("neck_twist", "neck_lean", "neck_bend")]
        i_hd = [TORSO.index(n) for n in ("head_twist", "head_lean", "head_bend")]
        i_rx = TORSO.index("root_rx")
        i_cl = [TORSO.index(n) for n in ("l_clavicle_ry", "l_clavicle_rz", "r_clavicle_ry", "r_clavicle_rz")]

        fk = self._fkp(x, idx, jj)

        def res(Xb):
            R, X = fk(Xb)
            Xc = self.cam(X)
            out = []
            if u is not None:
                S = [self.pt(R, Xc, jj[k], f"sh_{'lr'[k]}") for k in range(2)]
                for k, i in enumerate((11, 12)):
                    out.append(w_sh[k] * (project(S[k], self.fx) - u[i]) / c["sig_2d"])
                for k, i in enumerate((23, 24)):
                    out.append(w_hip[k] * (project(self.pt(R, Xc, jj[2 + k], f"hip_{'lr'[k]}"), self.fx) - u[i]) / c["sig_2d"])
                out.append(w_ear * (project(self.pt(R, Xc, jj[4], "ear_l"), self.fx) - ear) / (2 * c["sig_2d"]))
                out.append((w_sh.min() * ((S[0][:, 2] - S[1][:, 2]) - sh_dz) / c["sig_sh_dz"])[:, None])
            if R_head is not None:
                Gh = CAM @ R[:, jj[4]]  # head world rotation in camera axes
                out.append(rotvec(np.swapaxes(Gh, -1, -2) @ R_head) / c["sig_head_rot"])
                if z_head is not None:
                    out.append(((Xc[:, jj[4], 2] - z_head) / c["sig_head_z"])[:, None])
            sp = np.array(c["sig_spine"])
            out.append((Xb[:, i_tw] - [0.0, 0.0, c["spine_bend0"]]) / sp)
            out.append(Xb[:, i_tw1] / sp)
            # the head is measured well (face mesh): keep the neck + head bend small, so the torso follows the head's
            # tilt (camera pitch, turning) unless the shoulders / hips say otherwise
            out.append((Xb[:, i_nk] + Xb[:, i_hd]) / c["sig_neckhead"])
            out.append((Xb[:, i_tw] - Xb[:, i_tw1]) / c["sig_spine_tie"])
            out.append((Xb[:, i_nk] - Xb[:, i_hd]) / c["sig_neck_split"])
            out.append((Xb[:, i_rx] / c["sig_pitch"] * (1 - w_hip.min()))[:, None])
            out.append(Xb[:, i_cl] / c["sig_clavicle"])
            return np.concatenate(out, 1)
        xt, r = solve(res, x[idx], self.lo[idx], self.hi[idx], iters=10, rtol=self.cfg["rtol"])
        x = x.copy()
        x[idx] = xt
        conf = {"torso": float(w_sh.mean()), "head": float(R_head is not None)}
        return x, conf

    # ---------------------------------------------------------------- arms
    def _hand_obs(self, f, k):
        side = {"l": "left", "r": "right"}[k]
        if f"{side}Hand" not in f or f"{side}Hand2d" not in f:
            return None
        H, H2 = f[f"{side}Hand"], f[f"{side}Hand2d"]
        H = np.asarray(H, float)[:, :3]
        u = img(np.asarray(H2, float)[:, :2])
        # hand depth: the world hand's spread in x, y (camera axes, metres) over its image spread (widths)
        sw = np.linalg.norm(H[:, :2] - H[:, :2].mean(0), axis=1).mean()
        si = np.linalg.norm(u - u.mean(0), axis=1).mean()
        z = self.cfg["hand_depth_k"] * self.fx * sw / max(si, 1e-4)
        return {"H": H, "u": u, "z": z}

    def _hand_frame_obs(self, H, k):
        """Observed hand points (21, 3) -> the wrist's rest-relative rotation in the camera frame."""
        F = frame3(H[0], H[5], H[17])
        C = np.array(self.cfg.get("hand_rot_offset", {}).get(k, np.eye(3)))
        return F @ C @ self.F_rest[k].T

    def _wrist_vis(self, f, k):
        """The pose wrist's weight (visibility ramp, inside the frame) and image position."""
        if not (("pose" in f) and ("pose2d" in f)):
            return 0.0, None
        c = self.cfg
        i_wr = MP_ARM[k][2]
        u = img(np.asarray(f["pose2d"])[i_wr, :2])
        inside = float(abs(u[0]) < 0.48 and abs(u[1]) < 0.48 / ASPECT)
        return float(ramp(np.asarray(f["pose"])[i_wr, 3], c["vis_lo"], c["vis_hi"])) * inside, u

    def _arm(self, f, x, k, hand, decay, wtgt=None):
        s, c = self.s, self.cfg
        idx = self.i_arm[k]
        pose = np.asarray(f["pose"]) if ("pose" in f) else None
        u = img(np.asarray(f["pose2d"])[:, :2]) if ("pose2d" in f) else None
        i_sh, i_el, i_wr = MP_ARM[k]
        vis = pose[:, 3] if pose is not None else np.zeros(33)
        inside = lambda p: float(abs(p[0]) < 0.48 and abs(p[1]) < 0.48 / ASPECT)
        w_sh = ramp(vis[i_sh], c["vis_lo"], c["vis_hi"]) * inside(u[i_sh]) if u is not None else 0.0
        w_el = ramp(vis[i_el], c["vis_lo"], c["vis_hi"]) * inside(u[i_el]) if u is not None else 0.0
        w_wr = ramp(vis[i_wr], c["vis_lo"], c["vis_hi"]) * inside(u[i_wr]) if u is not None else 0.0
        j_sh, j_el, j_wr = s.j[f"{k}_uparm"], s.j[f"{k}_lowarm"], s.j[f"{k}_wrist"]
        j_kn = [s.j[f"{k}_index1"], s.j[f"{k}_middle1"], s.j[f"{k}_ring1"], s.j[f"{k}_pinky1"]]
        jj = [j_sh, j_el, j_wr] + j_kn
        mp_dz_el = (pose[i_el, 2] - pose[i_sh, 2]) * c["mp_dz_gain"] if pose is not None else 0.0
        mp_dz_wr = (pose[i_wr, 2] - pose[i_sh, 2]) * c["mp_dz_gain"] if pose is not None else 0.0
        seen = hand is not None
        sig_pr = np.full(len(idx), c["sig_arm_prior_seen"] if (seen or max(w_el, w_wr) > 0.5) else c["sig_arm_prior_lost"])
        hang = self.hang[k]
        tgt = hang.copy()
        prev = x[idx]
        if not seen:  # no hand: wrist bend and forearm twist held (states) or relaxing from their last value
            tgt[I_WRIST] = wtgt if wtgt is not None else hang[I_WRIST] + (prev[I_WRIST] - hang[I_WRIST]) * decay
            sig_pr[I_WRIST] = c["sig_wrist_hold"]

        fk = self._fkp(x, idx, jj)

        def make(Rh):
            def res(Xb):
                R, X = fk(Xb)
                Xc = self.cam(X)
                out = []
                if u is not None:
                    # the shoulder point too: otherwise the clavicle shrugs to help the elbow and wrist fit
                    out.append(w_sh * (project(self.pt(R, Xc, j_sh, f"sh_{k}"), self.fx) - u[i_sh]) / c["sig_2d"])
                    out.append(w_el * (project(self.pt(R, Xc, j_el, f"el_{k}"), self.fx) - u[i_el]) / c["sig_2d"])
                    if seen:
                        out.append((project(self.pt(R, Xc, j_wr, f"h0_{k}"), self.fx) - hand["u"][0]) / c["sig_2d_hand"])
                        for q, m in enumerate((5, 9, 13, 17)):
                            P = self.pt(R, Xc, j_kn[q], f"h{m}_{k}", wj=j_wr)
                            out.append((project(P, self.fx) - hand["u"][m]) / c["sig_knuckle"])
                    else:
                        out.append(w_wr * (project(self.pt(R, Xc, j_wr, f"wr_{k}"), self.fx) - u[i_wr]) / c["sig_2d"])
                    out.append((w_el * ((Xc[:, j_el, 2] - Xc[:, j_sh, 2]) - mp_dz_el) / c["sig_mp_dz"])[:, None])
                    if not seen:
                        out.append((w_wr * ((Xc[:, j_wr, 2] - Xc[:, j_sh, 2]) - mp_dz_wr) / c["sig_mp_dz"])[:, None])
                if seen:
                    out.append(((Xc[:, j_wr, 2] - hand["z"]) / c["sig_hand_z"])[:, None])
                    G = CAM @ R[:, j_wr] @ s.rest_R[j_wr].T
                    out.append(rotvec(np.swapaxes(G, -1, -2) @ Rh) / c["sig_hand_rot"])
                out.append((Xb - tgt) / sig_pr)
                return np.concatenate(out, 1)
            return res
        best = None
        cands = [None]
        if seen:
            H = hand["H"]
            Hm = H.copy()
            Hm[:, 2] = 2 * H[0, 2] - H[:, 2]  # depth-mirrored hand (palm/back flip)
            cands = [self._hand_frame_obs(H, k), self._hand_frame_obs(Hm, k)]
        log = []
        pR = self.prev_Rh.get(k)
        retry = c["hang_retry"]
        for ci, Rh in enumerate(cands):
            fn = make(Rh)
            for ii, x0 in enumerate((prev, hang)):
                if ii == 1 and retry is not None and log[-1][2] < retry:
                    continue  # the fit from the last frame is good: the hanging start lands in the same minimum
                xa, r = solve(fn, x0, self.lo[idx], self.hi[idx], iters=10, rtol=self.cfg["rtol"])
                cost = r @ r
                sel = cost + np.sum(((xa - prev) / c["sel_sig_x"]) ** 2)
                if Rh is not None and pR is not None:
                    sel += (np.linalg.norm(rotvec(pR.T @ Rh)) / c["sel_sig_rot"]) ** 2
                log.append((ci, ii, cost, sel))
                if best is None or sel < best[0]:
                    best = (sel, xa, Rh, ci, ii)
        self.debug[k] = (best[3], best[4], log)
        if seen:
            self.prev_Rh[k] = best[2]
        x = x.copy()
        x[idx] = best[1]
        conf = max(w_el, w_wr, float(seen))
        return x, conf, best[2]

    # ---------------------------------------------------------------- hands
    def _fingers(self, x, k, hand):
        s, c = self.s, self.cfg
        idx = self.i_fing_fit[k]
        hj = self.hand_j[k]
        H = hand["H"]
        Fo = frame3(H[0], H[5], H[17])
        obs = np.stack([unit(H[b] - H[a]) for a, b in HAND_BONES]) @ Fo  # in the observed hand frame
        base = self.base.copy()
        base[self.i_fing[k]] = x[self.i_fing[k]]
        pn = [n[2:] for n in np.array(s.params)[idx]]
        prior = self.relax[k][[PARAMS.index(n) for n in pn]].copy()
        psig = np.full(len(idx), c["sig_finger_prior"])
        for q, n in enumerate(pn):
            if n in c["finger_prior"]:
                prior[q], psig[q] = c["finger_prior"][n]

        fk = self._fkp(base, idx, hj)

        def res(Xb):
            _, X = fk(Xb)
            P = X[:, hj]
            Fm = frame3(P[:, 0], P[:, 5], P[:, 17])
            d = np.stack([unit(P[:, b] - P[:, a]) for a, b in HAND_BONES], 1)  # (B, nb, 3)
            dm = np.einsum("bni,bij->bnj", d, Fm)
            out = [((dm - obs) / c["sig_finger"]).reshape(len(Xb), -1), (Xb - prior) / psig]
            return np.concatenate(out, 1)
        xf, _ = solve(res, x[idx], self.lo[idx], self.hi[idx], iters=6)
        x = x.copy()
        x[idx] = xf
        return x

    def _fingers2d(self, x, k, hand):
        """Fingers from the 21 2D hand points (precise) with the 3D directions as a weak term: finger parameters plus
        a rigid alignment of the hand (rotation, translation, scale; discarded) so wrist errors stay out of the
        fingers; the joint limits decide which way a finger points in depth."""
        s, c = self.s, self.cfg
        idx = self.i_fing_fit[k]
        nf = len(idx)
        hj = self.hand_j[k]
        H, u = hand["H"], hand["u"]
        Fo = frame3(H[0], H[5], H[17])
        obs = np.stack([unit(H[b] - H[a]) for a, b in HAND_BONES]) @ Fo
        pn = [n[2:] for n in np.array(s.params)[idx]]
        prior = self.relax[k][[PARAMS.index(n) for n in pn]].copy()
        psig = np.full(nf, c["sig_finger_prior"])
        for q, n in enumerate(pn):
            if n in c["finger_prior"]:
                prior[q], psig[q] = c["finger_prior"][n]
        lo = np.r_[self.lo[idx], [-0.6] * 3, [-0.1] * 3, -0.3]
        hi = np.r_[self.hi[idx], [0.6] * 3, [0.1] * 3, 0.3]

        def rodrigues(w):
            th = np.linalg.norm(w, axis=-1, keepdims=True)[..., None]
            K = np.zeros(w.shape[:-1] + (3, 3))
            K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
            K = K - np.swapaxes(K, -1, -2)
            Kn = K / np.maximum(th, 1e-9)
            return np.eye(3) + np.sin(th) * Kn + (1 - np.cos(th)) * Kn @ Kn

        fk = self._fkp(x, idx, hj)

        def res(Xb):
            _, X = fk(Xb[:, :nf])
            P = self.cam(X[:, hj])  # (B, 21, 3) camera
            w0 = P[:, :1]
            Rc = rodrigues(Xb[:, nf:nf + 3])
            Pc = np.einsum("bij,bkj->bki", Rc, P - w0) * (2.0 ** Xb[:, nf + 6])[:, None, None] + w0 + Xb[:, None, nf + 3:nf + 6]
            r2 = ((project(Pc, self.fx) - u) / c["sig_finger_2d"]).reshape(len(Xb), -1)
            Pw = X[:, hj]
            Fm = frame3(Pw[:, 0], Pw[:, 5], Pw[:, 17])
            d = np.stack([unit(Pw[:, b] - Pw[:, a]) for a, b in HAND_BONES], 1)
            dm = np.einsum("bni,bij->bnj", d, Fm)
            r3 = ((dm - obs) / c["sig_finger_3d"]).reshape(len(Xb), -1)
            return np.concatenate([r2, r3, (Xb[:, :nf] - prior) / psig, Xb[:, nf:nf + 3] / 0.3], 1)
        x0 = np.r_[x[idx], np.zeros(7)]
        xf, _ = solve(res, x0, lo, hi, iters=8, rtol=self.cfg["rtol"])
        x = x.copy()
        x[idx] = xf[:nf]
        return x

    # ---------------------------------------------------------------- main
    def step(self, t, f):
        """One frame (recorder format, t in seconds) -> dict G, fingers, root, conf."""
        s = self.s
        # present fields only (recorder lists or detector arrays): presence is `key in f`
        f = {k: v for k, v in f.items() if v is not None and (not hasattr(v, "__len__") or len(v))}
        x = self.x.copy()
        conf = {}
        dt = 0.1 if self.prev_t is None else float(np.clip(t - self.prev_t, 1e-3, 1.0))
        self.prev_t = t
        decay = float(np.exp(-dt / self.cfg["tau_relax"]))
        if ("pose" in f) and ("pose2d" in f) or ("face" in f):
            x, ct = self._torso(f, x)
            conf.update(ct)
        states = self.cfg["states"]
        for k in "lr":
            hand = self._hand_obs(f, k)
            wtgt = ftgt = None
            if states:
                hand, wtgt, ftgt = self._state(t, f, k, hand)
            if ("pose" in f) and ("pose2d" in f):
                x, ca, _ = self._arm(f, x, k, hand, decay, wtgt)
            else:
                x[self.i_arm[k]] = self.hang[k]
                if wtgt is not None:
                    x[self.i_arm[k][I_WRIST]] = wtgt
                ca = 0.0
            conf[f"{k}_arm"] = ca
            # the wrist group's measurement is the fit's (hand seen) or the held / relaxing value: smooth either way
            conf[f"{k}_wrist"] = 1.0 if hand is not None else 0.7
            i = self.i_fing[k]
            if hand is not None:
                x = self._fingers2d(x, k, hand) if self.cfg["fingers_2d"] else self._fingers(x, k, hand)
                conf[f"{k}_hand"] = 1.0
                if states:  # the hand to hold if it goes
                    self.hs[k]["held_w"] = x[self.i_arm[k][I_WRIST]].copy()
                    self.hs[k]["held_f"] = x[i].copy()
            else:
                # held then relaxing (states), or relaxing from the last fingers toward the relaxed hand
                x[i] = ftgt if ftgt is not None else self.relax[k] + (x[i] - self.relax[k]) * decay
                conf[f"{k}_hand"] = 0.7
        self.x = x  # the fit's own state (next frame's initial guess)
        z = self._blend(t, x) if states else x
        xo = self.filt(t, z, conf) if self.filt else z
        out = self.output(xo, conf)
        out["state"] = {k: self.hs[k]["state"] for k in "lr"}
        return out

    # ---------------------------------------------------------------- tracking states
    def _state(self, t, f, k, hand):
        """Hand k's tracking state this frame -> (hand observation to use or None, wrist group target, fingers)."""
        c, hs = self.cfg, self.hs[k]
        w_wr, u_wr = self._wrist_vis(f, k)
        ok = hand is not None
        if ok and w_wr > 0.5 and np.linalg.norm(hand["u"][0] - u_wr) > c["gap_max"]:
            ok = False  # the hand landmarks sit far from the pose's wrist: a ghost or swapped hand
        if ok and hs["state"] != "tracked":  # regain hysteresis
            hs["t_back"] = t if hs["t_back"] is None else hs["t_back"]
            ok = t - hs["t_back"] >= c["regain_t"]
        if not ok and hand is None:
            hs["t_back"] = None
        thr = c["pose_off"] if hs["state"] == "pose" else c["pose_on"]
        new = "tracked" if ok else ("pose" if w_wr > thr else "lost")
        if new != hs["state"]:
            if hs["state"] == "tracked":
                hs["t_loss"] = t
            if new == "tracked":
                hs["t_back"] = None
            hs["state"], hs["switch"] = new, True
        if ok:
            return hand, None, None
        # hold the last tracked hand (relative to the forearm), after hold_max relax toward rest
        tl = t - hs["t_loss"] if hs["t_loss"] is not None else 0.0
        a = float(np.exp(-max(0.0, tl - c["hold_max"]) / c["tau_relax"]))
        hw = self.hang[k][I_WRIST]
        return None, hw + (hs["held_w"] - hw) * a, self.relax[k] + (hs["held_f"] - self.relax[k]) * a

    def _blend(self, t, x):
        """Source switches blend: the jump between the last measurement and this frame's fit (per hand: arm, wrist
        and fingers) decays with tau_blend. Applied to the filter's input only; the fit state stays the fit's."""
        z = x.copy()
        for k in "lr":
            hs = self.hs[k]
            idx = np.r_[self.i_arm[k], self.i_fing[k]]
            if hs.pop("switch", False) and self.meas is not None:
                # the decay starts at the last measurement's time: this frame already moves one step toward the
                # new source (otherwise every switch holds the old source for a frame: lag)
                hs["off"], hs["t_sw"] = self.meas[idx] - x[idx], self.meas_t
                hs["tau"] = self.cfg["tau_regain" if hs["state"] == "tracked" else "tau_blend"]
            if hs["off"] is not None:
                a = float(np.exp(-(t - hs["t_sw"]) / max(hs["tau"], 1e-3)))
                z[idx] = x[idx] + hs["off"] * a
                if a < 1e-3:
                    hs["off"] = None
        self.meas, self.meas_t = z, t
        return z

    def output(self, xo, conf=None):
        s = self.s
        R, X = s.fk(xo)
        G = np.stack([CAM @ R[j] @ s.rest_R[j].T for j in self.out_j])
        F = np.stack([xo[self.i_out_f[k]] for k in "lr"])
        root = CAM @ (X[s.j["root"]] / 100.0)
        return {"G": G, "fingers": F, "root": root, "x": xo, "conf": conf or {}}

    def run(self, rows):
        """Recorder-format rows -> times (T,), G (T, NJ, 3, 3), fingers (T, 2, NF), root (T, 3)."""
        self.reset()
        out = [self.step(r["t"] / 1000.0, r) for r in rows]
        return (np.array([r["t"] / 1000.0 for r in rows]), np.stack([o["G"] for o in out]),
                np.stack([o["fingers"] for o in out]), np.stack([o["root"] for o in out]))

    # set-up that needs the skeleton's rest hand
    @property
    def F_rest(self):
        if not hasattr(self, "_F_rest"):
            s = self.s
            self._F_rest = {}
            for k in "lr":
                P = s.rest_X[self.hand_j[k]]
                self._F_rest[k] = frame3(P[0], P[5], P[17])  # MHR world
        return self._F_rest

    @property
    def face_offset_T(self):
        """facepose's fitted face rotation -> the head joint's world rotation in camera axes (face.json's offset,
        calibrated on renders: R_face = Gh @ offset)."""
        if not hasattr(self, "_fo"):
            from ..paths import DATA
            f = self.bundle / "face.json" if self.bundle else DATA / "merger" / "calib" / "face.json"
            off = np.array(json.load(open(f))["offset"])
            self._fo = off.T
        return self._fo
