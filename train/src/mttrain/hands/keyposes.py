"""Hand-authored two-hand key poses, matched by eye to the owner's `hands-v1` recording (owner, 2026-11-25:
physics for hand-on-hand contact is unrealistic and no permissively licensed dataset has it).

    uv run python -m mttrain.hands.keyposes --out <dir> [--only id,id] [--no-render] [--write] [--cols 2]

The poses are authored in `keyposes_data.POSES` (finger shapes as curl fractions and spreads, hand placement as
direction, palm normal and one anchored hand point; the second hand of a contact relative to the first hand's
solved points). This module solves them on the reference body (MHR's template body, seated: both arms from the
`lap` rest), reports what the solve reached and how the hands touch, renders each pose from a camera like the
recording's webcam (plus a view from above) next to the source frame, and with `--write` stores everything in
`keyposes.json` next to this file. Source frames are read from $MT_DATA/m4/keyposes/frames/t<ms>.png (extracted
from the session video on demand, `--video`); frames and sheets never go into git.

Conventions (also in the JSON's `conventions`):
- Body frame: origin at the shoulder midpoint, axes (lat = the person's left, up, fwd = toward the camera), cm
  (`choreo._body_frame`). Vectors and points are [lat, up, fwd].
- A hand = finger parameters (`skeleton.PARAMS`, canonical left hand, radians; the right hand is the mirror
  image for the same values), `d` (wrist -> middle knuckle), `n` (palm normal: the side the fingers curl
  toward), `anchor` (MediaPipe hand point index, `skeleton.MP21`) and where that point is: `at` (body frame),
  or `rel`: the other hand's solved point `to` plus `offset`. With `frame: "hand"`, `d`, `n` and `offset` of a
  relative hand are in the other hand's own axes (d, t toward the thumb, n) instead of the body frame.
- `contacts`: [side, point, side, point] pairs that touch (or `gap_cm` apart) in the source frame.
- `touch`: [side, finger, other side, other hand's point, cm]: after the arms are solved, that finger is bent the
  little it takes to bring its tip that far from the other hand's point (`Author.touch`); the stored finger
  parameters are the result.
These fields are exactly `pairs.PairChoreo` key specs (q, d, n, anchor, at): `specs(pose, frame)` returns them
(relative hands as `follow` functions), so the choreography can solve the poses on any body and blend between
them. `mhr` holds the solved arm and finger parameters on the reference body.

Diagnostics per pose: deepest capsule overlap between the arms (`collide`), skin distance between the hands on
MHR's mesh (deepest penetration and the gap at each declared contact), anchor miss, palm direction miss, wrist
flexion/deviation. CPU + Blender: use tools/guarded-run.sh.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from mtcore.landmarks import LandmarkModel
from mtcore.mhr import limits, load, positions, skeleton_state
from mtcore.paths import REPO_ROOT

from .. import choreo
from ..seated import seat
from . import pairs
from .pairs import PairChoreo, best_elbow, hand_axes, wrist_angles
from .skeleton import FINGERS, MP21, PARAMS

JSON_PATH = Path(__file__).with_name("keyposes.json")
DATA = Path(os.environ.get("MT_DATA", REPO_ROOT / "data")) / "m4" / "keyposes"
BLENDER_SCRIPT = REPO_ROOT / "tools" / "render" / "render_blender.py"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SESSION = "2026-11-12T21-56-29-session"
P = {p: k for k, p in enumerate(PARAMS)}

# The review camera, in the body frame (cm): like the recording's webcam (in front, a little above the
# shoulders, looking slightly down). Distance and height set so MHR's template shoulders land where the owner's
# do in the recording; the distance (with the focal length) so that hands in front of the chest come out as large
# against the shoulders as the owner's (MediaPipe pose at 63 s: shoulders 0.41 of the image width apart, at 0.48 of its height, 37 px right of the centre).
CAM_POS = np.array([-5.0, 18.7, 95.0])
CAM_LOOK = np.array([-5.0, -2.0, 0.0])
CAM_FX = 1.13  # focal length / image width
W, H = 640, 480
ROUNDS = 8  # IK rounds per hand
TOUCH_PASSES = 3
STEEPLE_PASSES = 3
SEED_RETRY = 1.5  # anchor miss (cm) + 0.1 x direction and palm miss (deg) above which more IK starts are tried
# what `Author.touch` may move per finger ({f}: the finger's name)
TOUCH_FREE = {"finger": ("{f}1_rz", "{f}1_ry", "{f}2_rz"), "thumb": ("thumb0_ry", "thumb0_rz", "thumb1_ry", "thumb1_rz")}
# thumb solve (`Author.solve_thumb`): free parameters, their relaxed values, stiffness and lower bounds
THUMB_FREE = ("thumb0_ry", "thumb0_rz", "thumb1_ry", "thumb1_rz", "thumb2_rz", "thumb3_rz")
THUMB_NATURAL = np.array([0.0, 0.0, 0.0, 0.1, 0.15, 0.15])
THUMB_STIFF = np.array([0.15, 0.15, 0.8, 0.8, 1.5, 1.5])
THUMB_LO = np.array([-1.0, -1.0, -0.5, -0.05, 0.0, 0.0])
CLAVICLE_W = 30.0  # pull of the clavicle to its rest, relative to the other arm parameters' pull to the start


def _unit(v):
    return v / np.linalg.norm(v)


def camera_axes(pos=CAM_POS, look=CAM_LOOK):
    """Camera rows (image right, image down, forward) in body-frame coordinates."""
    f = _unit(look - pos)
    up = np.array([0.0, 1.0, 0.0])
    dn = -_unit(up - (up @ f) * f)
    return np.stack([np.cross(dn, f), dn, f])


def px(u, v, fwd):
    """The body-frame point (lat, up, fwd) seen at pixel (u, v) of the 640x480 review camera at forward
    coordinate `fwd` cm: hand positions read off the source frame."""
    R = camera_axes()
    ray = R[2] + (u - W / 2) / (CAM_FX * W) * R[0] + (v - H / 2) / (CAM_FX * W) * R[1]
    s = (fwd - CAM_POS[2]) / ray[2]
    return tuple(np.round(CAM_POS + s * ray, 2).tolist())


def project(p):
    """Body-frame points (..., 3) -> pixels (..., 2) of the review camera."""
    R = camera_axes()
    c = (np.asarray(p, float) - CAM_POS) @ R.T
    return np.stack([W / 2 + CAM_FX * W * c[..., 0] / c[..., 2], H / 2 + CAM_FX * W * c[..., 1] / c[..., 2]], -1)


# --- finger shapes -------------------------------------------------------------------------------
def fingers(index=(0, 0, 0), middle=(0, 0, 0), ring=(0, 0, 0), pinky=(0, 0, 0), spread=(0, 0, 0, 0), thumb=None,
            roll=(0, 0, 0, 0)):
    """Authoring shorthand -> {param: rad}. Per finger (knuckle, middle joint, end joint) curl as a fraction of
    the joint's range (1 = MHR's flexion limit, -1 = its extension limit); `spread` per finger in rad (positive =
    toward the thumb); `thumb` = (thumb0_ry, thumb0_rz, thumb1_rx, thumb1_ry, thumb1_rz, thumb2_rz, thumb3_rz)
    in rad, or ("target", along, thumbward, palmward) cm in the hand frame / ("touch", point, along, thumbward,
    palmward) for the thumb tip (solved by `motion.HandMotion.solve_thumb` in `Author.q`)."""
    return dict(curl=dict(index=index, middle=middle, ring=ring, pinky=pinky), spread=spread, thumb=thumb, roll=roll)


def hand(f, d, n, anchor=0, at=None, rel=None, to=None, offset=(0, 0, 0), frame="body", elbow=None):
    h = dict(fingers=f, d=list(d), n=list(n), anchor=anchor)
    if rel is None:
        h["at"] = list(at)
    else:
        h.update(rel=rel, to=anchor if to is None else to, offset=list(offset), frame=frame)
    if elbow is not None:
        h["elbow"] = list(elbow)  # preferred elbow position, body frame (the arm's free swivel)
    return h


class Author:
    """Solves key poses on the reference body and measures them."""

    def __init__(self):
        self.ch = ch = load()
        self.pn = pn = list(ch.parameter_transform.names)
        self.jn = jn = list(ch.skeleton.joint_names)
        self.lm = LandmarkModel(ch, skeleton_state(ch, np.zeros(len(pn))))
        self.pc = pc = PairChoreo(ch, self.lm, pn, limits())
        rng = np.random.default_rng(0)
        pc.set_body(np.zeros(len(pn)))
        m = seat(rng, pn, np.zeros((3, len(pn))), 30.0, limits(), force_rest=("lap", "lap"), moves=False)[1]
        pairs.still_head(m[None], pn)
        self.m0 = pc.fix_rest(m)
        self.X = self.lm(skeleton_state(ch, self.m0)[None])[0]
        pc.set_pose(self.m0)
        self.sh, self.lat, self.up, self.fwd = choreo._body_frame(self.X)
        self.B = np.stack([self.lat, self.up, self.fwd])
        pc._body = (self.sh, self.lat, self.up, self.fwd)
        dom = np.asarray(ch.skin_weights.index)[np.arange(len(ch.skin_weights.index)), np.asarray(ch.skin_weights.weight).argmax(1)]
        names = np.array(jn)[dom]
        parts = ("wrist", "thumb", "index", "middle", "ring", "pinky")
        self.hand_verts = {s: np.array([k for k, n_ in enumerate(names) if n_.startswith(f"{s}_") and n_[2:].startswith(parts)])
                           for s in "lr"}

    # --- conversions -----------------------------------------------------------------------------
    def world(self, p):
        return self.sh + np.asarray(p, float) @ self.B

    def body(self, p):
        return (np.asarray(p, float) - self.sh) @ self.B.T

    def q(self, f):
        """Finger shorthand (`fingers`) or a full {param: rad} dict -> finger parameters (27,)."""
        hm = self.pc.hm
        if isinstance(f, str):  # a gesture of `motion.GESTURES`: its fingers, the thumb solved again (`solve_thumb`)
            from .motion import GESTURES
            q, t = hm.library[f].copy(), GESTURES[f]["thumb"]
            q[:7] = 0.0
            if t[0] == "target":
                return self.solve_thumb(q, hm._to_hand(t[1:4]))
            return self.solve_thumb(q, hm.fk.points(q)[t[1]] + (np.asarray(t[2:5]) / 100.0) @ hm.R)
        if "curl" not in f:
            return np.array([f[p] for p in PARAMS], float)
        q = np.zeros(len(PARAMS))
        for name, fr in f["curl"].items():
            hm._curl(q, name, fr)
        for name, s, r in zip(FINGERS, f["spread"], f["roll"]):
            q[P[f"{name}1_ry"]] = s
            q[P[f"{name}1_rx"]] = r
        t = f["thumb"]
        if t is None:
            t = ("target", 9.0, 7.0, 1.5)
        if t[0] == "target":
            q = self.solve_thumb(q, hm._to_hand(t[1:4]))
        elif t[0] == "touch":
            pts = hm.fk.points(q)
            q = self.solve_thumb(q, pts[t[1]] + (np.asarray(t[2:5]) / 100.0) @ hm.R)
        else:
            q[:7] = t
        clipped = np.clip(q, hm.lo, hm.hi)
        if np.abs(clipped - q).max() > 1e-6:
            bad = {PARAMS[k]: (round(float(q[k]), 2), round(float(clipped[k]), 2)) for k in np.nonzero(np.abs(clipped - q) > 1e-6)[0]}
            raise ValueError(f"finger parameters beyond MHR's limits (asked, limit): {bad}")
        return q

    def solve_thumb(self, q, target):
        """Thumb parameters of q (27,) putting the thumb tip at `target` (MHR world metres of the canonical hand,
        as `motion.HandMotion.solve_thumb`), moving at the anatomically right joint: the base (carpometacarpal:
        thumb0_ry palmar abduction / opposition, thumb0_rz radial abduction / folding across the palm) does the
        reaching; thumb1 (same joint, fine direction) moves less, and the two outer joints (thumb2 = MCP, thumb3 =
        IP) stay slightly flexed and never bend back. `motion`'s solver reaches far targets by bending MCP and IP
        back to their limits with the base still (owner, 2026-11-25: thumb bends looked unnatural)."""
        from scipy.optimize import least_squares
        hm = self.pc.hm
        idx = [P[n_] for n_ in THUMB_FREE]
        lo = np.maximum(hm.lo[idx], THUMB_LO)
        hi = hm.hi[idx]
        x0 = np.clip(THUMB_NATURAL, lo + 1e-3, hi - 1e-3)

        def res(x):
            qq = q.copy()
            qq[idx] = x
            return np.concatenate([100.0 * (hm.fk.points(qq)[4] - target), THUMB_STIFF * (x - THUMB_NATURAL)])

        def jac(x):
            r0 = res(x)
            J = np.empty((len(r0), len(x)))
            for k in range(len(x)):
                e = np.zeros(len(x))
                e[k] = 1e-3 if x[k] + 1e-3 <= hi[k] else -1e-3
                J[:, k] = (res(x + e) - r0) / e[k]
            return J
        out = q.copy()
        out[idx] = least_squares(res, x0, jac=jac, bounds=(lo, hi), max_nfev=100).x
        out[P["thumb1_rx"]] = 0.0
        return out

    def points(self, m, side):
        Pm = positions(self.ch, m[None].astype(np.float32))[0]
        return Pm[self.pc.hm.fk.mp21[side]], Pm[self.jn.index(f"{side}_lowarm")], Pm[self.jn.index(f"{side}_uparm")]

    # --- solve -----------------------------------------------------------------------------------
    def ik(self, m, side, tg):
        """One IK step of arm `side` from pose m toward position targets tg (`pairs.PairChoreo.constraints`). As
        `choreo._solve`, but the pull back to the starting pose (which stops a single call about 2 cm short; the
        caller repeats it) is replaced for the clavicle by a strong pull to its rest: left free, the solver
        shrugs the shoulder to its limit to reach an elbow target computed for the resting shoulder."""
        import pymomentum.solver as S
        import torch
        pn, jn = self.pn, self.jn
        names = {f"{side}_{k}" for k in pairs.ARM_KEYS}
        active = torch.tensor([n_ in names for n_ in pn])
        ref = np.array(m, np.float64)
        w = active.float()
        for k, n_ in enumerate(pn):
            if n_ in names and "clavicle" in n_:
                ref[k], w[k] = self.m0[k], CLAVICLE_W
        mp = S.solve_ik(self.ch, active, torch.tensor(np.asarray(m)[None], dtype=torch.float32),
                        [S.ErrorFunctionType.Position, S.ErrorFunctionType.Limit, S.ErrorFunctionType.Motion],
                        torch.tensor([1.0, 1.0, 0.02]), choreo._options(100),
                        position_cons_parents=torch.tensor([jn.index(j) for j, _, _, _ in tg], dtype=torch.int32),
                        position_cons_offsets=torch.zeros(len(tg), 3),
                        position_cons_weights=torch.tensor([w_ for _, _, w_, _ in tg], dtype=torch.float32),
                        position_cons_targets=torch.tensor(np.stack([p_ for _, p_, _, _ in tg])[None], dtype=torch.float32),
                        motion_targets=torch.tensor(ref[None], dtype=torch.float32), motion_weights=w)
        return mp.detach().numpy()[0].astype(np.float64)

    def resolve(self, h, acts):
        """Hand entry -> world (d, n, at) with relative hands resolved against the solved hands `acts`."""
        if "rel" in h:
            other = acts[h["rel"]]
            A = np.stack(hand_axes(other, h["rel"])) if h.get("frame") == "hand" else self.B
            return np.asarray(h["d"], float) @ A, np.asarray(h["n"], float) @ A, other[h["to"]] + np.asarray(h["offset"], float) @ A
        return np.asarray(h["d"], float) @ self.B, np.asarray(h["n"], float) @ self.B, self.world(h["at"])

    def steeple(self, spec, delta):
        """The owner's steeple construction (2026-11-25) -> {side: hand entry}. Start: both hands spread, pressed
        flat against each other at the midplane (normal: lat), fingers along `u` (in the plane), mirror images.
        Then the hand roots are pulled apart: each hand tilts by `tilt` deg about its knuckle line, away from the
        plane at the wrist, and may turn by `yaw` deg about its palm normal and `roll` deg about its own
        direction, while every fingertip stays on the midplane (so each tip meets its mirror image): the finger
        that reaches least far at the base shape (+ `curl` rad at the knuckle) sets how far the wrist is from
        the plane, the others bend at the knuckle (half as much at the middle joint, 0.3 at the end joint) until
        their tips are on the plane too; the thumb is brought there from its base joint. `delta` (cm per finger):
        tip joint to the plane (skin meets skin). `release`: {finger: (curl fractions, spread)} set afterwards
        (index fingers lifted). `anchor` tip at `at` (body frame; its lat is the midplane)."""
        pc, hm = self.pc, self.pc.hm
        u = _unit(np.array([0.0, spec["u"][1], spec["u"][2]]))
        d0, n0 = u, np.array([-1.0, 0.0, 0.0])
        t0 = np.cross(n0, d0)

        def frame(tilt, yaw, roll):
            a, y, r = np.radians(tilt), np.radians(yaw), np.radians(roll)
            d1, n1 = np.cos(a) * d0 + np.sin(a) * n0, np.cos(a) * n0 - np.sin(a) * d0
            d2, t2 = np.cos(y) * d1 + np.sin(y) * t0, np.cos(y) * t0 - np.sin(y) * d1
            n3 = np.cos(r) * n1 + np.sin(r) * t2
            return d2, n3, np.stack([d2, np.cross(n3, d2), n3])
        q0 = self.q(spec["base"])
        tip = pairs.TIP
        tilt, yaw, roll = (spec.get(k, 0.0) for k in ("tilt", "yaw", "roll"))
        if spec.get("level_fingers"):
            # owner 2026-11-25 (steeple_high): fingers extended (no finger tucked in) AND the thumbs meeting: try
            # hand orientations (yaw within +-20 deg of the spec, roll within +-45) and keep the one whose finished
            # construction needs the least knuckle bend of the middle, ring and little fingers and leaves the
            # thumbs the least short of the plane
            best = None
            rlo, rhi = spec.get("roll_range", (-45, 45))
            tilts = spec.get("tilt_range", (tilt, tilt))
            for tt in np.arange(tilts[0], tilts[1] + 0.1, 4.0):
              for yy in np.arange(yaw - 20, yaw + 20.1, 5.0):
                for rr in np.arange(rlo, rhi + 0.1, 5.0):
                    h_, i_ = self.steeple({**spec, "tilt": float(tt), "yaw": float(yy), "roll": float(rr), "level_fingers": False}, delta)
                    b = i_["knuckle_bend_rad"]
                    c = sum(abs(b[f]) for f in ("middle", "ring", "pinky")) + 3.0 * max(0.0, i_["thumb_short_cm"]) \
                        + 0.005 * abs(yy - yaw) + 0.002 * abs(rr)
                    if best is None or c < best[0]:
                        best = (c, h_, {**i_, "level": {"tilt": float(tt), "yaw": float(yy), "roll": float(rr)}})
            return best[1], best[2]
        d2, n3, A = frame(tilt, yaw, roll)
        reach = lambda q, f: -float((pc.offsets(q, "l")[tip[f]] @ A)[0])  # how far the tip is from the wrist toward the plane

        def bent(q, f, x):
            qq = q.copy()
            for k, w_ in ((1, 1.0), (2, 0.5), (3, 0.3)):
                j = P[f"{f}{k}_rz"]
                qq[j] = np.clip(q[j] + w_ * x, hm.lo[j], hm.hi[j])
            return qq
        used = [f for f in FINGERS if f not in spec.get("free", ())]
        q = q0.copy()
        for f in used:
            q = bent(q, f, spec.get("curl", 0.0))
        rs = [reach(q, f) + delta[f] for f in used]
        # wrist to plane: set by the finger reaching least far (default: the longer fingers bend to meet), or by the
        # mean reach (`reach="mean"`, owner 2026-11-25 on steeple_high: the middle and ring fingers stay extended;
        # longer fingers bend a little, shorter ones straighten a little)
        # or by the anchor finger itself (`reach="anchor"`: the hands are placed by the anchor's contact, so a wrist
        # distance the anchor can't reach would push the other fingers through each other)
        S = (float(np.mean(rs)) if spec.get("reach") == "mean" else
             reach(q, spec["anchor"]) + delta[spec["anchor"]] if spec.get("reach") == "anchor" else min(rs))
        xs = np.linspace(-0.6, 1.3, 96)
        for f in used:
            miss = np.array([abs(reach(bent(q, f, x), f) + delta[f] - S) for x in xs])
            ok = np.nonzero(miss < miss.min() + 0.03)[0]
            q = bent(q, f, xs[ok[int(np.argmin(np.abs(xs[ok])))]])  # the solution closest to the base shape
        if "thumb" not in spec.get("free", ()):
            from scipy.optimize import least_squares
            idx = [P[n_] for n_ in THUMB_FREE]
            lo, hi = np.maximum(hm.lo[idx], THUMB_LO), hm.hi[idx]

            def res(x):
                qq = q.copy()
                qq[idx] = x
                return np.concatenate([[spec.get("thumb_w", 8.0) * (reach(qq, "thumb") + delta["thumb"] - S)], THUMB_STIFF * (x - THUMB_NATURAL)])
            q[idx] = least_squares(res, np.clip(q[idx], lo + 1e-3, hi - 1e-3), bounds=(lo, hi), diff_step=1e-2, max_nfev=60).x
        for f, (fr, sp) in spec.get("release", {}).items():
            hm._curl(q, f, fr)
            q[P[f"{f}1_ry"]] = sp
        fq = {p_: float(v) for p_, v in zip(PARAMS, q)}
        k = tip[spec["anchor"]]
        at = np.array(spec["at"], float) + np.array([delta[spec["anchor"]], 0.0, 0.0])
        slide = np.asarray(spec.get("slide", 0.0)) * u  # rubbing: the hands shifted against each other in the plane
        apart = np.array([spec.get("apart", 0.0), 0.0, 0.0])  # clap, open phase: the finished hands moved apart
        mirror = lambda v: [-float(v[0]), float(v[1]), float(v[2])]
        hands = {"l": dict(fingers=fq, d=d2.tolist(), n=n3.tolist(), anchor=k, at=(at - slide / 2 + apart / 2).tolist()),
                 "r": dict(fingers=fq, d=mirror(d2), n=mirror(n3), anchor=k, rel="l", to=k,
                           offset=(np.array([-2 * delta[spec["anchor"]], 0.0, 0.0]) + slide - apart).tolist(), frame="body")}
        if "elbow" in spec:
            hands["l"]["elbow"], hands["r"]["elbow"] = list(spec["elbow"]), mirror(spec["elbow"])
        bends = {f: round(float(q[P[f"{f}1_rz"]] - q0[P[f"{f}1_rz"]]), 3) for f in FINGERS}
        short = S - (reach(q, "thumb") + delta["thumb"])
        info = {"wrist_to_plane_cm": round(S, 2), "wrists_apart_cm": round(2 * S, 2), "knuckle_bend_rad": bends,
                "thumb_short_cm": round(float(short), 2)}
        return hands, info

    def solve(self, pose, seed=None):
        """`_solve` after building the hands of a `steeple` pose; its fingertip distances to the midplane are
        corrected by the skin gaps measured at the tips. -> (model parameters, diagnostics, pose with its hands)."""
        if "steeple" not in pose:
            return (*self._solve(pose, seed), pose)
        delta = {f: pose["steeple"].get("delta", 0.4) for f in ("thumb",) + FINGERS}
        for it in range(pose["steeple"].get("passes", STEEPLE_PASSES)):
            hands, info = self.steeple(pose["steeple"], delta)
            full = {**pose, "hands": hands}
            m, diag = self._solve(full, seed)
            diag["steeple"] = {**info, "delta_cm": {f: round(v, 2) for f, v in delta.items()}}
            for c in diag.get("contacts", []):
                f = c["a"].split(":")[1].replace("_null", "")
                if f in delta and c["a"].endswith("_null") and np.isfinite(c["skin_gap_cm"]):
                    delta[f] = float(np.clip(delta[f] - 0.5 * (c["skin_gap_cm"] - c["want_gap_cm"]), 0.1, pose["steeple"].get("delta_max", 1.6)))
        return m, diag, full

    def _solve(self, pose, seed=None):
        """-> (model parameters (P,), diagnostics dict). seed (P,): a solved pose whose arms the IK also starts
        from (`seed` of a pose: the id of a similar pose; from the rest alone the solver can end in a flipped wrist)."""
        pc = self.pc
        m = self.m0.copy()
        acts, diag = {}, {}
        hands = pose["hands"]
        for side in sorted(hands, key=lambda s: "rel" in hands[s]):
            h = hands[side]
            q = self.q(h["fingers"])
            d, n, at = self.resolve(h, acts)
            n = _unit(n - (n @ _unit(d)) * _unit(d))
            m[pc.fing[side]] = q
            seeds = [m]
            other = "r" if side == "l" else "l"
            if seed is not None:
                mm = m.copy()
                mm[pc.arm[side]] = seed[pc.arm[side]]
                seeds.append(mm)
            if other in acts:  # the other arm's solution mirrored: the start for (near-)symmetric poses
                mm = m.copy()
                mm[pc.arm[side]] = m[pc.arm[other]]
                seeds.append(mm)
            best = None
            ang = lambda a_, b_: float(np.degrees(np.arccos(np.clip(_unit(a_) @ _unit(b_), -1, 1))))
            k_seed = 0
            while k_seed < len(seeds):
                target, sol = at.copy(), seeds[k_seed]
                k_seed += 1
                for it in range(ROUNDS):
                    S = self.points(sol, side)[2]  # the shoulder moves with the clavicle: the elbow follows it
                    pts = pc.place(q, side, d, n, h["anchor"], target)
                    hd, ht, hn = hand_axes(pts, side)
                    pref = self.world(h["elbow"]) if "elbow" in h else None
                    el = best_elbow(S, pts[0], hd, ht, hn, pc.upper_arm, pc.forearm, self.up, self.fwd, body=pc.caps_now,
                                    mesh=pc.mesh, elbow_pref=pref)
                    tg = pc.constraints(side, pts, h["anchor"], el[0] if el is not None else None)
                    sol = self.ik(sol, side, tg)
                    act, elbow, _ = self.points(sol, side)
                    miss = act[h["anchor"]] - at
                    if it >= 3:  # once the arm has settled: close what is left of the anchor's miss
                        target = target - miss
                ad, _, an = hand_axes(act, side)
                score = float(np.linalg.norm(miss)) + 0.1 * ang(ad, d) + 0.1 * ang(an, n)
                if best is None or score < best[0]:
                    best = (score, sol, act, elbow, miss, el)
                if k_seed == len(seeds) and best[0] > SEED_RETRY and len(seeds) < 12:
                    # still far off (usually a flipped wrist): starts with the arm twisted other ways
                    for lt in (-1.8, -0.9, 0.0, 0.8):
                        for ut in (-0.8, 0.3, 1.3):
                            mm = m.copy()
                            mm[self.pn.index(f"{side}_lowarm_twist")] = lt
                            mm[self.pn.index(f"{side}_uparm_twist")] = ut
                            mm[self.pn.index(f"{side}_elbow_bend")] = 1.2
                            seeds.append(mm)
            _, sol, act, elbow, miss, el = best
            m[pc.arm[side]] = sol[pc.arm[side]]
            acts[side] = act
            ad, _, an = hand_axes(act, side)
            flex, dev = wrist_angles(elbow, act, side)
            diag[side] = dict(anchor_miss_cm=round(float(np.linalg.norm(miss)), 2), dir_miss_deg=round(ang(ad, d), 1),
                              palm_miss_deg=round(ang(an, n), 1), wrist_flex_deg=round(float(flex), 1),
                              wrist_dev_deg=round(float(dev), 1),
                              clavicle=[round(float(sol[self.pn.index(f"{side}_clavicle_{a}")]), 2) for a in ("ry", "rz")], elbow="none reachable with an anatomical wrist" if el is None else "ok")
        if pose.get("touch"):
            # the tip distance that makes skin meet skin depends on how the fingers meet (pad on pad, tip on tip):
            # the authored distances are corrected by the skin gap measured at the matching declared contact
            touches = [list(t) for t in pose["touch"]]
            for _ in range(TOUCH_PASSES):
                diag["touch"] = self.touch(m, touches)
                acts = {s_: self.points(m, s_)[0] for s_ in acts}
                gaps = {(c["a"], c["b"]): c for c in self.measure(m, pose, acts).get("contacts", [])}
                for t in touches:
                    ka, kb = f"{t[0]}:{MP21[pairs.TIP[t[1]]]}", f"{t[2]}:{MP21[t[3]]}"
                    c = gaps.get((ka, kb)) or gaps.get((kb, ka))
                    if c is not None and np.isfinite(c["skin_gap_cm"]) and abs(diag["touch"][f"{t[0]}:{t[1]}~{t[2]}:{MP21[t[3]]}"]) < 0.2:
                        t[4] = max(0.2, t[4] - (c["skin_gap_cm"] - c["want_gap_cm"]))
            diag["touch_dist_cm"] = {f"{t[0]}:{t[1]}": round(t[4], 2) for t in touches}
        diag.update(self.measure(m, pose, acts))
        return m, diag

    def touch(self, m, touches, rounds=4, stiff=0.4):
        """Fingers bent the little that makes them touch (in place): for each (side, finger, other side, other
        hand's point, distance cm) the finger's knuckle (flexion, spread; the thumb: its base and middle joints)
        is moved, staying close to the authored shape, until its tip is `distance` from the other hand's point.
        The arms stay. -> what is left of each miss (cm)."""
        from scipy.optimize import least_squares
        pc, lim = self.pc, limits()
        tip = dict(pairs.TIP)
        left = {}
        for _ in range(rounds):
            for sa, fa, sb, kb, dist in touches:
                names = TOUCH_FREE["thumb" if fa == "thumb" else "finger"]
                idx = np.array([self.pn.index(f"{sa}_{n_.format(f=fa)}") for n_ in names])
                lo = np.array([lim[self.pn[k]][0] for k in idx])
                hi = np.array([lim[self.pn[k]][1] for k in idx])
                x0 = np.clip(m[idx], lo + 2e-3, hi - 2e-3)
                goal = self.points(m, sb)[0][kb]
                jt = pc.hm.fk.mp21[sa][tip[fa]]

                def res(x):
                    mm = m.copy()
                    mm[idx] = x
                    t = positions(self.ch, mm[None].astype(np.float32))[0][jt]
                    return np.concatenate([[np.linalg.norm(t - goal) - dist], stiff * (x - x0)])

                def jac(x):
                    r0 = res(x)
                    J = np.empty((len(r0), len(x)))
                    for k in range(len(x)):
                        e = np.zeros(len(x))
                        e[k] = 1e-3 if x[k] + 1e-3 <= hi[k] else -1e-3
                        J[:, k] = (res(x + e) - r0) / e[k]
                    return J
                sol = least_squares(res, x0, jac=jac, bounds=(lo, hi), max_nfev=40)
                m[idx] = sol.x
                left[f"{sa}:{fa}~{sb}:{MP21[kb]}"] = round(float(res(sol.x)[0]), 2)
        return left

    def measure(self, m, pose, acts):
        """Contact and interpenetration measures of pose m (P,)."""
        pc, out = self.pc, {}
        col = pc.collider
        Pm = positions(self.ch, m[None].astype(np.float32))
        (la, lb, lr), (ra, rb, rr) = col.l, col.r
        from .collide import seg_dist
        ov = lr[:, None] + rr[None, :] - seg_dist(Pm[:, la, None], Pm[:, lb, None], Pm[:, None, ra], Pm[:, None, rb])[0]
        ov[-1, -1] -= 2.0
        i, j = np.unravel_index(int(np.argmax(ov)), ov.shape)
        short = lambda seg: f"{seg[0][2:]}-{seg[1][2:]}"
        out["capsule_overlap_cm"] = round(float(ov[i, j]), 2)
        out["capsule_pair"] = f"l {short(col.L[i])} / r {short(col.R[j])}"
        out["body_overlap_cm"] = round(float(col.penetration(m[None])[1][0]), 2)
        if len(acts) == 2:
            V = np.asarray(self.ch.skin_points(skeleton_state(self.ch, m[None]).astype(np.float32)))[0].astype(np.float64)
            pc.mesh_stack.set_pose(m, sides=("r",))  # the body and the left arm: the surface the right hand meets
            vr = V[self.hand_verts["r"]]
            dist = pc.mesh_stack.distance(vr)
            out["skin_min_cm"] = round(float(dist.min()), 2)  # < 0: the right hand's skin inside the left hand (or body)
            out["skin_inside_frac"] = round(float((dist < -0.1).mean()), 3)
            deep = vr[int(np.argmin(dist))]
            out["skin_min_at"] = "r:" + MP21[int(np.argmin(np.linalg.norm(acts["r"] - deep, axis=1)))] + " / l:" + \
                MP21[int(np.argmin(np.linalg.norm(acts["l"] - deep, axis=1)))]
            gaps = []
            for c in pose.get("contacts", []):
                (sa, ka, sb, kb), want = c[:4], (c[4] if len(c) > 4 else 0.0)
                rk = ka if sa == "r" else kb
                near = np.linalg.norm(vr - acts["r"][rk], axis=1) < 2.2
                lk = kb if sa == "r" else ka
                near &= np.linalg.norm(vr - acts["l"][lk], axis=1) < 4.5
                g = float(dist[near].min()) if near.any() else float("nan")
                gaps.append(dict(a=f"{sa}:{MP21[ka]}", b=f"{sb}:{MP21[kb]}", want_gap_cm=want, skin_gap_cm=round(g, 2),
                                 joint_dist_cm=round(float(np.linalg.norm(acts[sa][ka] - acts[sb][kb])), 2)))
            out["contacts"] = gaps
        return out

    # --- output ----------------------------------------------------------------------------------
    def record(self, pose, m, diag):
        """The JSON entry of a solved pose."""
        hands = {}
        for side, h in pose["hands"].items():
            e = {k: v for k, v in h.items() if k != "fingers"}
            e["fingers"] = {p: round(float(v), 4) for p, v in zip(PARAMS, m[self.pc.fing[side]])}
            hands[side] = e
        names = [self.pn[k] for s in pose["hands"] for k in list(self.pc.arm[s]) + list(self.pc.fing[s])]
        return dict(id=pose["id"], label=pose["label"], segment=pose["segment"], t_ms=pose["t_ms"], match=pose["match"],
                    notes=pose.get("notes", ""), hands=hands,
                    contacts=[dict(a=[c[0], c[1]], b=[c[2], c[3]], gap_cm=(c[4] if len(c) > 4 else 0.0)) for c in pose.get("contacts", [])],
                    touch=[list(t) for t in pose.get("touch", [])], seed=pose.get("seed"),
                    steeple={k: v for k, v in pose["steeple"].items() if k != "base"} if "steeple" in pose else None,
                    mhr={n_: round(float(m[self.pn.index(n_)]), 4) for n_ in names}, diagnostics=diag)

    def verts(self, m):
        return np.asarray(self.ch.skin_points(skeleton_state(self.ch, m[None]).astype(np.float32)))[0] / 100.0


def specs(pose, frame):
    """A stored pose (JSON entry) -> `pairs.PairChoreo._solve` key specs {side: (q, d, n, anchor, at) or follow
    function} for a body with frame (shoulder midpoint, lat, up, fwd), cm."""
    sh, lat, up, fwd = frame
    B = np.stack([lat, up, fwd])
    out = {}
    for side, h in pose["hands"].items():
        q = np.array([h["fingers"][p] for p in PARAMS])
        if "rel" not in h:
            out[side] = (q, np.asarray(h["d"]) @ B, np.asarray(h["n"]) @ B, h["anchor"], sh + np.asarray(h["at"]) @ B)
            continue

        def follow(act, h=h, q=q):
            other = act[h["rel"]]
            A = np.stack(hand_axes(other, h["rel"])) if h.get("frame") == "hand" else B
            return (q, np.asarray(h["d"]) @ A, np.asarray(h["n"]) @ A, h["anchor"], other[h["to"]] + np.asarray(h["offset"]) @ A)
        out[side] = follow
    return out


def load_poses(path=JSON_PATH):
    return json.loads(Path(path).read_text())["poses"]


CONVENTIONS = {
    "body_frame": "origin shoulder midpoint; axes [lat (the person's left), up, fwd (toward the camera)]; cm",
    "fingers": "MHR finger parameters (rad) of the canonical left hand, mttrain.hands.skeleton.PARAMS; the right hand "
               "is the mirror image for the same values",
    "hand": "d = wrist -> middle knuckle direction, n = palm normal (the side the fingers curl toward), anchor = "
            "MediaPipe hand point index placed at `at`; relative hands (`rel`): at = the other hand's solved point "
            "`to` + `offset`; frame 'hand': d, n and offset in the other hand's axes (d, t toward the thumb, n)",
    "mhr": "solved arm and finger model parameters on the reference body (MHR template body, all scales 0, seated)",
    "sides": "l / r = the person's left / right hand (the recording is not mirrored: the person's right hand is on "
             "the image's left)",
    "match": "empty: not graded by the author (2026-11-25: a separate reviewer grades the close-ups); notes say what was authored and changed",
    "steeple": "the construction a pose's hands were built by (`keyposes.Author.steeple`): hands pressed flat at the midplane, roots pulled apart (tilt, yaw, roll in deg), fingertips kept on the midplane",
}


# --- review sheet ------------------------------------------------------------------------------
def frame_png(t_ms, video):
    out = DATA / "frames" / f"t{t_ms:06d}.png"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t_ms / 1000:.3f}", "-i", str(video), "-frames:v", "1", str(out)], check=True)
    return out


def render(author, ms, out, name, pos, look, fx):
    """Poses ms (N, P) from a body-frame camera -> [png paths]."""
    R = camera_axes(np.asarray(pos, float), np.asarray(look, float)) @ author.B
    npz = out / f"{name}.npz"
    np.savez_compressed(npz, verts=np.stack([author.verts(m) for m in ms]).astype(np.float32),
                        faces=np.asarray(author.ch.mesh.faces, np.int32), R=R, t=author.world(pos) / 100.0, fx=fx,
                        mp=np.asarray(ms, np.float32), fps=30.0, skin=np.array([0.78, 0.58, 0.46]),
                        wall=np.array([0.75, 0.78, 0.82]), clip=name)
    d = out / name
    if d.exists():
        for f in d.glob("*.png"):
            f.unlink()
    subprocess.run(["blender", "-b", "-t", "8", "--python", str(BLENDER_SCRIPT), "--", str(npz), str(d)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [d / f"{i:05d}.png" for i in range(len(ms))]


def closeup(au, rec, m, crop, video, out):
    """One pose's close-up for review: the source frame cropped to `crop` (centre x, centre y, width in frame
    pixels; 4:3) | the render through the same window of the webcam-like camera | the hands from above-front-side.
    -> out/<id>.png (2400x600)."""
    cx, cy, w = crop
    h = w * 3 / 4
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    src = work / f"{rec['id']}_src.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(frame_png(rec["t_ms"], video)), "-vf",
                    f"pad={3 * W}:{3 * H}:{W}:{H}:black,crop={w}:{h}:{W + cx - w / 2}:{H + cy - h / 2},scale=800:600:flags=lanczos",
                    "-frames:v", "1", str(src)], check=True)
    front = render(au, [m], work, f"{rec['id']}_front", CAM_POS, np.array(px(cx, cy, 20.0)), CAM_FX * W / w)[0]
    c = np.mean([au.body(au.points(m, s_)[0][9]) for s_ in rec["hands"]], 0)
    above = render(au, [m], work, f"{rec['id']}_above", c + np.array([-14.0, 26.0, 26.0]), c, 1.5)[0]
    png = out / f"{rec['id']}.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-i", str(front), "-i", str(above), "-filter_complex",
                    "[1]scale=800:600:flags=lanczos[b];[2]scale=800:600:flags=lanczos[c];[0][b][c]hstack=inputs=3",
                    "-frames:v", "1", str(png)], check=True)
    return png


def label_lines(rec):
    d = rec["diagnostics"]
    gaps = ", ".join(f"{c['a'].replace('_null', ' tip')}~{c['b'].replace('_null', ' tip')} {c['skin_gap_cm']:+.1f}" for c in d.get("contacts", []))
    l1 = f"{rec['id']}  t={rec['t_ms'] / 1000:.2f}s" + (f"  match {rec['match']}" if rec["match"] else "")
    l2 = f"capsules {d['capsule_overlap_cm']:+.1f} cm  skin min {d.get('skin_min_cm', float('nan')):+.1f} cm ({d.get('skin_min_at', '-')})"
    l2 += "  wrist " + " ".join(f"{s}({d[s]['wrist_flex_deg']:.0f},{d[s]['wrist_dev_deg']:.0f})" for s in "lr" if s in d)
    l3 = ("contact skin gaps cm: " + gaps) if gaps else "no contact declared"
    return [l1, l2, l3[:150], rec.get("notes", "")[:150]]


def sheet(recs, tiles, out, cols, tw=400):
    """tiles: per pose a list of images (source frame, renders) -> out (png): one tile per pose, labels below."""
    th = tw * 3 // 4
    n_img = len(tiles[0])
    tile_w, tile_h = tw * n_img, th + 76
    pngs = []
    for k, (rec, imgs) in enumerate(zip(recs, tiles)):
        txt = out.parent / f"_label{k}.txt"
        lines = label_lines(rec)
        ins = sum([["-i", str(i)] for i in imgs], [])
        g = ";".join(f"[{i}]scale={tw}:{th}[s{i}]" for i in range(n_img)) + ";" + "".join(f"[s{i}]" for i in range(n_img))
        g += f"hstack=inputs={n_img},pad={tile_w}:{tile_h}:0:0:white"
        for li, line in enumerate(lines):
            f = out.parent / f"_label{k}_{li}.txt"
            f.write_text(line or " ")
            g += f",drawtext=fontfile={FONT}:textfile={f}:x=6:y={th + 4 + 18 * li}:fontsize={15 if li == 0 else 12}:fontcolor=black"
        png = out.parent / f"_tile{k}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", g, "-frames:v", "1", str(png)], check=True)
        pngs.append(png)
    rows = (len(pngs) + cols - 1) // cols
    ins = sum([["-i", str(p)] for p in pngs], [])
    for k in range(len(pngs), rows * cols):
        ins += ["-f", "lavfi", "-i", f"color=c=white:s={tile_w}x{tile_h}:d=1"]
    if rows * cols == 1:
        os.replace(pngs[0], out)
    else:
        layout = "|".join(f"{c * tile_w}_{r * tile_h}" for r in range(rows) for c in range(cols))
        subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex",
                        "".join(f"[{k}]" for k in range(rows * cols)) + f"xstack=inputs={rows * cols}:layout={layout}",
                        "-frames:v", "1", str(out)], check=True)
    for f in out.parent.glob("_label*.txt"):
        f.unlink()
    for f in out.parent.glob("_tile*.png"):
        f.unlink()


def main():
    from .keyposes_data import POSES
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA / "review")
    ap.add_argument("--only", default="", help="comma-separated pose ids (default: all)")
    ap.add_argument("--no-render", action="store_true", help="solve and print the diagnostics only")
    ap.add_argument("--write", action="store_true", help=f"write {JSON_PATH.name} (all poses)")
    ap.add_argument("--closeups", action="store_true", help="per pose a close-up of the hands next to the same crop "
                    "of the source frame, <out>/<id>.png (instead of the sheet)")
    ap.add_argument("--cols", type=int, default=1)
    ap.add_argument("--tile", type=int, default=400, help="width of one image in a tile, px")
    ap.add_argument("--exposure", type=float, default=-0.8)
    ap.add_argument("--video", type=Path, default=Path(os.environ.get("MT_SESSIONS", REPO_ROOT / "sessions")) / SESSION / "video.webm",
                    help="the session video the source frames come from (default: $MT_SESSIONS or <repo>/sessions)")
    a = ap.parse_args()
    os.environ["MT_EXPOSURE"] = str(a.exposure)
    only = [x for x in a.only.split(",") if x]
    poses = [p for p in POSES if not only or p["id"] in only]
    au = Author()
    recs, ms, solved = [], [], {}
    by_id = {p["id"]: p for p in POSES}

    def solved_pose(pid):
        if pid not in solved:
            pose = by_id[pid]
            solved[pid] = au.solve(pose, solved_pose(pose["seed"])[0] if pose.get("seed") else None)
        return solved[pid]
    for pose in poses:
        m, diag, full = solved_pose(pose["id"])
        rec = au.record(full, m, diag)
        recs.append(rec)
        ms.append(m)
        print(json.dumps({"id": rec["id"], **diag}))
    if a.write:
        if only:
            raise SystemExit("--write needs all poses (no --only)")
        JSON_PATH.write_text(json.dumps({
            "format": "mt-hand-keyposes", "version": 1,
            "source": {"session": SESSION, "protocol": "hands-v1", "video": "video.webm (t_ms from its start)"},
            "conventions": CONVENTIONS,
            "reference": {"body": "MHR template body (all scale parameters 0), seated (mttrain.seated.seat, rng seed 0, "
                                  "both arms from the lap rest, head still)",
                          "camera": {"pos": CAM_POS.tolist(), "look": CAM_LOOK.tolist(), "fx": CAM_FX, "size": [W, H]}},
            "poses": recs}, indent=1) + "\n")
        print(f"wrote {JSON_PATH}")
    if a.no_render:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    if a.closeups:
        import hashlib
        import time
        sha = lambda r: hashlib.sha1(json.dumps({k: r[k] for k in ("hands", "mhr")}, sort_keys=True).encode()).hexdigest()[:12]
        idx_path = a.out / "index.json"
        index = json.loads(idx_path.read_text()) if idx_path.exists() else {}
        stored = {p["id"]: p for p in load_poses()} if JSON_PATH.exists() else {}
        for pose, rec, m in zip(poses, recs, ms):
            crop = pose["crop"]  # a fixed window on the source frame's hand region: placement errors show
            png = closeup(au, rec, m, crop, a.video, a.out)
            index[rec["id"]] = dict(
                file=png.name, t_ms=rec["t_ms"], label=rec["label"],
                shows="left: source frame cropped to `crop` (centre x, centre y, width; frame px); middle: the pose "
                      "rendered through the same window of the review camera; right: the hands from above-front-side",
                crop=list(crop), pose_sha1=sha(rec), rendered_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                matches_keyposes_json=rec["id"] in stored and sha(stored[rec["id"]]) == sha(rec),
                keyposes_json_written=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(JSON_PATH.stat().st_mtime)))
            print("closeup:", png)
        idx_path.write_text(json.dumps(index, indent=1) + "\n")
        return
    front = render(au, ms, a.out, "front", CAM_POS, CAM_LOOK, CAM_FX)
    tiles = []
    centres = [np.mean([au.body(au.points(m, s)[0][9]) for s in rec["hands"]], 0) for m, rec in zip(ms, recs)]
    above = []
    for k, (m, c) in enumerate(zip(ms, centres)):  # a close view from above-front-side of each pose's hands
        above += render(au, [m], a.out, f"above{k:02d}", c + np.array([-16.0, 30.0, 30.0]), c, 0.9)
    for rec, f, ab in zip(recs, front, above):
        tiles.append([frame_png(rec["t_ms"], a.video), f, ab])
    sheet(recs, tiles, a.out / "sheet.png", a.cols, a.tile)
    print(f"sheet: {a.out / 'sheet.png'}")


if __name__ == "__main__":
    main()
