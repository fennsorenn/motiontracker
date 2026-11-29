"""Per-parameter constant-velocity Kalman filter on timestamps (the deterministic tracker's only smoothing), with
adaptive process noise: a part's process noise grows with the squared normalised innovation beyond what the
measurement noise explains (`ADAPT`), so it smooths hard while the fit only jitters and catches up at once when the
part really moves (the Kalman counterpart of a One Euro filter, on the fitted joint parameters).

State per MHR model parameter: value and velocity. Process noise: white acceleration with spectral density q per part
(scaled by the responsiveness lever: lever 0 = calm, 1 = snappy; q x 10^(2 (lever - 0.5)))). Measurement noise r per
part divided by the part's confidence squared (visibility / presence); a part with no evidence is measured at the
fit's rest prior with `r_lost` (a glide to rest, no hold) and its velocity decays with `tau_lost`.
"""

import numpy as np

# part -> (q: accel spectral density, r: measurement variance, r_lost, confidence key); units rad (cm for root_t)
PARTS = {
    "root_t": (6.0, 1.5, 40.0, "torso"),
    "torso": (0.024, 2.0e-3, 0.05, "torso"),
    "head": (0.18, 3.0e-3, 0.05, "head"),
    "l_arm": (0.45, 4.0e-3, 0.08, "l_arm"),
    "r_arm": (0.45, 4.0e-3, 0.08, "r_arm"),
    "l_wrist": (0.45, 6.0e-3, 0.08, "l_wrist"),
    "r_wrist": (0.45, 6.0e-3, 0.08, "r_wrist"),
    "l_hand": (0.9, 6.0e-3, 0.15, "l_hand"),
    "r_hand": (0.9, 6.0e-3, 0.15, "r_hand"),
}
TAU_LOST = 0.15
ADAPT = 20.0  # process noise x (1 + ADAPT * max(0, nu^2 - 1)), nu^2 = mean normalised innovation of the part


def part_of(name):
    if name in ("root_tx", "root_ty", "root_tz"):
        return "root_t"
    if name.startswith(("root_", "spine")):
        return "torso"
    if name.startswith(("neck", "head")):
        return "head"
    for k in "lr":
        if name.startswith(f"{k}_") and ("lowarm_twist" in name or "wrist_" in name):
            return f"{k}_wrist"
        if name.startswith(f"{k}_") and any(x in name for x in ("clavicle", "uparm", "elbow")):
            return f"{k}_arm"
        if name.startswith(f"{k}_") and any(x in name for x in ("thumb", "index", "middle", "ring", "pinky")):
            return f"{k}_hand"
    return None


class ParamFilter:
    def __init__(self, skel, lever=0.5, parts=None, adapt=ADAPT):
        self.parts = dict(PARTS, **(parts or {}))
        self.adapt = adapt
        names = skel.params
        self.part = [part_of(n) for n in names]
        self.on = np.array([p is not None for p in self.part])
        self.lever = lever
        self.groups = {p: np.array([i for i, q in enumerate(self.part) if q == p]) for p in self.parts}

    def reset(self, x):
        self.x = np.array(x, float)
        self.v = np.zeros_like(self.x)
        self.P = np.zeros((len(x), 2, 2))
        self.P[:, 0, 0] = 1.0
        self.P[:, 1, 1] = 1.0
        self.t = None

    def __call__(self, t, z, conf):
        z = np.asarray(z, float)
        if self.t is None:
            self.t = t
            self.x = z.copy()
            return self.x.copy()
        dt = float(np.clip(t - self.t, 1e-3, 0.5))
        self.t = t
        gain = 10.0 ** (2.0 * (self.lever - 0.5))
        out = z.copy()
        for p, idx in self.groups.items():
            if not len(idx):
                continue
            q, r, r_lost, key = self.parts[p]
            q = q * gain
            c = float(conf.get(key, 0.0))
            x, v, P = self.x[idx], self.v[idx], self.P[idx]
            # predict
            x = x + v * dt
            if c < 0.5:
                v = v * np.exp(-dt / TAU_LOST)
            F = np.array([[1.0, dt], [0.0, 1.0]])
            Q1 = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
            Pp = F @ P @ F.T
            R = r / max(c, 0.05) ** 2 if c >= 0.5 else r_lost
            # adaptive process noise from this frame's innovation
            y = z[idx] - x
            nu2 = float(np.mean(y ** 2 / (Pp[:, 0, 0] + q * Q1[0, 0] + R)))
            qa = q * (1.0 + self.adapt * max(0.0, nu2 - 1.0))
            P = Pp + qa * Q1
            # update with the fit's value
            S = P[:, 0, 0] + R
            K = P[:, :, 0] / S[:, None]  # (n, 2)
            x = x + K[:, 0] * y
            v = v + K[:, 1] * y
            P = P - K[:, :, None] * P[:, None, 0, :]
            self.x[idx], self.v[idx], self.P[idx] = x, v, P
            out[idx] = x
        return out
