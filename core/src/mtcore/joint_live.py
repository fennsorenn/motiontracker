"""A joint model live (`mttrain.joint`, bundle from `mttrain.joint.export`): one detector frame in, VRM bones, hip
position and up direction out, in numpy plus onnxruntime.

Per frame, as the offline runner (`mttrain.joint.eval.raw_inputs`, `seq_history`, `rollout`):
1. frame features: body (`features.StreamFeatures`' scaled frame), both hands (`merged.hand_frame_features`, the right
   hand mirrored), head (face-mesh pose 6D, centre, log scale, seen, blendshapes, present);
2. history: the current frame and the frames before it up to `dense_s` (at most `dense_n`), then fixed ages
   interpolated (`interp_ages`; a part is interpolated only where both neighbours have it, else the nearer frame);
3. feedback: the model's own previous outputs (`fb_vec`) at `fb_ages` (the first: the previous output, its exact age;
   the others interpolated), absent before the session's first frame;
4. the model (ONNX, pose set 0) -> rest-relative globals G, fingers, root, up -> VRM bones (`merged.LiveOutput`).
"""

import json
from pathlib import Path

import numpy as np

from .facepose import CanonicalFace, fit
from .features import StreamFeatures
from .hand_features import canonical
from .merged import LiveOutput, hand_frame_features, hand_image_points, hand_score, locals_from_globals

BODY_PRESENT, HAND_LOST, HEAD_SEEN = 231, 72, 9


class LiveJoint(LiveOutput):
    refines = True  # its step applies `screen_refine`

    def __init__(self, shared_bundle, bundle, threads=1, lever=None):
        import onnxruntime as ort
        super().__init__(shared_bundle)
        bundle = Path(bundle)
        self.jm = j = json.loads((bundle / "joint.json").read_text())
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(bundle / "joint.onnx"), so, providers=["CPUExecutionProvider"])
        self.dense_s, self.dense_n, self.interp = j["dense_s"], j["dense_n"], list(j["interp_ages"])
        self.fb_ages = list(j["fb_ages"])
        self.n_fb, self.fb_dim = len(j["fb_parts"]), j["fb_dim"]
        self.lever = float(j["lever"] if lever is None else lever)
        f = self.meta["face"]
        self.canon = CanonicalFace.from_arrays(f["points"], f["ids"], f["weights"])
        self.face_offset, self.rest_head = np.asarray(f["offset"]), np.asarray(f["rest_head"])
        self.blend_names = self.meta["blendshapes"]
        self.name = f"joint model {j['source']['run']} ({j['source']['checkpoint']})"
        self.last = None
        self.reset()

    def reset(self):
        self.feat = StreamFeatures(True)
        self.frames = []  # oldest first: (t, body, hands (2, 74), head, ok body, ok hands, ok head)
        self.fb = []  # oldest first: (t, fb_vec)
        self.t0 = None
        self.refine_reset()

    # --- inputs -------------------------------------------------------------------------------------------------
    def _frame(self, t, obs):
        present = obs.get("pose") is not None and obs.get("pose2d") is not None
        if present:
            p = np.asarray(obs["pose"])
            world, vis, image = p[:, :3], p[:, 3], np.asarray(obs["pose2d"])[:, :3]
        else:
            world, vis, image = np.zeros((33, 3)), np.zeros(33), np.zeros((33, 3))
        self.feat.push(t, world, image, vis, present)
        body = self.feat.frames[-1][1].astype(np.float32)
        hands = np.zeros((2, 74), np.float32)
        for k, (side, S) in enumerate((("l", "left"), ("r", "right"))):
            sc = hand_score(obs, side)
            if obs.get(f"{S}Hand2d") is not None and obs.get(f"{S}Hand") is not None:
                img = hand_image_points(obs[f"{S}Hand2d"])
                can = canonical(np.asarray(obs[f"{S}Hand"], dtype=np.float64)[:, :3], side)
                hands[k] = hand_frame_features(img, can, False, k == 1, sc)
            else:
                hands[k] = hand_frame_features(np.zeros((21, 3)), np.zeros((21, 3)), True, k == 1, sc)
        head = np.zeros(6 + 2 + 1 + 1 + len(self.blend_names) + 1, np.float32)
        face = obs.get("face")
        if face is not None and len(face) >= 468:
            r = fit(self.canon, np.asarray(face)[:468, :3])
            G = r["R"] @ self.face_offset.T @ self.rest_head.T
            head[:6] = G[:, :2].T.reshape(-1)
            head[6:8], head[8], head[9] = r["centre"], np.log(r["scale"]), 1.0
        bs = obs.get("blendshapes")
        if bs:
            head[10:10 + len(self.blend_names)] = [bs.get(n, 0.0) for n in self.blend_names]
            head[-1] = 1.0
        return (t, body, hands, head, body[BODY_PRESENT] > 0.5, bool((hands[:, HAND_LOST] < 0.5).all()),
                head[HEAD_SEEN] > 0.5)

    def _history(self, t):
        """(S, ...) history of the frames so far (`mttrain.joint.batch.history` for one target frame)."""
        fr = self.frames
        n = len(fr)
        # float32 times and ages, as the offline history (`batch.history`): equal-time edge cases fall the same way
        t = np.float32(t)
        times = np.array([f[0] for f in fr], np.float32)
        parts = [], [], []
        ages, valid = [], []
        for j in range(self.dense_n):  # dense: this frame and the ones before it
            i = n - 1 - j
            age = t - times[max(i, 0)]
            v = i >= 0 and age <= self.dense_s + 1e-3
            for q in range(3):
                parts[q].append(fr[max(i, 0)][1 + q])
            ages.append(age if v else 0.0)
            valid.append(v)
        for a in self.interp:  # fixed ages, interpolated
            tq = t - np.float32(a)
            i0 = int(np.searchsorted(times, tq, side="right")) - 1
            v = i0 >= 0
            i0c = min(max(i0, 0), n - 1)
            i1 = min(i0c + 1, n - 1)
            t0, t1 = times[i0c], times[i1]
            w = float(np.clip((tq - t0) / max(t1 - t0, np.float32(1e-4)), 0.0, 1.0))
            for q in range(3):
                x0, x1 = fr[i0c][1 + q], fr[i1][1 + q]
                both = fr[i0c][4 + q] and fr[i1][4 + q]
                parts[q].append(x0 + (x1 - x0) * w if both else (x1 if w > 0.5 else x0))
            ages.append(a)
            valid.append(v)
        valid[0] = True
        return [np.stack(p)[None].astype(np.float32) for p in parts], np.array([ages], np.float32), np.array([valid])

    def _feedback(self, t):
        """Own outputs at the feedback ages (`rollout`): (1, A, FB_DIM), ages (1, A), present (1, A, N_FB)."""
        times = np.array([f[0] for f in self.fb])
        prev = t - times[-1] if len(times) else 1 / 30
        ages = [prev] + [a for a in self.fb_ages[1:]]
        fb = np.zeros((len(ages), self.fb_dim), np.float32)
        pres = np.zeros((len(ages), self.n_fb), bool)
        for q, a in enumerate(ages):
            tq = t - a
            if not len(times) or tq < self.t0 - 1e-6:
                continue
            j = int(np.searchsorted(times, tq, side="right")) - 1
            j = max(0, min(j, len(times) - 1))
            if j + 1 <= len(times) - 1 and times[j + 1] > times[j]:
                w = float(np.clip((tq - times[j]) / (times[j + 1] - times[j]), 0.0, 1.0))
                fb[q] = self.fb[j][1] * (1 - w) + self.fb[j + 1][1] * w
            else:
                fb[q] = self.fb[j][1]
            pres[q] = True
        return fb[None], np.array([ages], np.float32), pres[None]

    # --- one frame ----------------------------------------------------------------------------------------------
    def step(self, t, obs):
        """t: seconds; obs: Detector.detect output (or a recorder-format frame with arrays). Returns (bones,
        confidence, present, root (3,) camera frame m, up (3,) camera frame)."""
        if self.t0 is None:
            self.t0 = t
        self.frames.append(self._frame(t, obs))
        keep = t - max(self.interp) - 0.5
        while len(self.frames) > 2 and self.frames[1][0] <= keep:
            self.frames.pop(0)
        (body, hands, head), age, valid = self._history(t)
        fb, fb_age, fb_pres = self._feedback(t)
        G, F, root, up, vec = self.net.run(None, {
            "body": body, "hands": hands, "head": head, "age": age, "valid": valid, "fb": fb, "fb_age": fb_age,
            "fb_present": fb_pres, "lever": np.array([self.lever], np.float32)})
        self.fb.append((t, vec[0].astype(np.float32)))
        keep = t - max(a for a in self.fb_ages[1:]) - 0.5
        while len(self.fb) > 2 and self.fb[1][0] <= keep:
            self.fb.pop(0)
        G = G[0].astype(np.float64)
        self.last = {"G": G, "fingers": F[0].astype(np.float64), "root": root[0], "up": up[0]}
        L = self.screen_refine(t, obs, locals_from_globals(G, self.parent_idx), F[0].astype(np.float64), root[0].astype(np.float64))
        self.last["L"] = L
        bones = self.emit(L, F[0].astype(np.float64))
        conf = {j: 1.0 for j in self.joints}
        present = bool(self.frames[-1][4])
        return bones, conf, present, root[0].astype(np.float64), up[0].astype(np.float64)
