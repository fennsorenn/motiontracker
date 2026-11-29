"""The deterministic tracker live (`AlgoTracker`), in the service's model shape: one detector frame in, VRM bones,
confidences, presence, hip position and up direction out. The bones go through the shared `LiveOutput` (MHR skeleton
table, avatar, retargeting, VRM conversion from a merger bundle), exactly as the learned trackers."""

import numpy as np

from ..merged import LiveOutput, locals_from_globals
from .tracker import OUT_JOINTS, AlgoTracker

# the pelvis' up axis in its rest-relative rotation: a body at MHR's rest orientation has G = CAM (diag 1, -1, -1), so
# G @ +y = (0, -1, 0), camera up (y down), as the merger's `up`
UP_REST = np.array([0.0, 1.0, 0.0])

# confidence key of each output joint (tracker parts)
PART = {"root": "torso", "c_spine0": "torso", "c_spine1": "torso", "c_spine2": "torso", "c_spine3": "torso",
        "c_neck": "head", "c_head": "head"}
for _s in "lr":
    PART.update({f"{_s}_clavicle": "torso", f"{_s}_uparm": f"{_s}_arm", f"{_s}_lowarm": f"{_s}_arm",
                 f"{_s}_wrist_twist": f"{_s}_wrist", f"{_s}_wrist": f"{_s}_wrist"})


class LiveAlgo(LiveOutput):
    def __init__(self, shared_bundle, algo_bundle, lever=0.5):
        super().__init__(shared_bundle)
        if list(self.joints) != OUT_JOINTS:
            raise ValueError("the merger bundle's output joints differ from the tracker's")
        self.tracker = AlgoTracker(bundle=algo_bundle, lever=lever)
        self.name = "algo (deterministic)"
        self.last = None

    def reset(self):
        self.tracker.reset()

    def step(self, t, obs):
        """t: seconds; obs: Detector.detect output (or a recorder-format frame). Returns (bones, confidence: joint ->
        0..1, present, root (3,) camera frame m, up (3,) camera frame)."""
        o = self.tracker.step(t, obs)
        self.last = o
        G = o["G"]
        bones = self.emit(locals_from_globals(G, self.parent_idx), o["fingers"])
        c = o["conf"]
        conf = {j: float(min(1.0, c.get(PART.get(j), 0.0))) for j in self.joints}
        present = obs.get("pose") is not None and len(obs.get("pose")) > 0
        return bones, conf, present, o["root"], G[0] @ UP_REST
