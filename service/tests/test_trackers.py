"""The trackers the service can switch between (`cli.Trackers`; needs the gitignored bundles in data/, each skipped
without its bundle)."""

import argparse
import json

import numpy as np
import pytest

from mtcore.paths import DATA

from mtservice.cli import DEFAULT_ALGO, DEFAULT_BUNDLE, DEFAULT_MERGER, JOINT_RUNS, Trackers

LANDMARKS = DATA / "videos" / "seated-v1-full" / "face.landmarks.jsonl"
pytestmark = pytest.mark.skipif(not (DEFAULT_MERGER / "merger.json").exists() or not LANDMARKS.exists(),
                                reason="merger bundle or landmarks dump not in data/")


def args(**kw):
    a = dict(merger=None, bundle=DEFAULT_BUNDLE, algo=DEFAULT_ALGO, no_merger=False, tracker="mg3", no_head3d=False,
             no_fingers=False, no_legs=False)
    a.update(kw)
    return argparse.Namespace(**a)


def frames(n):
    rows = [json.loads(line) for _, line in zip(range(n), open(LANDMARKS))]
    return [(r["t"] / 1000.0, {k: v if k == "blendshapes" or not isinstance(v, list) else np.asarray(v) for k, v in r.items()})
            for r in rows]


@pytest.mark.parametrize("name,bundle", [("algo", DEFAULT_ALGO / "skel.npz"), ("s2h", JOINT_RUNS / "s2h" / "live" / "joint.json"),
                                         ("nz2b", JOINT_RUNS / "nz2b" / "live" / "joint.json")])
def test_tracker_outputs(name, bundle):
    if not bundle.exists():
        pytest.skip(f"{name} bundle not in data/")
    tk = Trackers(args(tracker=name))
    assert tk.name == name and name in [t["name"] for t in tk.listing()]
    m = tk.model
    for t, obs in frames(15):
        bones, conf, present, root, up = m.step(t, obs)
    assert present and {"hips", "head", "leftHand", "leftIndexProximal"} <= set(bones)
    for q in bones.values():
        assert np.isfinite(q).all() and abs(np.linalg.norm(q) - 1) < 1e-6
    assert 0.3 < root[2] < 5 and abs(np.linalg.norm(up) - 1) < 1e-6 and up[1] < -0.5  # camera y is down


def test_unknown_tracker_falls_back():
    tk = Trackers(args(tracker="nosuch"))
    assert tk.name == "mg3"
