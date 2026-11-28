"""The deterministic tracker's MHR skeleton asset (`mtcore.algo.skel`): exported once from MHR's rig so the tracker
runs on numpy alone. Derived from MHR's assets (Apache 2.0).

    uv run python -m mttrain.algo_asset [--out ../data/algo/skel.npz] [--check]
"""

import argparse
from pathlib import Path

import numpy as np

from mtcore import mhr
from mtcore.algo.skel import ASSET, Skel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ASSET)
    ap.add_argument("--check", action="store_true", help="compare the numpy FK with pymomentum on random poses")
    a = ap.parse_args()
    ch = mhr.load()
    s, pt = ch.skeleton, ch.parameter_transform
    names = list(pt.names)
    lim = mhr.limits()
    lo = np.array([lim.get(n, (-np.inf, np.inf))[0] for n in names])
    hi = np.array([lim.get(n, (-np.inf, np.inf))[1] for n in names])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, joints=np.array(s.joint_names), params=np.array(names), parents=np.asarray(s.joint_parents),
             offsets=np.asarray(s.offsets, np.float64), pre=np.asarray(s.pre_rotations, np.float64),
             transform=np.asarray(pt.transform, np.float64), lo=lo, hi=hi)
    print("wrote", a.out)
    if a.check:
        sk = Skel(a.out)
        rng = np.random.default_rng(0)
        mp = np.zeros((8, len(names)))
        free = np.array([("flexible" not in n) for n in names])
        mp[:, free] = rng.normal(0, 0.3, (8, free.sum()))
        st = mhr.skeleton_state(ch, mp.astype(np.float32))
        R, X = sk.fk(mp)
        from mtcore.algo.skel import quat_to_mat
        print("max position error (cm)", np.abs(X - st[..., :3]).max(),
              "max rotation error", np.abs(R - quat_to_mat(st[..., 3:7])).max())


if __name__ == "__main__":
    main()
