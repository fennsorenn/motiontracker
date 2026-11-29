"""Live bundle of the deterministic tracker (`mtcore.algo.tracker.AlgoTracker(bundle=...)`): the skeleton asset, the
calibration, the default proportions and the face-mesh head offset, copied from $MT_DATA into one directory.

    python tools/algo/bundle.py [--out $MT_DATA/algo/live]
"""

import argparse
import json
import shutil
from pathlib import Path

from mtcore.algo.skel import ASSET
from mtcore.algo.tracker import CALIB, CFG
from mtcore.paths import DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA / "algo" / "live")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ASSET, a.out / "skel.npz")
    shutil.copy(Path(ASSET).parent / CALIB, a.out / CALIB)
    shutil.copy(DATA / CFG["body"], a.out / "body_scale.npy")
    shutil.copy(DATA / "merger" / "calib" / "face.json", a.out / "face.json")
    json.dump({"tracker": "algo", "note": "deterministic tracker (mtcore.algo), see dev-notes/modules/algo-tracker.md"},
              open(a.out / "algo.json", "w"), indent=1)
    print(f"-> {a.out}: {sorted(p.name for p in a.out.iterdir())}")


if __name__ == "__main__":
    main()
