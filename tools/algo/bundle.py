"""Live bundle of the deterministic tracker (`mtcore.algo.tracker.AlgoTracker(bundle=...)`): the skeleton asset, the
calibration, the face-mesh head offset and optionally default proportions, copied from $MT_DATA into one directory.

    python tools/algo/bundle.py [--out $MT_DATA/algo/live] [--body mean|owner]

--body: mean (default; released bundles, owner decision 2026-11-29): no proportions file, the tracker uses MHR's mean
body; owner: the owner's proportions estimate (`CFG["body"]`), for local use only, never published.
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
    ap.add_argument("--body", choices=["mean", "owner"], default="mean")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ASSET, a.out / "skel.npz")
    shutil.copy(Path(ASSET).parent / CALIB, a.out / CALIB)
    body = a.out / "body_scale.npy"
    if a.body == "owner":
        shutil.copy(DATA / CFG["body"], body)
    elif body.exists():
        body.unlink()
    shutil.copy(DATA / "merger" / "calib" / "face.json", a.out / "face.json")
    json.dump({"tracker": "algo", "note": "deterministic tracker (mtcore.algo), see dev-notes/modules/algo-tracker.md"},
              open(a.out / "algo.json", "w"), indent=1)
    print(f"-> {a.out}: {sorted(p.name for p in a.out.iterdir())}")


if __name__ == "__main__":
    main()
