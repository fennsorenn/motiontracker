"""Cache a joint-model checkpoint's own-output rollout (lever 0.5) on rendered sets, for tools/algo/analyse.py --ref.

    python tools/algo/cache_learned.py <ckpt> <out dir> [--sets held-out]
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from mtcore.paths import DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--sets", default="held-out")
    a = ap.parse_args()
    torch.set_num_threads(4)
    from mttrain.joint.eval import load_joint, rollout, seq_history
    m = load_joint(a.ckpt)
    out = Path(a.out)
    for sn in a.sets.split(","):
        data = torch.load(DATA / "joint" / "calib" / f"render_raw_{sn}.pt", weights_only=False)["data"]
        for sq in data["seqs"]:
            f = out / (sq["name"].replace("/", "__") + ".npz")
            if f.exists():
                continue
            sq["hist"] = seq_history(sq["times"], sq["body"], sq["hands"], sq["head"])
            o = rollout(m, sq, 0.5)[0]
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, G=o["G"].numpy(), fingers=o["fingers"].numpy(), root=o["root"].numpy())
            print("cached", f.name, flush=True)


if __name__ == "__main__":
    main()
