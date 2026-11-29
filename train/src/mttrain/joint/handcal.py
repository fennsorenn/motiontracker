"""Observed vs true hand image points, renders (real MediaPipe) vs the synthetic observer, with motion removed: the
residual (observed - true) level, its frame-to-frame change (noise), and the apparent palm size ratio.

    uv run python -m mttrain.joint.handcal [--out data/joint/calib/handcal.json]
"""
import argparse, json
import numpy as np, torch
from mtcore.paths import DATA
from ..hands.imagecal import image_points
from ..merger.eval3 import HELD_OUT
from ..merger.losses3 import HandPoints, points
from ..merger.rendereval import SELECT
from ..skeleton import fk

MP = [0, 5, 9, 17, 4, 8, 12, 16, 20]  # wrist, knuckles (index, middle, little), tips


def stats(obs, tru, ok):
    """obs, tru (N, T, 9, 2) image points (frame widths), ok (N, T) -> dict."""
    palm = (tru[..., 2, :] - tru[..., 0, :]).norm(dim=-1).clamp_min(1e-4)  # wrist -> middle knuckle
    res = obs - tru
    shape_res = (obs - obs[..., :1, :]) - (tru - tru[..., :1, :])
    lvl_w = (res[..., 0, :].norm(dim=-1) / palm)[ok]
    lvl_s = (shape_res[..., 1:, :].norm(dim=-1).mean(-1) / palm)[ok]
    ok2 = ok[:, 1:] & ok[:, :-1]
    d_w = ((res[:, 1:, 0] - res[:, :-1, 0]).norm(dim=-1) / palm[:, 1:])[ok2]
    d_s = ((shape_res[:, 1:, 1:] - shape_res[:, :-1, 1:]).norm(dim=-1).mean(-1) / palm[:, 1:])[ok2]
    size = ((obs[..., 2, :] - obs[..., 0, :]).norm(dim=-1) / palm)[ok]
    m = lambda x: round(float(x.median()), 4)
    return {"wrist_err_palms": m(lvl_w), "shape_err_palms": m(lvl_s), "wrist_noise_palms": m(d_w),
            "shape_noise_palms": m(d_s), "size_ratio": m(size), "frames": int(ok.sum())}


def renders():
    from .eval import JointEval
    hp = HandPoints("cpu")
    O, Tr, K = [], [], []
    for sel, name in ((SELECT, "select"), (HELD_OUT, "held-out")):
        ev = JointEval(select=sel, name=name)
        for sq in ev.data["seqs"]:
            tr = sq["truth"]; G, P = fk(tr["rot"], tr["off"]); X = points(G, P, hp(tr["fingers"])) + tr["root"][:, None]
            rows = [json.loads(l) for l in open(DATA / sq["name"] / "landmarks.jsonl") if l.strip()]
            T = min(len(rows), X.shape[0])
            for k, S in enumerate(("left", "right")):
                C = torch.cat([X[:T, 5 + k, None], X[:T, 7 + 8 * k:15 + 8 * k]], 1)  # (T, 9, 3)
                t = tr["fx"] * C[..., :2] / C[..., 2:3]
                o = torch.zeros(T, 9, 2); ok = torch.zeros(T, dtype=torch.bool)
                for i in range(T):
                    f = rows[i]
                    if f.get(f"{S}Hand2d"):
                        o[i] = torch.tensor(image_points(f[f"{S}Hand2d"], "l")[MP, :2], dtype=torch.float32); ok[i] = True
                O.append(o); Tr.append(t); K.append(ok)
    T = min(x.shape[0] for x in O)
    return stats(torch.stack([x[:T] for x in O]), torch.stack([x[:T] for x in Tr]), torch.stack([x[:T] for x in K]))


def synthetic(dev="cuda:1", hand_loss=None):
    from .batch import JointBatches
    tb = JointBatches("val", dev, seed=4, m1=DATA / "m1" / "runs" / "m1-v14" / "best.pt", max_seconds=8.0, hand_loss=hand_loss, realistic_hands=True)
    O, Tr, K = [], [], []
    for _ in range(4):
        tb.sample(16, 6.0, fps=10.0)
        obs, truth = tb.last_hands
        O.append(obs["img"][..., MP, :2].cpu()); Tr.append(truth["img"][..., MP, :2].cpu())
        K.append((~obs["lost"]).cpu())
    T = min(x.shape[1] for x in O)
    o, t, k = torch.cat([x[:, :T] for x in O]), torch.cat([x[:, :T] for x in Tr]), torch.cat([x[:, :T] for x in K])
    N, T = o.shape[:2]
    return stats(o.permute(0, 2, 1, 3, 4).reshape(N * 2, T, 9, 2), t.permute(0, 2, 1, 3, 4).reshape(N * 2, T, 9, 2),
                 k.permute(0, 2, 1).reshape(N * 2, T)), float(k.float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--hand-loss")
    a = ap.parse_args()
    r = renders()
    s, seen = synthetic(hand_loss=a.hand_loss)
    print("renders  ", r)
    print("synthetic", s, "seen share", round(seen, 3))
    if a.out:
        json.dump({"renders": r, "synthetic": s}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
