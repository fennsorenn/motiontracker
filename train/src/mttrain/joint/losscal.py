"""MediaPipe hand loss as a function of the hand's state, fitted on the renders (owner 2026-11-25: real dropout happens
for hard poses, e.g. the palm edge-on to the camera; the model must learn that a lost hand is probably still in such
a pose). A two-state chain per hand at the renders' 10 Hz: from seen, the chance to be lost in the next frame
(`onset`); from lost, the chance to stay lost (`stay`), each a logistic function of `features`:

- palm facing the camera |n.v| (n palm normal, v the view direction to the wrist), and its square;
- fingers pointing at the camera |d.v| (d wrist -> middle knuckle);
- apparent palm length (wrist -> middle knuckle, image widths), log;
- the hands' gap (between the palm centres, hand lengths in the image), clipped at 3;
- wrist speed (m/s), clipped at 2.

Used by `hands.observe2.PairObserver` (`loss_model`), converted to any frame interval. Frames with the hand outside
the image are excluded (outside is always lost).

    uv run python -m mttrain.joint.losscal --out data/joint/calib/handloss.json
"""

import argparse
import json

import numpy as np
import torch

from ..merger.eval3 import HELD_OUT
from ..merger.losses3 import HandPoints, points
from ..merger.rendereval import SELECT
from ..skeleton import fk

NAMES = ["bias", "face", "face2", "point", "log_size", "gap", "speed"]
STEP_S = 0.1


def features(W, M5, M9, M17, W2, M92, fx, dt):
    """Camera-frame points (metres; ..., T, 3): this hand's wrist and index / middle / little knuckles, the other
    hand's wrist and middle knuckle; fx; dt (s) -> (..., T, 7) features, inside (..., T) bool."""
    n = torch.cross(M5 - W, M17 - W, dim=-1)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    d = M9 - W
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    v = W / W.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    face = (n * v).sum(-1).abs()
    point = (d * v).sum(-1).abs()
    proj = lambda X: fx * X[..., :2] / X[..., 2:3].clamp_min(0.05)
    size = (proj(M9) - proj(W)).norm(dim=-1).clamp_min(1e-3)
    c1, c2 = 0.5 * (proj(W) + proj(M9)), 0.5 * (proj(W2) + proj(M92))
    gap = ((c1 - c2).norm(dim=-1) / size).clamp(max=3.0)
    sp = torch.zeros_like(face)
    sp[..., 1:] = (W[..., 1:, :] - W[..., :-1, :]).norm(dim=-1) / dt
    u = proj(W)
    inside = (u[..., 0].abs() < 0.45) & (u[..., 1].abs() < 0.45 * 0.75) & (W[..., 2] > 0.1)
    one = torch.ones_like(face)
    return torch.stack([one, face, face ** 2, point, size.log(), gap, sp.clamp(max=2.0)], -1), inside


def fit_logistic(X, y, l2=1e-5):
    X, y = torch.tensor(X, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ w
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + l2 * (w[1:] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy()


def collect():
    from .eval import JointEval
    hp = HandPoints("cpu")
    rows = []
    for sel, name in ((SELECT, "select"), (HELD_OUT, "held-out")):
        ev = JointEval(select=sel, name=name)
        for sq in ev.data["seqs"]:
            tr = sq["truth"]
            G, P = fk(tr["rot"], tr["off"])
            X = points(G, P, hp(tr["fingers"])) + tr["root"][:, None]  # body POS_JOINTS then 8 points per hand
            for k in range(2):
                o = 1 - k
                f, inside = features(X[:, 5 + k], X[:, 7 + 8 * k], X[:, 8 + 8 * k], X[:, 9 + 8 * k], X[:, 5 + o],
                                     X[:, 8 + 8 * o], tr["fx"], STEP_S)
                lost = sq["hands"][:, k, 72] > 0.5
                ok = inside[1:] & inside[:-1]
                rows.append((f[1:][ok].numpy(), lost[:-1][ok].numpy(), lost[1:][ok].numpy()))
    F = np.concatenate([r[0] for r in rows])
    prev = np.concatenate([r[1] for r in rows])
    now = np.concatenate([r[2] for r in rows])
    return F, prev, now


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    F, prev, now = collect()
    w_on = fit_logistic(F[~prev], now[~prev].astype(float))
    w_stay = fit_logistic(F[prev], now[prev].astype(float))
    sig = lambda z: 1 / (1 + np.exp(-z))
    rep = {"frames": int(len(F)), "lost_share": float(now.mean()),
           "onset_rate_data": float(now[~prev].mean()), "stay_rate_data": float(now[prev].mean())}
    # check: simulated chain on the data's features reproduces the loss share
    p_on, p_st = sig(F @ w_on), sig(F @ w_stay)
    rep["stationary_mean_model"] = float(np.mean(p_on / (p_on + 1 - p_st)))
    for lo, hi in ((0, .15), (.15, .5), (.5, .85), (.85, 1.01)):
        m = (F[:, 1] >= lo) & (F[:, 1] < hi)
        rep[f"face_{lo}-{hi}"] = {"data_lost": round(float(now[m].mean()), 3),
                                  "model_stationary": round(float(np.mean((p_on / (p_on + 1 - p_st))[m])), 3)}
    out = {"names": NAMES, "step_s": STEP_S, "onset": w_on.tolist(), "stay": w_stay.tolist(), "report": rep}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print("onset", dict(zip(NAMES, np.round(w_on, 3))), "\nstay ", dict(zip(NAMES, np.round(w_stay, 3))))


if __name__ == "__main__":
    main()
