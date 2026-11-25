"""Part encoder pretraining (plan `dev-notes/plans/m5-joint-model.md`, step 3; owner 2026-11-25: pretrained on
part-specific data, then frozen in joint training).

- `BodyPretrain`: the joint model's body encoders + a temporary trunk and head with the body model's interface
  (`model.Lifter`: x (..., O, FRAME_DIM + 2) -> rot, log scales, aux root/up), so it trains with m1's own loop, data
  and losses: `uv run python -m mttrain.train --arch joint-body --name jb1 ...`.
- Hand pretraining (`main` here): the hand encoders + a temporary trunk on the hand model's data (`hands.train2.
  Batches`, the p3 pool with interactions, the calibrated detector), both hands out of one pass, plain losses:
  fingers (L1), finger points, palm orientation, wrist image position and size, and the vector between the two
  wrists in the image.

      uv run python -m mttrain.joint.pretrain --name jh1 --calib data/m4/calib/hands1.json \
          --scores data/m4/calib/scores.json [--steps 20000] [--device cuda:1] [--resume]

Checkpoints hold the whole temporary model; `encoder_state(ckpt)` extracts the encoder weights for the joint model.
"""

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn

from mtcore.paths import DATA

from ..model import IDENTITY_6D, N_AUX, ROOT_Z0, rot6d_to_mat
from ..skeleton import OUT_JOINTS
from .model import BODY_GROUPS, NF, TOKENS, Block, JointModel, TimeEnc

HAND_TOK = [i for i, n in enumerate(TOKENS) if n[:2] in ("l_", "r_") and n.split("_")[1] in
            ("palm", "f0", "f1", "f2", "f3", "f4")]
BODY_TOK = [TOKENS.index(n) for n in BODY_GROUPS]
ENC_KEYS = {"body": ("body_enc.",), "hand": ("palm_enc.", "fing_enc.")}


class BodyPretrain(nn.Module):
    """Lifter interface on the joint model's body encoders."""

    def __init__(self, d=128, heads=4, blocks=2, ff=256, hidden=512, n_joints=len(OUT_JOINTS)):
        super().__init__()
        self.j = JointModel(d=d)  # only body_enc is used (and saved for the joint model)
        self.n_out = n_joints
        self.emb = nn.Parameter(torch.zeros(len(BODY_GROUPS), d))
        self.time = TimeEnc(d)
        self.blocks = nn.ModuleList([Block(d, heads, ff) for _ in range(blocks)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(len(BODY_GROUPS) * d, hidden), nn.GELU(),
                                  nn.Linear(hidden, n_joints * 7 + N_AUX))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        lead = x.shape[:-2]
        x = x.reshape(-1, *x.shape[-2:])
        feats, age, missing = x[..., :-2], x[..., -2], x[..., -1] > 0.5
        t = torch.stack([self.j.body_enc[n](feats[..., getattr(self.j, f"ix_{n}")]) for n in BODY_GROUPS], -2)
        t = t + self.emb + self.time(age)[..., None, :]
        valid = ~missing
        valid[:, 0] = True
        lever = torch.full(x.shape[:1], 0.5, device=x.device)
        for b in self.blocks:
            t = b(t, valid, lever)
        o = self.head(self.norm(t[:, 0]).flatten(1)).reshape(*lead, -1)
        out = o[..., :self.n_out * 7].unflatten(-1, (self.n_out, 7))
        rot, ls = rot6d_to_mat(out[..., :6] + IDENTITY_6D.to(out)), out[..., 6]
        a = o[..., self.n_out * 7:]
        z = ROOT_Z0 * torch.exp(a[..., 2])
        root = torch.stack([a[..., 0] * z, a[..., 1] * z, z], -1)
        up = nn.functional.normalize(a[..., 5:8] + torch.tensor([0.0, -1.0, 0.0]).to(a), dim=-1)
        return rot, ls, {"root": root, "root_log_s": a[..., 3:5], "up": up}


class HandPretrain(nn.Module):
    """Both hands' frames (B, F, 2, HAND_DIM), newest first, ages (B, F) -> per hand fingers, palm frame (camera,
    right hand mirrored, as p3), wrist image xy, log size."""

    def __init__(self, d=128, heads=4, blocks=2, ff=256, hidden=512):
        super().__init__()
        self.j = JointModel(d=d)
        self.emb = nn.Parameter(torch.zeros(12, d))
        self.time = TimeEnc(d)
        self.blocks = nn.ModuleList([Block(d, heads, ff) for _ in range(blocks)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(6 * d, hidden), nn.GELU(), nn.Linear(hidden, NF + 6 + 2 + 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.head[-1].bias.data[NF:NF + 6].copy_(IDENTITY_6D)

    def forward(self, hands, age, valid):
        t = []
        for i in range(2):
            h = hands[..., i, :]
            t.append(self.j.palm_enc(h[..., self.j.ix_palm]))
            t += list(self.j.fing_enc(h[..., self.j.ix_fing]).unbind(-2))
        t = torch.stack(t, -2) + self.emb + self.time(age)[..., None, :]
        lever = torch.full(hands.shape[:1], 0.5, device=hands.device)
        for b in self.blocks:
            t = b(t, valid, lever)
        cur = self.norm(t[:, 0]).unflatten(1, (2, 6)).flatten(2)  # (B, 2, 6d)
        o = self.head(cur)
        return {"fingers": o[..., :NF], "rot": rot6d_to_mat(o[..., NF:NF + 6]), "pos": o[..., NF + 6:NF + 8],
                "log_size": o[..., NF + 8]}


def encoder_state(ckpt, part):
    """Pretraining checkpoint -> {joint model key: tensor} for the part's encoders."""
    sd = ckpt["model"]
    return {k[2:]: v for k, v in sd.items() if k.startswith("j.") and k[2:].startswith(ENC_KEYS[part])}


# --- hand pretraining ---------------------------------------------------------------------------------------
def hand_inputs(obs):
    from ..hands.model2 import HISTORY, frame_features
    f = torch.stack([frame_features(obs["img"][:, :HISTORY, i], obs["canon"][:, :HISTORY, i], obs["lost"][:, :HISTORY, i],
                                    i == 1, obs.get("score", None)[:, :HISTORY, i] if "score" in obs else None)
                     for i in range(2)], 2)
    B, F = f.shape[:2]
    age = (torch.arange(F, device=f.device, dtype=f.dtype) / 10.0)[None].expand(B, F)
    return f, age, torch.ones(B, F, dtype=torch.bool, device=f.device)


def hand_losses(model, batches, obs, truth, q):
    from ..hands.model import OUT_IDX
    from ..hands.train2 import OUT_W, geodesic, targets
    tg = targets(truth, q)  # scene-major rows: left hands (B), then right hands (B)
    out = model(*hand_inputs(obs))
    o = {k: torch.cat([v[:, 0], v[:, 1]], 0) for k, v in out.items()}
    inside = tg["inside"][:, 0].float()
    w_soft = inside + OUT_W * (1 - inside)
    norm = lambda x, w: (x * w).sum() / w.sum().clamp_min(1.0)
    tq = tg["q"][:, 0, OUT_IDX]
    fing = norm(torch.abs(o["fingers"] - tq).mean(-1), torch.ones_like(inside))
    full = tg["q"][:, 0].clone()
    full[:, OUT_IDX] = o["fingers"]
    pts = norm((batches.points(full) - batches.points(tg["q"][:, 0])).abs().sum(-1).mean(-1), w_soft)
    ang = geodesic(o["rot"], tg["rot"][:, 0])
    rot = norm(ang, torch.ones_like(inside))
    size = tg["size"][:, 0].clamp_min(1e-3)
    pos = norm((o["pos"] - tg["wrist"][:, 0]).abs().sum(-1) / size + (o["log_size"] - tg["log_size"][:, 0]).abs(), w_soft)
    B = len(inside) // 2
    # between the wrists in the image (true wrist of the right hand unmirrored: x flipped)
    unm = lambda p: torch.stack([-p[..., 0], p[..., 1]], -1)
    d, dt = o["pos"][:B] - unm(o["pos"][B:]), tg["wrist"][:B, 0] - unm(tg["wrist"][B:, 0])
    both = inside[:B] * inside[B:]
    pair = norm((d - dt).abs().sum(-1) / (0.5 * (size[:B] + size[B:])), both)
    fe = torch.rad2deg(torch.abs(o["fingers"] - tq).mean(-1))
    return {"fing": fing, "pts": pts, "rot": rot, "pos": pos, "pair": pair,
            "rot_deg": norm(torch.rad2deg(ang), inside), "fing_deg": norm(fe, inside)}


W_HAND = {"fing": 1.0, "pts": 2.0, "rot": 1.0, "pos": 0.2, "pair": 0.2}


def main():
    from ..hands.train2 import POOL2, Batches
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--pool", default=str(POOL2))
    ap.add_argument("--hand-loss", default=None, help="pose-dependent hand dropout (joint.losscal JSON)")
    ap.add_argument("--realistic", action="store_true", help="drifting hand errors, true palm size (joint.handcal)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    run = DATA / "joint" / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    if not a.resume:
        (run / "config.json").write_text(json.dumps(vars(a), indent=1))
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    train = Batches("train", a.calib, dev, a.seed, Path(a.pool), a.scores, a.hand_loss, a.realistic)
    val = Batches("val", a.calib, dev, 12345, Path(a.pool), a.scores, a.hand_loss, a.realistic)
    vb = [val.sample(a.batch) for _ in range(6)]
    model = HandPretrain().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    best, t0, start = float("inf"), time.time(), 1
    if a.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        train.gen.set_state(ck["gen"].cpu())
        torch.set_rng_state(ck["torch_rng"].cpu())
        best, start = ck["best"], ck["step"] + 1
        print(f"resuming {a.name} at step {start}", flush=True)
    log = open(run / "log.jsonl", "a")
    for step in range(start, a.steps + 1):
        model.train()
        L = hand_losses(model, train, *train.sample(a.batch))
        loss = sum(W_HAND[k] * L[k] for k in W_HAND)
        if not torch.isfinite(loss):
            print(f"step {step}: non-finite loss, skipped", flush=True)
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                V = [hand_losses(model, val, *b) for b in vb]
            rec = {"step": step, "min": round((time.time() - t0) / 60, 1)}
            rec.update({f"val_{k}": round(float(np.mean([float(v[k]) for v in V])), 4) for k in V[0]})
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            score = rec["val_pts"] + rec["val_rot_deg"] / 100
            if score < best:
                best = score
                torch.save({"model": model.state_dict(), "step": step, "score": score}, run / "best.tmp.pt")
                (run / "best.tmp.pt").replace(run / "best.pt")
            torch.save({"model": model.state_dict(), "step": step, "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "gen": train.gen.get_state(), "torch_rng": torch.get_rng_state(), "best": best},
                       run / "last.tmp.pt")
            (run / "last.tmp.pt").replace(run / "last.pt")


if __name__ == "__main__":
    main()
