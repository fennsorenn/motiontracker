"""Train merger v2 (plan `dev-notes/plans/m4-merger-deltas.md`): pose deltas on the previous output (`model2`),
realistic body model errors (`batch` with a v2 calibration, `realcal`), staged training, a responsiveness lever.

    uv run python -m mttrain.merger.train2 --name mgd1-a --stage A [--steps 12000]
    uv run python -m mttrain.merger.train2 --name mgd1-b --stage B --init data/merger/runs/mgd1-a/best.pt
    uv run python -m mttrain.merger.train2 --name mgd1-c --stage C --init data/merger/runs/mgd1-b/best.pt

Stages (owner, 2026-11-23): A, the previous output is the truth (one step each at the newest three frames); B, the
previous output is deliberately wrong (truth with noise or larger arm offsets, or the base pose: the body-led
combination), so the merger learns to pull a wrong pose back; C, rollouts on its own output over `--rollout` frames
(gradients through the rollout), starting from the base pose or a wrong truth. Losses as `train` (`loss_fn`) per
window of three consecutive frames. The lever (0 = stable, 1 = responsive) is drawn per batch: it scales the
rotation / position / global losses (0.5 + lever) against the acceleration losses (0.5 + 1.5 (1 - lever)) and an
output-acceleration penalty ((1 - lever) * W_SMOOTH). Validation is always a cold-start rollout on its own output
(as live: from the base pose) at lever 0.5; `mg_*` metrics at its last three frames, comparable to `train`'s.
Resumable (`--resume`, last.pt).
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..hands.model import OUT_IDX
from ..losses import POS_IDX, losses as body_losses, metrics as body_metrics
from ..skeleton import OUT_JOINTS, fk
from . import batch as BT
from .batch import MERGER, geodesic, globals_from_locals
from .model import frame_inputs
from .model2 import MergerDelta, base_state, step
from .train import GLOBAL_J, SCORE, WEIGHTS

RUNS = MERGER / "runs"
HIST = 8  # history frames before the first stepped frame (`model.OFFSETS` up to 8 back)
W_SMOOTH = 2.0


def truth_state(b, k):
    G = globals_from_locals(b["target"]["rot"][:, k])
    f = b["target"]["fingers"][:, k][..., OUT_IDX]
    return {"G": G, "fingers": f, "root": b["target"]["root"][:, k], "up": b["target"]["up"][:, k]}


def rand_rot(shape, sd_rad, gen, dev):
    """Random rotations (shape..., 3, 3), per-axis sd `sd_rad` (tensor broadcastable to shape)."""
    v = torch.randn(*shape, 3, generator=gen, device=dev) * sd_rad[..., None]
    return BT.rotvec_to_mat(v)


def perturb(st, gen, dev, arm_deg=15.0, deg=5.0):
    """A deliberately wrong previous state: small noise on everything, larger offsets on the arm chain."""
    B = st["G"].shape[0]
    sd = torch.full((B, len(OUT_JOINTS)), math.radians(deg), device=dev)
    for s in "lr":
        for j in ("uparm", "lowarm", "wrist_twist", "wrist"):
            sd[:, OUT_JOINTS.index(f"{s}_{j}")] = math.radians(arm_deg)
    sd = sd * torch.rand(B, 1, generator=gen, device=dev) * 2  # 0..2x per sample
    G = rand_rot((B, len(OUT_JOINTS)), sd, gen, dev) @ st["G"]
    f = st["fingers"] + torch.randn(st["fingers"].shape, generator=gen, device=dev) * 0.1
    root = st["root"] + torch.randn(st["root"].shape, generator=gen, device=dev) * 0.03
    up = torch.nn.functional.normalize(st["up"] + torch.randn(st["up"].shape, generator=gen, device=dev) * 0.03, dim=-1)
    return {"G": G, "fingers": f, "root": root, "up": up}


def mix_states(a, b_, pick):
    """Per sample: state a where pick (B,) else b_."""
    m = lambda x, y: torch.where(pick.reshape(-1, *([1] * (x.dim() - 1))), x, y)
    return {k: m(a[k], b_[k]) for k in a}


def window_loss(b, frames, outs, box, w, lever):
    """Losses (as `train.loss_fn`) on three consecutive stepped frames, lever-weighted."""
    L = torch.stack([o[1] for o in outs], 1)
    ls = torch.stack([o[2] for o in outs], 1)
    f = torch.stack([o[0]["fingers"] for o in outs], 1)
    fs = torch.stack([o[3] for o in outs], 1)
    aux = {"root": torch.stack([o[0]["root"] for o in outs], 1), "root_log_s": torch.stack([o[4] for o in outs], 1),
           "up": torch.stack([o[0]["up"] for o in outs], 1)}
    tg = {k: v[:, frames] for k, v in b["target"].items() if k != "seated"}
    tg["seated"] = b["target"]["seated"]
    r = 0.5 + lever
    weights = {**WEIGHTS, "rot": WEIGHTS["rot"] * r, "pos": WEIGHTS["pos"] * r, "con": w["con"]}
    total, parts = body_losses(L, ls, tg, box, weights, aux)
    G, P = fk(L, tg["off"])
    Gt, Pt = fk(tg["rot"], tg["off"])
    l_glob = torch.rad2deg(geodesic(G[..., GLOBAL_J, :, :], Gt[..., GLOBAL_J, :, :])).mean() / 10.0
    tf = tg["fingers"][..., OUT_IDX]
    l_f = (torch.abs(f - tf) * torch.exp(-fs) + fs).mean()
    acc = lambda x: x[:, 2] - 2 * x[:, 1] + x[:, 0]
    l_acc = (acc(P[..., POS_IDX, :]) - acc(Pt[..., POS_IDX, :])).norm(dim=-1).mean() * 10 + \
        torch.abs(acc(f) - acc(tf)).mean()
    l_smooth = acc(P[..., POS_IDX, :]).norm(dim=-1).mean() * 10
    s = 0.5 + 1.5 * (1 - lever)
    total = total + w["glob"] * r * l_glob + w["fing"] * l_f + w["acc"] * s * l_acc + W_SMOOTH * (1 - lever) * l_smooth
    parts.update(glob=l_glob.item(), fing=l_f.item(), acc=l_acc.item(), smooth=l_smooth.item())
    return total, parts


def rollout(model, b, feats, start, n0, lever_t, teacher=None):
    """Step frames n0..K-1. teacher: None (own output), or a function k -> previous state for frame k."""
    K = feats.shape[1]
    st, outs = start, []
    for k in range(n0, K):
        prev = st if teacher is None else teacher(k)
        new, L, ls, fls, rls = step(model, feats, k, prev, lever_t)
        outs.append((new, L, ls, fls, rls))
        st = new
    return outs


@torch.no_grad()
def evaluate(model, val, box, lever=0.5):
    """Cold-start rollouts on its own output (as live), metrics at the last three frames: merger and base."""
    acc, n = {}, 0
    for b in val:
        feats = frame_inputs(b, model.nj, True)
        B, K = feats.shape[:2]
        lt = torch.full((B,), lever, device=feats.device)
        outs = rollout(model, b, feats, base_state(b, HIST - 1), HIST, lt)
        L = torch.stack([o[1] for o in outs[-3:]], 1)
        f = torch.stack([o[0]["fingers"] for o in outs[-3:]], 1)
        tg = {k: v[:, -3:] for k, v in b["target"].items() if k != "seated"}
        tg["seated"] = b["target"]["seated"]
        G_t, P_t = fk(tg["rot"], tg["off"])
        rows = {"mg": (L, f), "base": (b["base"][:, -3:], torch.stack([b["hand"][s]["fingers"][:, -3:] for s in "lr"], 2))}
        for name, (R, fing) in rows.items():
            m = body_metrics(R, tg, box)
            G, P = fk(R, tg["off"])
            ang = torch.rad2deg(geodesic(G, G_t))
            for j in ("l_wrist", "r_wrist", "c_head", "l_lowarm"):
                m[f"glob_{j}"] = ang[..., OUT_JOINTS.index(j)].mean().item()
            a = lambda x: x[:, 2] - 2 * x[:, 1] + x[:, 0]
            m["acc_cm"] = ((a(P) - a(P_t)).norm(dim=-1).mean() * 100).item()
            m["acc_abs_cm"] = (a(P).norm(dim=-1).mean() * 100).item()
            fe = torch.rad2deg(torch.abs(fing - tg["fingers"][..., OUT_IDX]).mean(-1))
            ins = tg["inside"]
            m["fing_deg_in"] = fe[ins].mean().item()
            for k, v in m.items():
                acc[f"{name}_{k}"] = acc.get(f"{name}_{k}", 0.0) + v
        # drift: arm error over the rollout, first vs last third
        Lall = torch.stack([o[1] for o in outs], 1)
        Gm, _ = fk(Lall, b["target"]["off"][:, HIST:])
        Gtr, _ = fk(b["target"]["rot"][:, HIST:], b["target"]["off"][:, HIST:])
        e = torch.rad2deg(geodesic(Gm, Gtr))[..., [OUT_JOINTS.index(j) for j in ("l_lowarm", "r_lowarm", "l_wrist", "r_wrist")]]
        t3 = max(1, e.shape[1] // 3)
        acc["drift_first"] = acc.get("drift_first", 0.0) + e[:, :t3].mean().item()
        acc["drift_last"] = acc.get("drift_last", 0.0) + e[:, -t3:].mean().item()
        acc["acc_true_cm"] = acc.get("acc_true_cm", 0.0) + ((P_t[:, 2] - 2 * P_t[:, 1] + P_t[:, 0]).norm(dim=-1).mean() * 100).item()
        n += 1
    return {k: round(v / n, 4) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--stage", choices=["A", "B", "C"], required=True)
    ap.add_argument("--init", default=None, help="checkpoint to start from (previous stage's best.pt)")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rollout", type=int, default=12, help="stage C: frames per rollout (10 Hz)")
    ap.add_argument("--val-rollout", type=int, default=12)
    ap.add_argument("--jitter-deg", type=float, default=0.75)
    ap.add_argument("--w-glob", type=float, default=1.0)
    ap.add_argument("--w-fing", type=float, default=1.0)
    ap.add_argument("--w-acc", type=float, default=2.0)
    ap.add_argument("--w-con", type=float, default=WEIGHTS["con"])
    ap.add_argument("--val", type=int, default=12, help="validation batches (of --batch / 2)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pool", default=str(MERGER / "pool"))
    ap.add_argument("--m1", default=str(MERGER.parent / "m1" / "runs" / "m1-v14" / "best.pt"))
    ap.add_argument("--v2calib", default=str(MERGER / "calib" / "v2-m1-v14.json"))
    ap.add_argument("--smoke", action="store_true", help="a few steps and one small validation (code check)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.smoke:
        a.steps, a.val, a.eval_every, a.batch = 20, 1, 10, 16
    # validation: cold-start rollouts of val_rollout frames
    BT.K = HIST + a.val_rollout
    vb = BT.MergerBatches("val", dev, seed=1000, pool=Path(a.pool), m1=Path(a.m1), v2calib=a.v2calib)
    val = [vb.sample(max(2, a.batch // 2), jitter_deg=0.0, gap=True) for _ in range(a.val)]
    del vb
    BT.K = HIST + (a.rollout if a.stage == "C" else 3)
    tb = BT.MergerBatches("train", dev, seed=a.seed, pool=Path(a.pool), m1=Path(a.m1), v2calib=a.v2calib)
    box = torch.load(a.m1, map_location="cpu", weights_only=False)["box"].to(dev)
    if box.shape[1] < len(OUT_JOINTS):
        pad = torch.tensor([-10.0, 10.0], device=dev)[:, None, None].expand(2, len(OUT_JOINTS) - box.shape[1], 3)
        box = torch.cat([box, pad], 1)
    print(f"validation and batches ready in {time.time() - t0:.0f}s (stage {a.stage}, K={BT.K})", flush=True)
    model = MergerDelta().to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
        print(f"initialized from {a.init}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr if not a.init else a.lr * 0.5, weight_decay=1e-4)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(min(s, a.steps) / a.steps * math.pi)))
    w = {"glob": a.w_glob, "fing": a.w_fing, "acc": a.w_acc, "con": a.w_con}
    cfg = vars(a)
    start, best = 0, float("inf")
    gen = tb.gen
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"]); torch.set_rng_state(ck["torch_rng"])
        start, best = ck["step"], ck.get("best", best)
        print(f"resumed at step {start}", flush=True)
    else:
        rec = {"step": 0, **evaluate(model, val, box)}
        print(json.dumps(rec), flush=True)
        with open(out / "log.jsonl", "a") as fl:
            fl.write(json.dumps(rec) + "\n")
    model.train()
    for it in range(start + 1, a.steps + 1):
        b = tb.sample(a.batch, jitter_deg=a.jitter_deg, gap=True)
        feats = frame_inputs(b, model.nj, True)
        B, K = feats.shape[:2]
        lever = torch.rand((), generator=gen, device=dev)
        lt = lever.expand(B)
        if a.stage in ("A", "B"):
            def teacher(k):
                st = truth_state(b, k - 1)
                if a.stage == "A":
                    return st
                pick = torch.rand(B, generator=gen, device=dev)
                wrong = perturb(st, gen, dev)
                based = base_state(b, k - 1)
                return mix_states(based, mix_states(wrong, st, pick < 0.9), pick < 0.35)
            outs = rollout(model, b, feats, None, K - 3, lt, teacher=teacher)
            loss, parts = window_loss(b, list(range(K - 3, K)), outs, box, w, lever)
        else:
            pick = torch.rand(B, generator=gen, device=dev) < 0.5
            start_st = mix_states(base_state(b, HIST - 1), perturb(truth_state(b, HIST - 1), gen, dev), pick)
            outs = rollout(model, b, feats, start_st, HIST, lt)
            loss, parts, nw = 0.0, {}, 0
            for i in range(0, len(outs) - 2, 2):  # overlapping windows of three stepped frames
                l_, p_ = window_loss(b, list(range(HIST + i, HIST + i + 3)), outs[i:i + 3], box, w, lever)
                loss = loss + l_; nw += 1
                parts = {k: parts.get(k, 0.0) + v for k, v in p_.items()}
            loss = loss / nw
            parts = {k: v / nw for k, v in parts.items()}
        if not torch.isfinite(loss):
            print(f"step {it}: non-finite loss, skipped", flush=True)
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % a.eval_every == 0 or it == a.steps:
            model.eval()
            m = evaluate(model, val, box)
            model.train()
            score = sum(m[f"mg_{k}"] for k in SCORE) + 0.5 * max(0.0, m["drift_last"] - m["drift_first"])
            rec = {"step": it, "sec": round(time.time() - t0), "loss": round(float(loss), 4), "lever": round(float(lever), 2),
                   **{k: round(v, 4) for k, v in parts.items()}, **m}
            print(json.dumps(rec), flush=True)
            with open(out / "log.jsonl", "a") as fl:
                fl.write(json.dumps(rec) + "\n")
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "gen": gen.get_state(), "torch_rng": torch.get_rng_state(), "step": it, "config": cfg,
                  "metrics": m, "best": min(best, score), "kind": "delta"}
            torch.save(ck, out / "last.tmp.pt")
            (out / "last.tmp.pt").replace(out / "last.pt")
            if score < best:
                best = score
                torch.save(ck, out / "best.tmp.pt")
                (out / "best.tmp.pt").replace(out / "best.pt")


if __name__ == "__main__":
    main()
