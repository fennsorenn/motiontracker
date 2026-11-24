"""Train merger v3 (plan `dev-notes/plans/m4-merger-v3.md`): absolute output (`model3`), staged training, path-based
losses (`losses3`), predicted poses, mixed detector rates (`batch3`), checkpoints chosen on renders (`rendereval`).

    uv run python -m mttrain.merger.train3 --name mga1-1 --stage 1 [--steps 8000]
    uv run python -m mttrain.merger.train3 --name mga1-2 --stage 2 --init data/merger/runs/mga1-1/best.pt
    uv run python -m mttrain.merger.train3 --name mga1-3 --stage 3 --init data/merger/runs/mga1-2/best.pt

Stages (owner, 2026-11-24):
1. the previous output is garbage at every step: fully random joint rotations, fingers, root and up, or another
   sequence's true pose (`--seconds` windows, teacher-forced);
2. the previous output is a mix per step: the truth (3 deg noise) 40%, the truth with deliberate errors 30%, the
   base pose 10%, random 10%, another sequence's pose 10%;
3. its own output over long stretches (`--seconds`, 10-18 s), gradients cut every `--tbptt` s, started from random,
   foreign, base or true poses (a quarter each), and for 30% of the sequences a random previous pose injected once
   at a random step.
The lever (0 = stable, 1 = responsive) is drawn per sample. One detector rate per batch (10-30 fps). Checkpoints are
scored on renders (`rendereval.SELECT`, lever 0.5) plus drift on a long real recording; best.pt = lowest score.
Resumable (`--resume`).
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..hands.model import OUT_IDX
from ..hands.skeleton import HandFK
from ..skeleton import OUT_JOINTS
from . import batch as BT
from .batch import MERGER, globals_from_locals
from .batch3 import BatchesV3, by_age
from .losses3 import HandPoints, window_loss
from .model import frame_inputs
from .model3 import SETS, MergerAbs, base_state, prev_vector
from .rendereval import AGES, RenderEval
from .train2 import mix_states, perturb, rand_rot

RUNS = MERGER / "runs"


def truth_state(b, k):
    return {"G": globals_from_locals(b["target"]["rot"][:, k]), "fingers": b["target"]["fingers"][:, k][..., OUT_IDX],
            "root": b["target"]["root"][:, k], "up": b["target"]["up"][:, k]}


class Garbage:
    """Random previous states: uniform random rotations per joint, fingers within their limits, root 0.5-3 m ahead
    within +-0.5 of the view axis, random up."""

    def __init__(self, dev, gen):
        hfk = HandFK()
        self.lo = torch.tensor(hfk.lo[OUT_IDX], dtype=torch.float32, device=dev)
        self.hi = torch.tensor(hfk.hi[OUT_IDX], dtype=torch.float32, device=dev)
        self.dev, self.gen = dev, gen

    def __call__(self, B):
        dev, g = self.dev, self.gen
        q = torch.nn.functional.normalize(torch.randn(B, len(OUT_JOINTS), 4, generator=g, device=dev), dim=-1)
        w, x, y, z = q.unbind(-1)
        G = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                         2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                         2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).unflatten(-1, (3, 3))
        f = self.lo + (self.hi - self.lo) * torch.rand(B, 2, len(OUT_IDX), generator=g, device=dev)
        zz = 0.5 + 2.5 * torch.rand(B, generator=g, device=dev)
        xy = (torch.rand(B, 2, generator=g, device=dev) - 0.5) * zz[:, None]
        up = torch.nn.functional.normalize(torch.randn(B, 3, generator=g, device=dev), dim=-1)
        return {"G": G, "fingers": f, "root": torch.cat([xy, zz[:, None]], -1), "up": up}


def foreign(b, k):
    """Another sequence's true pose at frame k (the batch rolled by one)."""
    st = truth_state(b, k)
    return {kk: v.roll(1, 0) for kk, v in st.items()}


def choose(u, options):
    """Per sample one of the states by u (B,) in [0, 1): options [(upper bound, state), ...] in increasing order."""
    res = options[-1][1]
    for hi, st in reversed(options[:-1]):
        res = mix_states(st, res, u < hi)
    return res


def stack_sets(outs):
    """List over frames of lists over SETS of dicts -> list over SETS of dicts of (B, T, ...)."""
    return [{k: torch.stack([o[s][k] for o in outs], 1) for k in outs[0][s]} for s in range(len(SETS))]


def targets(b, a, z):
    tg = {k: v[:, a:z] for k, v in b["target"].items() if k not in ("seated", "cof", "inside")}
    fut = {h: {k: v[:, a:z] for k, v in f.items()} for h, f in b["future"].items()}
    return tg, fut, b["target"]["cof"][:, a:z]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=None, help="default: 128 (stages 1, 2), 16 (stage 3)")
    ap.add_argument("--seconds", type=float, default=None, help="stepped seconds per sequence (default 1.5 / 1.5 / 12)")
    ap.add_argument("--tbptt", type=float, default=2.5, help="stage 3: seconds between gradient cuts")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--m1", default=str(MERGER.parent / "m1" / "runs" / "m1-v14" / "best.pt"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.batch = a.batch or (16 if a.stage == 3 else 128)
    a.seconds = a.seconds or (12.0 if a.stage == 3 else 1.5)
    if a.smoke:
        a.steps, a.eval_every, a.batch = 6, 3, 4
        a.seconds = min(a.seconds, 3.0)
    dev = torch.device(a.device)
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tb = BatchesV3("train", dev, seed=a.seed, m1=Path(a.m1), max_seconds=max(a.seconds, 3.0))
    gen = tb.gen
    garbage = Garbage(dev, gen)
    hp = HandPoints(dev)
    box = torch.load(a.m1, map_location="cpu", weights_only=False)["box"].to(dev)
    if box.shape[1] < len(OUT_JOINTS):
        pad = torch.tensor([-10.0, 10.0], device=dev)[:, None, None].expand(2, len(OUT_JOINTS) - box.shape[1], 3)
        box = torch.cat([box, pad], 1)
    rev = RenderEval(m1=Path(a.m1))
    print(f"batches and render evaluation ready in {time.time() - t0:.0f}s (stage {a.stage})", flush=True)
    model = MergerAbs().to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
        print(f"initialized from {a.init}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr if not a.init else a.lr * 0.5, weight_decay=1e-4)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(min(s, a.steps) / a.steps * math.pi)))
    cfg = vars(a)
    start, best = 0, float("inf")
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"]); torch.set_rng_state(ck["torch_rng"])
        start, best = ck["step"], ck.get("best", best)
        print(f"resumed at step {start}", flush=True)

    def evaluate(it, loss, parts):
        nonlocal best
        cpu = MergerAbs()
        cpu.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
        m = rev(cpu, 0.5)
        loss = float(loss.detach()) if torch.is_tensor(loss) else float(loss)
        rec = {"step": it, "sec": round(time.time() - t0), "loss": round(loss, 4),
               **{k: round(v, 4) for k, v in parts.items()}, **m}
        print(json.dumps(rec), flush=True)
        with open(out / "log.jsonl", "a") as fl:
            fl.write(json.dumps(rec) + "\n")
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "gen": gen.get_state(), "torch_rng": torch.get_rng_state(), "step": it, "config": cfg,
              "metrics": m, "best": min(best, m["score"]), "kind": "absolute"}
        torch.save(ck, out / "last.tmp.pt")
        (out / "last.tmp.pt").replace(out / "last.pt")
        if m["score"] < best:
            best = m["score"]
            torch.save(ck, out / "best.tmp.pt")
            (out / "best.tmp.pt").replace(out / "best.pt")

    if start == 0 and not a.resume:
        evaluate(0, float("nan"), {})
    model.train()
    for it in range(start + 1, a.steps + 1):
        b = tb.sample(a.batch, a.seconds, jitter_deg=0.75)
        feats = frame_inputs(b, model.nj, True)
        B, K = feats.shape[:2]
        tt = b["t"]
        hidx = by_age(tt, tt, AGES.to(dev))  # (B, K, O)
        x_at = lambda k: feats.gather(1, hidx[:, k, :, None].expand(B, hidx.shape[-1], feats.shape[-1]))
        dt_at = lambda k: (tt[:, k] - tt[:, k - 1])
        lever = torch.rand(B, generator=gen, device=dev)
        first, fps = b["first"], b["fps"]
        opt.zero_grad()
        if a.stage in (1, 2):
            outs = []
            for k in range(first, K):
                if a.stage == 1:
                    pick = torch.rand(B, generator=gen, device=dev) < 0.5
                    prev = mix_states(garbage(B), foreign(b, k - 1), pick)
                else:
                    u = torch.rand(B, generator=gen, device=dev)
                    tr = truth_state(b, k - 1)
                    sd = torch.full(tr["G"].shape[:2], math.radians(3.0), device=dev)
                    tr_n = dict(tr, G=rand_rot(tr["G"].shape[:2], sd, gen, dev) @ tr["G"])
                    prev = choose(u, [(0.4, tr_n), (0.7, perturb(tr, gen, dev)), (0.8, base_state(b, k - 1)),
                                      (0.9, garbage(B)), (1.0, foreign(b, k - 1))])
                outs.append(model(x_at(k), prev_vector(prev), lever, dt_at(k)))
            tg, fut, cof = targets(b, first, K)
            loss, parts = window_loss(stack_sets(outs), tg, fut, fps, lever, hp, box, cof)
            if not torch.isfinite(loss):
                print(f"step {it}: non-finite loss, skipped", flush=True)
                continue
            loss.backward()
        else:
            u = torch.rand(B, generator=gen, device=dev)
            st = choose(u, [(0.25, garbage(B)), (0.5, foreign(b, first - 1)), (0.75, base_state(b, first - 1)),
                            (1.0, truth_state(b, first - 1))])
            inj = torch.where(torch.rand(B, generator=gen, device=dev) < 0.3,
                              torch.randint(first + 1, K, (B,), generator=gen, device=dev), torch.full((B,), -1, device=dev))
            chunk = max(3, int(round(a.tbptt * fps)))
            loss_sum, parts_sum, n = 0.0, {}, 0
            bad = False
            for c0 in range(first, K, chunk):
                c1 = min(K, c0 + chunk)
                if c1 - c0 < 3:
                    break
                st = {k: v.detach() for k, v in st.items()}
                outs = []
                for k in range(c0, c1):
                    hit = inj == k
                    if hit.any():
                        st = mix_states(garbage(B), st, hit)
                    o = model(x_at(k), prev_vector(st), lever, dt_at(k))
                    outs.append(o)
                    st = {kk: o[0][kk] for kk in ("G", "fingers", "root", "up")}
                tg, fut, cof = targets(b, c0, c1)
                loss, parts = window_loss(stack_sets(outs), tg, fut, fps, lever, hp, box, cof)
                if not torch.isfinite(loss):
                    bad = True
                    break
                (loss * (c1 - c0) / (K - first)).backward()
                loss_sum += float(loss.detach()) * (c1 - c0) / (K - first)
                parts_sum = {k: parts_sum.get(k, 0.0) + v * (c1 - c0) / (K - first) for k, v in parts.items()}
            if bad:
                print(f"step {it}: non-finite loss, skipped", flush=True)
                opt.zero_grad()
                continue
            loss, parts = torch.tensor(loss_sum), parts_sum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 100 == 0:
            print(json.dumps({"step": it, "sec": round(time.time() - t0), "fps": fps, "loss": round(float(loss.detach()), 4),
                              **{k: round(v, 4) for k, v in parts.items()}}), flush=True)
        if it % a.eval_every == 0 or it == a.steps:
            evaluate(it, loss, parts)
            model.train()


if __name__ == "__main__":
    main()
