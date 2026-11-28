"""Joint model training (plan `dev-notes/plans/m5-joint-model.md`, step 4).

Stages:
- A (`--stage 1`): teacher-forced feedback, pretrained part encoders frozen. Every target frame of a window is its own
  item (history and feedback built from the batch); the window loss runs over the K consecutive frames. Feedback
  per sequence and part: absent, truth with noise, perturbed, a foreign sequence's, garbage; 30% switch mode at a
  random frame (history going bad in stretches, one part at a time).
- B (`--stage 2`): own-output rollouts (10-16 s, truncated backpropagation), the fed-back history from the model's
  own outputs, still broken per part in some sequences.
- C (`--stage 3`, optional): as A with the encoders unfrozen at a tenth of the learning rate; kept only if the hand
  metrics on the renders hold.

Evaluation on the render subset (`joint.eval.JointEval`, real MediaPipe output) at lever 0.5 every `--eval-every`
steps selects `best.pt`; lever sensitivity (lag and wiggle at lever 0 vs 1) logged with it.

    uv run python -m mttrain.joint.train --name ja1 --stage 1 --hand-enc data/joint/runs/jh1/best.pt \
        --body-enc data/m1/runs/jb1/best.pt [--device cuda:1] [--resume]
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from mtcore.paths import DATA

from ..merger.losses3 import HandPoints
from ..merger.train3 import Garbage
from ..skeleton import OUT_JOINTS
from .batch import HAND_LOST, JointBatches
from .eval import JOINT, JointEval
from .losses import joint_loss
from .model import FB_AGES, FB_DIM, FB_PARTS, N_FB, JointModel, fb_slices, fb_vector
from .pretrain import encoder_state

RUNS = JOINT / "runs"
ENC_PREFIX = ("body_enc.", "palm_enc.", "fing_enc.")
# feedback modes and their shares (per sequence and part)
ABSENT, NOISY, PERTURBED, FOREIGN, GARBAGE, OWN = range(6)
SHARES_A = ((ABSENT, 0.35), (NOISY, 0.40), (PERTURBED, 0.12), (FOREIGN, 0.06), (GARBAGE, 0.07))
SHARES_B = ((OWN, 0.70), (ABSENT, 0.15), (PERTURBED, 0.07), (FOREIGN, 0.03), (GARBAGE, 0.05))
P_SWITCH = 0.3


def part_of_dim():
    p = torch.empty(FB_DIM, dtype=torch.long)
    for i, (n, idx) in enumerate(fb_slices().items()):
        p[idx] = i
    return p


def draw(shape, shares, gen, dev):
    u = torch.rand(shape, generator=gen, device=dev)
    out = torch.full(shape, shares[-1][0], dtype=torch.long, device=dev)
    c = 0.0
    for mode, w in shares:
        hit = (u >= c) & (u < c + w)
        out = torch.where(hit, torch.full_like(out, mode), out)
        c += w
    return out


def modes(B, K, shares, gen, dev):
    """(B, K, N_FB) feedback mode per frame: one per sequence and part, switching at a random frame for P_SWITCH."""
    m1, m2 = draw((B, N_FB), shares, gen, dev), draw((B, N_FB), shares, gen, dev)
    sw = torch.where(torch.rand(B, N_FB, generator=gen, device=dev) < P_SWITCH,
                     torch.randint(1, max(2, K), (B, N_FB), generator=gen, device=dev), torch.full((B, N_FB), K + 1, device=dev))
    k = torch.arange(K, device=dev)[None, :, None]
    return torch.where(k >= sw[:, None], m2[:, None], m1[:, None])


def compose(mode, vecs, pod):
    """mode (B, K, N_FB), vecs {mode: (B, K, A, FB_DIM)} -> fed-back vectors (B, K, A, FB_DIM), present (B, K, A, N_FB)."""
    md = mode[..., pod][:, :, None, :]  # (B, K, 1, FB_DIM)
    any_v = next(iter(vecs.values()))
    out = torch.zeros_like(any_v)
    for m, v in vecs.items():
        out = torch.where(md == m, v, out)
    A = any_v.shape[2]
    present = (mode != ABSENT)[:, :, None, :].expand(-1, -1, A, -1)
    return out, present


def broken(tv, gen, dev, garbage):
    """Truth vectors (B, K, A, FB_DIM) -> {mode: vectors} for the broken modes."""
    B = tv.shape[0]
    n = lambda *s: torch.randn(*s, generator=gen, device=dev)
    pert = tv + 0.3 * n(B, 1, 1, FB_DIM)
    g = fb_vector(garbage(B))[:, None, None, :].expand_as(tv) + 0.02 * n(*tv.shape)
    return {PERTURBED: pert, FOREIGN: tv.roll(1, 0), GARBAGE: g}


def noisy(tv, gen, dev):
    B = tv.shape[0]
    n = lambda *s: torch.randn(*s, generator=gen, device=dev)
    return tv + 0.05 * n(B, 1, 1, FB_DIM) + 0.01 * n(*tv.shape)


def flat(x):
    return x.flatten(0, 1)


def stack_out(o, B, K):
    """Model outputs over B * K items -> list over sets of dicts (B, K, ...)."""
    res = []
    for s in o:
        res.append({k: v.unflatten(0, (B, K)) for k, v in s.items() if torch.is_tensor(v)})
    aux = {k: v.unflatten(0, (B, K)) for k, v in o[0]["aux"].items()}
    return res, aux


def targets(b):
    tg = {k: v for k, v in b["target"].items() if k not in ("cof", "inside")}
    return tg, b["future"], b["target"]["cof"]


def interp_hist(vecs, vt, tq):
    """Stored output vectors (B, n, D) at times vt (B, n), query times tq (B, A) -> (B, A, D), ok (B, A)."""
    n = vt.shape[1]
    i0 = (torch.searchsorted(vt.contiguous(), tq.contiguous(), right=True) - 1)
    ok = i0 >= 0
    i0 = i0.clamp(0, n - 1)
    i1 = (i0 + 1).clamp(max=n - 1)
    t0, t1 = vt.gather(1, i0), vt.gather(1, i1)
    w = ((tq - t0) / (t1 - t0).clamp_min(1e-4)).clamp(0, 1)
    w = torch.where(i1 == i0, torch.zeros_like(w), w)
    g = lambda i: vecs.gather(1, i[..., None].expand(*i.shape, vecs.shape[-1]))
    return g(i0) * (1 - w[..., None]) + g(i1) * w[..., None], ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--init", default=None, help="stages 2, 3: start from this checkpoint")
    ap.add_argument("--hand-enc", default=str(RUNS / "jh1" / "best.pt"))
    ap.add_argument("--body-enc", default=str(DATA / "m1" / "runs" / "jb1" / "best.pt"))
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--items", type=int, default=768, help="stage 1/3: target frames per step (batch = items / K)")
    ap.add_argument("--batch", type=int, default=8, help="stage 2: sequences per step")
    ap.add_argument("--seconds", type=float, default=None, help="default 1.5 (stages 1, 3) / 10 (stage 2)")
    ap.add_argument("--tbptt", type=float, default=2.0, help="stage 2: seconds between gradient cuts")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--keep-ckpts", action="store_true", help="also keep every evaluated step's weights (step<N>.pt, model only):"
                    " real-recording metrics per step afterwards (tools/joint/real_metrics.py)")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-arm-calib", action="store_true", help="without the realistic arm landmark errors")
    ap.add_argument("--hand-input", action="store_true", help="the hand tokens' own estimate as an explicit head input")
    ap.add_argument("--pool", default=None, help="merger pool directory (default data/merger/pool)")
    ap.add_argument("--p-real", type=float, default=0.0, help="share of steps on real rendered sequences (renderdata)")
    ap.add_argument("--fast", action="store_true", help="the strong anti-jitter terms (losses.W_FAST_X / W_FAST_REL)")
    ap.add_argument("--fast-scale", type=float, default=1.0, help="scale of the anti-jitter terms (lag trade-off)")
    ap.add_argument("--hand-loss", default=str(JOINT / "calib" / "handloss.json"), help="pose-dependent hand dropout; 'none'")
    ap.add_argument("--old-hands", action="store_true", help="the previous hand observation model (white wrist noise, 0.85x size)")
    ap.add_argument("--m1", default=str(DATA / "m1" / "runs" / "m1-v14" / "best.pt"), help="limit box (and batches)")
    ap.add_argument("--next", action="store_true", help="the next run's loss terms (losses.NEXT): body depth, shoulders, up, zigzag")
    ap.add_argument("--next-weights", default=None, help="JSON overriding losses.NEXT weights, e.g. '{\"depth_move\": 10}'")
    ap.add_argument("--lever-smooth", action="store_true", help="anti-jitter terms only toward the calm end of the lever")
    ap.add_argument("--hand-residual", action="store_true", help="main wrists and fingers as corrections of the hand tokens' estimate")
    ap.add_argument("--p-close", type=float, default=0.0, help="share of webcam-close cameras in the generator")
    ap.add_argument("--no-close-renders", action="store_true", help="leave the close-framing renders (close3) out of the real mix")
    ap.add_argument("--pose-hand-calib", default=str(JOINT / "calib" / "posehands.json"),
                    help="realistic pose hand point errors (gpugen.posehands); 'none' to disable")
    ap.add_argument("--fb-late", default=None, help="'p,max_s': late fed-back truth (JointBatches.fb_late)")
    ap.add_argument("--roll-bursts", type=float, default=0.0, help="probability of forearm roll bursts per sequence and side")
    ap.add_argument("--wrist-vel", type=float, default=0.0, help="weight of the wrist angular velocity term (losses.wrist_velocity)")
    ap.add_argument("--wrist-slow", type=float, default=0.0, help="weight of the wrists' slow-band rotation error (losses.wrist_slow)")
    ap.add_argument("--lost-zigzag", type=float, default=0.0, help="weight of the lost-hand wrist zigzag term (losses.lost_wrist_zigzag)")
    a = ap.parse_args()
    a.seconds = a.seconds or (10.0 if a.stage == 2 else 1.5)
    if a.smoke:
        a.steps, a.eval_every, a.items, a.batch = 4, 2, 96, 2
        a.seconds = min(a.seconds, 2.0)
    dev = torch.device(a.device)
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tb = JointBatches("train", dev, seed=a.seed, m1=Path(a.m1), max_seconds=max(a.seconds, 3.0),
                      hand_loss=None if a.hand_loss == "none" else a.hand_loss, realistic_hands=not a.old_hands,
                      **({"pool": Path(a.pool)} if a.pool else {}))
    gen = tb.gen
    if a.pose_hand_calib != "none":
        cal = json.load(open(a.pose_hand_calib))
        tb.body.hand_degrade = cal["degrade"]
        tb.body.arm_degrade = cal.get("arm") if not a.no_arm_calib else None
    garbage = Garbage(dev, gen)
    hp = HandPoints(dev)
    box = torch.load(a.m1, map_location="cpu", weights_only=False)["box"].to(dev)
    if box.shape[1] < len(OUT_JOINTS):
        pad = torch.tensor([-10.0, 10.0], device=dev)[:, None, None].expand(2, len(OUT_JOINTS) - box.shape[1], 3)
        box = torch.cat([box, pad], 1)
    ev = JointEval() if not a.smoke else None
    from .renderdata import INTERACTION_EVAL
    ev_int = JointEval(select=INTERACTION_EVAL, name="interaction") if not a.smoke else None  # keypose1 seq08-11
    # the owner's webcam framing (2026-11-26): renders re-cut to his framing, real MediaPipe (`m4/renders/close2`)
    from .renderdata import CLOSE_EVAL
    ev_close = JointEval(select=CLOSE_EVAL, name="close2") if not a.smoke and a.next else None
    rb = None
    if a.p_real > 0:
        from .renderdata import RenderBatches, TRAIN_SETS
        if a.no_close_renders:  # own cache file: the shared one would be rebuilt (and raced) by runs with close3
            rb = RenderBatches(tb, [e for e in TRAIN_SETS if "close3" not in e],
                               cache=DATA / "joint" / "calib" / "render_train_cache_noclose.pt")
        else:
            rb = RenderBatches(tb)
        print(f"real render sequences: {len(rb.seqs)} (share {a.p_real})", flush=True)
    arch = {"hand_input": bool(a.hand_input), "hand_residual": bool(a.hand_residual)}
    from .losses import NEXT, W_FAST_REL, W_FAST_X
    fast = (W_FAST_X * a.fast_scale, W_FAST_REL * a.fast_scale) if a.fast else (0.0, 0.0)
    nxt = {**NEXT, **(json.loads(a.next_weights) if a.next_weights else {})} if a.next else {}
    tb.body.p_close = a.p_close
    if a.fb_late:
        tb.fb_late = tuple(float(v) for v in a.fb_late.split(","))
    tb.roll = a.roll_bursts
    if a.wrist_vel:
        nxt["wrist_vel"] = a.wrist_vel
    if a.wrist_slow:
        nxt["wrist_slow"] = a.wrist_slow
    if a.lost_zigzag:
        nxt["lost_zz"] = a.lost_zigzag
    print(f"lag experiments: fb-late {tb.fb_late}, roll bursts {tb.roll}, wrist-vel {a.wrist_vel}", flush=True)
    print(f"next-run terms {nxt or 'off'}, lever-smooth {a.lever_smooth}, hand-residual {a.hand_residual}, p-close {a.p_close}", flush=True)
    pod = part_of_dim().to(dev)
    print(f"batches and render evaluation ready in {time.time() - t0:.0f}s (stage {a.stage})", flush=True)
    model = JointModel(**arch).to(dev)
    model.checkpoint = True
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
        print(f"initialized from {a.init}", flush=True)
    else:
        for path, part in ((a.hand_enc, "hand"), (a.body_enc, "body")):
            sd = encoder_state(torch.load(path, map_location="cpu", weights_only=False), part)
            missing = model.load_state_dict(sd, strict=False)
            print(f"{part} encoders from {path}: {len(sd)} tensors", flush=True)
    enc = [p for n, p in model.named_parameters() if n.startswith(ENC_PREFIX)]
    rest = [p for n, p in model.named_parameters() if not n.startswith(ENC_PREFIX)]
    if a.stage == 3:
        groups = [{"params": rest, "lr": a.lr}, {"params": enc, "lr": a.lr * 0.1}]
    else:
        for p in enc:
            p.requires_grad_(False)
        groups = [{"params": rest, "lr": a.lr}]
    lr0 = a.lr * (0.5 if a.init else 1.0)
    for g in groups:
        g["lr"] = g["lr"] * lr0 / a.lr
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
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
        rec = {"step": it, "sec": round(time.time() - t0), "loss": round(float(loss), 4),
               **{k: round(v, 4) for k, v in parts.items()}}
        m = {}
        if ev is not None:
            cpu = JointModel(**arch)
            cpu.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
            m = ev(cpu, 0.5)
            m.update(ev.lever_check(cpu))
            mi = ev_int.model_metrics(cpu, 0.5, drift=False)
            for k in ("dir", "palm", "twist", "tip_cm", "tip_between_cm", "rel2d_cm", "hands_dist_cm", "fing_deg",
                      "lost_wrist_cm", "onset_jump_cm"):
                m[f"int_{k}"] = round(mi[k], 3) if mi[k] == mi[k] else None
            m["score_select"] = m["score"]
            m["score"] = round(m["score"] + 2 * mi["tip_between_cm"] + 2 * mi["hands_dist_cm"] + 2 * mi["rel2d_cm"], 4)
            if ev_close is not None:  # next run: the close set like the interaction set, plus the body checks (logged)
                mc = ev_close.model_metrics(cpu, 0.5, drift=False)
                for k in ("dir", "palm", "twist", "tip_cm", "tip_between_cm", "rel2d_cm", "hands_dist_cm", "fing_deg"):
                    m[f"close_{k}"] = round(mc[k], 3) if mc[k] == mc[k] else None
                m.update({f"close_{k}": round(v, 3) for k, v in ev_close.body_metrics(cpu).items()})
                m.update({f"sel_{k}": round(v, 3) for k, v in ev.body_metrics(cpu).items()})
                extra = [mc["tip_between_cm"], mc["hands_dist_cm"], mc["rel2d_cm"]]
                if any(v != v for v in extra):  # a NaN term would make every score NaN (no best checkpoint, no pilot choice)
                    print(f"close metrics with NaN: {extra}", flush=True)
                m["score"] = round(m["score"] + sum(2 * v for v in extra if v == v), 4)
            rec.update(m)
        print(json.dumps(rec), flush=True)
        with open(out / "log.jsonl", "a") as fl:
            fl.write(json.dumps(rec) + "\n")
        score = m.get("score", float("inf"))
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "gen": gen.get_state(), "torch_rng": torch.get_rng_state(), "step": it, "config": cfg,
              "metrics": m, "best": min(best, score), "arch": arch}
        torch.save(ck, out / "last.tmp.pt")
        (out / "last.tmp.pt").replace(out / "last.pt")
        if a.keep_ckpts and it > 0:
            torch.save({k: ck[k] for k in ("model", "step", "config", "metrics", "arch")}, out / f"step{it}.pt")
        if score < best or (ev is None and it == a.steps):
            best = min(best, score)
            torch.save(ck, out / "best.tmp.pt")
            (out / "best.tmp.pt").replace(out / "best.pt")

    if start == 0 and not a.resume:
        evaluate(0, float("nan"), {})
    model.train()
    nA = len(FB_AGES)
    for it in range(start + 1, a.steps + 1):
        opt.zero_grad()
        if a.stage in (1, 3):
            real = rb is not None and float(torch.rand(1, generator=gen, device=dev)) < a.p_real
            fps = 10.0 if real else tb.rate()
            K = int(math.ceil(a.seconds * fps)) + 1
            B = max(2, a.items // K)
            b = rb.sample(B, a.seconds) if real else tb.sample(B, a.seconds, fps=fps)
            x = b["x"]
            tv = torch.stack([fb_vector(s) for s in b["fb_truth"]], 2)  # (B, K, A, FB_DIM)
            vecs = {NOISY: noisy(tv, gen, dev), **broken(tv, gen, dev, garbage)}
            fb, present = compose(modes(B, K, SHARES_A, gen, dev), vecs, pod)
            lever = torch.rand(B, generator=gen, device=dev)
            o = model(flat(x["body"]), flat(x["hands"]), flat(x["head"]), flat(x["age"]), flat(x["valid"]), flat(fb),
                      flat(b["fb_age"]), flat(present), lever[:, None].expand(B, K).flatten())
            outs, aux = stack_out(o, B, K)
            tg, fut, cof = targets(b)
            loss, parts = joint_loss(outs, tg, fut, fps, lever, hp, box, b["fx"], cof, aux, fast, nxt, a.lever_smooth,
                                     hand_seen=x["hands"][:, :, 0, :, HAND_LOST] < 0.5)
            parts["real"] = float(real)
            if not torch.isfinite(loss):
                print(f"step {it}: non-finite loss, skipped", flush=True)
                continue
            loss.backward()
        else:
            B = a.batch
            real = rb is not None and float(torch.rand(1, generator=gen, device=dev)) < a.p_real
            b = rb.sample(B, a.seconds) if real else tb.sample(B, a.seconds)
            fps = b["fps"]
            x, tt = b["x"], b["t"]
            K = tt.shape[1]
            tv = torch.stack([fb_vector(s) for s in b["fb_truth"]], 2)
            mode = modes(B, K, SHARES_B, gen, dev)
            bv = broken(tv, gen, dev, garbage)
            lever = torch.rand(B, generator=gen, device=dev)
            chunk = max(3, int(round(a.tbptt * fps)))
            store, loss_sum, parts_sum, bad = [], 0.0, {}, False
            for c0 in range(0, K, chunk):
                c1 = min(K, c0 + chunk)
                if c1 - c0 < 3:
                    break
                store = [v.detach() for v in store]
                os_ = []
                for k in range(c0, c1):
                    ages = b["fb_age"][:, k]  # (B, A)
                    if store:
                        S = torch.stack(store, 1)
                        own, ok = interp_hist(S, tt[:, :k], tt[:, k:k + 1] - ages)
                    else:
                        own, ok = torch.zeros(B, nA, FB_DIM, device=dev), torch.zeros(B, nA, dtype=torch.bool, device=dev)
                    vk = {OWN: own[:, None], **{m: v[:, k:k + 1] for m, v in bv.items()}}
                    fbk, pres = compose(mode[:, k:k + 1], vk, pod)
                    pres = pres[:, 0] & torch.where((mode[:, k] == OWN)[:, None, :], ok[..., None], torch.ones_like(pres[:, 0]))
                    o = model(x["body"][:, k], x["hands"][:, k], x["head"][:, k], x["age"][:, k], x["valid"][:, k],
                              fbk[:, 0], ages, pres, lever)
                    os_.append(o)
                    store.append(fb_vector({kk: o[0][kk] for kk in ("G", "fingers", "root", "up")}))
                outs = [{kk: torch.stack([oo[s][kk] for oo in os_], 1) for kk in os_[0][s] if torch.is_tensor(os_[0][s][kk])}
                        for s in range(len(os_[0]))]
                aux = {kk: torch.stack([oo[0]["aux"][kk] for oo in os_], 1) for kk in os_[0][0]["aux"]}
                sl = lambda d: {kk: v[:, c0:c1] for kk, v in d.items()}
                tg, fut, cof = targets(b)
                loss, parts = joint_loss(outs, sl(tg), {h: sl(f) for h, f in fut.items()}, fps, lever, hp, box, b["fx"],
                                         cof[:, c0:c1], aux, fast, nxt, a.lever_smooth,
                                         hand_seen=x["hands"][:, c0:c1, 0, :, HAND_LOST] < 0.5)
                if not torch.isfinite(loss):
                    bad = True
                    break
                (loss * (c1 - c0) / K).backward()
                loss_sum += float(loss.detach()) * (c1 - c0) / K
                parts_sum = {kk: parts_sum.get(kk, 0.0) + v * (c1 - c0) / K for kk, v in parts.items()}
            if bad:
                print(f"step {it}: non-finite loss, skipped", flush=True)
                opt.zero_grad()
                continue
            loss, parts = torch.tensor(loss_sum), parts_sum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):  # a finite loss can still give non-finite gradients: never apply them
            print(f"step {it}: non-finite gradient, skipped", flush=True)
            opt.zero_grad()
            continue
        opt.step()
        sched.step()
        if it % 100 == 0 or a.smoke:
            print(json.dumps({"step": it, "sec": round(time.time() - t0), "fps": fps, "loss": round(float(loss.detach()), 4),
                              **{k: round(v, 4) for k, v in parts.items()}}), flush=True)
        if it % a.eval_every == 0 or it == a.steps:
            evaluate(it, float(loss.detach()), parts)
            model.train()


if __name__ == "__main__":
    main()
