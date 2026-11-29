"""CPU latency of the joint model per output frame (plan step 2): ONNX export, ONNX Runtime at 1 and N threads.

    uv run python -m mttrain.joint.bench [--d 128 --blocks 3 --fps 30 --threads 1,4 --out /tmp/joint.onnx]
"""

import argparse
import time

import numpy as np
import torch

from .model import FB_AGES, FB_DIM, HAND_DIM, HEAD_DIM, BODY_DIM, N_FB, JointModel, n_samples


def dummy(B, S, A):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3
    return (r(B, S, BODY_DIM), r(B, S, 2, HAND_DIM), r(B, S, HEAD_DIM),
            torch.linspace(0, 1.6, S)[None].expand(B, S).contiguous(), torch.ones(B, S, dtype=torch.bool),
            r(B, A, FB_DIM), torch.tensor([0.05, 0.1, 0.3, 0.8])[None, :A].expand(B, A).contiguous(),
            torch.ones(B, A, N_FB, dtype=torch.bool), torch.full((B,), 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--ff", type=int, default=256)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="/tmp/joint-bench.onnx")
    a = ap.parse_args()
    m = JointModel(d=a.d, blocks=a.blocks, ff=a.ff).eval()
    S, A = n_samples(a.fps), len(FB_AGES)
    x = dummy(1, S, A)
    nparam = sum(p.numel() for p in m.parameters())
    print(f"params {nparam / 1e6:.2f} M, history samples {S}, tokens {S * 18} + feedback {A * N_FB}", flush=True)
    names = ["body", "hands", "head", "age", "valid", "fb", "fb_age", "fb_present", "lever"]
    with torch.no_grad():
        torch.onnx.export(m, x, a.out, input_names=names, output_names=["o"], opset_version=17, dynamo=False)
    import onnxruntime as ort
    feed = {n: v.numpy() for n, v in zip(names, x)}
    for th in [int(t) for t in a.threads.split(",")]:
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = th, 1
        s = ort.InferenceSession(a.out, so, providers=["CPUExecutionProvider"])
        for _ in range(30):
            s.run(None, feed)
        ts = []
        for _ in range(a.n):
            t0 = time.perf_counter()
            s.run(None, feed)
            ts.append(time.perf_counter() - t0)
        ts = np.array(ts) * 1000
        print(f"ORT {th} thread(s): median {np.median(ts):.2f} ms, p90 {np.percentile(ts, 90):.2f} ms", flush=True)


if __name__ == "__main__":
    main()
