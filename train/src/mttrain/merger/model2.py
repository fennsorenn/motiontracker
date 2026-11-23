"""Merger v2 (plan `dev-notes/plans/m4-merger-deltas.md`): part outputs over a short history plus the merger's own
previous output -> a correction on that previous output (pose deltas), with a responsiveness lever as input.

Inputs per call: the part-output history (`model.frame_inputs` at `model.OFFSETS`, as `mg3`), the previous output
(per body joint the global rotation, 6D; per hand the finger parameters; the root position and up direction) and the
lever in [0, 1] (0 = stable, 1 = responsive). Outputs: per body joint a rotation applied to the previous global
(G = G_prev R(res), as `mg3` applies its residuals to the base), a log scale; per hand finger deltas on the previous fingers and log scales; root and up
corrections relative to the previous root and up (`model.apply_root` on them). No input source is the starting point:
which source to trust comes from the training data only (owner, 2026-11-23). The last layer starts at zero, so an
untrained merger holds its previous output; at session start and after a reset the previous output is the base pose
(the hand-written combination, `batch.combine`).
"""

import torch
from torch import nn

from ..model import IDENTITY_6D, rot6d_to_mat
from .batch import globals_from_locals, locals_from_globals
from .model import NF, NJ, OFFSETS, apply_root, frame_dim, history, to6d

PREV_DIM = NJ * 6 + 2 * NF + 3 + 3


def prev_vector(G, fingers, root, up):
    """Previous output -> (..., PREV_DIM): globals (..., NJ, 3, 3), fingers (..., 2, NF), root (..., 3), up (..., 3)."""
    return torch.cat([to6d(G).flatten(-2), fingers.flatten(-2), root, up], -1)


class MergerDelta(nn.Module):
    def __init__(self, enc=128, hidden=512, nj=NJ):
        super().__init__()
        n = len(OFFSETS)
        self.nj, self.root = nj, True
        self.frame = nn.Sequential(nn.Linear(frame_dim(nj, True), 256), nn.GELU(), nn.Linear(256, enc))
        self.offset_emb = nn.Parameter(torch.zeros(n, enc))
        self.prev = nn.Sequential(nn.Linear(PREV_DIM + 1, 256), nn.GELU(), nn.Linear(256, enc))
        self.n_out = nj * 7 + 2 * NF * 2 + 8
        din = (2 * n - 1) * enc + enc
        self.mlp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, self.n_out))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, prev, lever):
        """x (..., len(OFFSETS), FRAME_DIM) newest first, prev (..., PREV_DIM), lever (...,) -> dict as `Merger`:
        res (..., NJ, 3, 3) on the previous globals, log_s, fingers_res, fingers_log_s, root_res, root_log_s, up_res."""
        e = self.frame(x) + self.offset_emb
        h = torch.cat([e, e[..., :-1, :] - e[..., 1:, :]], -2).flatten(-2)
        p = self.prev(torch.cat([prev, lever[..., None]], -1))
        o = self.mlp(torch.cat([h, p], -1))
        nj = self.nj
        r = o[..., :nj * 6].unflatten(-1, (nj, 6))
        k = nj * 6
        f = k + nj + 2 * NF
        a = o[..., f + 2 * NF:]
        return {"res": rot6d_to_mat(r + IDENTITY_6D.to(r)), "log_s": o[..., k:k + nj],
                "fingers_res": o[..., k + nj:f].unflatten(-1, (2, NF)),
                "fingers_log_s": o[..., f:f + 2 * NF].unflatten(-1, (2, NF)),
                "root_res": a[..., :3], "root_log_s": a[..., 3:5], "up_res": a[..., 5:8]}


def step(model, feats, newest, state, lever):
    """One merger step at frame `newest`: feats (B, K, D) oldest first, state dict G (B, NJ, 3, 3), fingers (B, 2, NF),
    root (B, 3), up (B, 3), lever (B,) -> (new state, locals (B, NJ, 3, 3), log_s, fingers_log_s, root_log_s)."""
    out = model(history(feats, newest), prev_vector(state["G"], state["fingers"], state["root"], state["up"]), lever)
    G = state["G"] @ out["res"]
    root, up = apply_root(state["root"], state["up"], out)
    new = {"G": G, "fingers": state["fingers"] + out["fingers_res"], "root": root, "up": up}
    return new, locals_from_globals(G), out["log_s"], out["fingers_log_s"], out["root_log_s"]


def base_state(b, frame):
    """The starting state at a batch frame: the base pose, the hand model's fingers, the body model's root and up."""
    return {"G": globals_from_locals(b["base"][:, frame]),
            "fingers": torch.stack([b["hand"][s]["fingers"][:, frame] for s in "lr"], 1),
            "root": b["body"]["root"][:, frame], "up": b["body"]["up"][:, frame]}
