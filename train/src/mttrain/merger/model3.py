"""Merger v3 (plan `dev-notes/plans/m4-merger-v3.md`): absolute output (owner, 2026-11-24: no correction on the
base pose, no delta on the previous output).

Inputs per call: the part-output history (`model.frame_inputs` at `model.OFFSETS`, 0.1 s steps, picked by age), the
merger's previous output (`prev_vector`), the responsiveness lever in [0, 1] (0 = stable, 1 = responsive) and the time
since the previous output (s; live 1/30-1/10).

Outputs, three pose sets (`SETS`: now, +50 ms, +100 ms), each with:
- `G` (..., NJ, 3, 3): global rotations (rest-relative, camera axes, as `skeleton.fk`): the root's directly, every
  other joint's relative to the root (G_j = G_root R_j), all from 6D;
- `fingers` (..., 2, NF): the finger parameters;
- `root` (..., 3): root position in the camera frame (x / z, y / z, log z), `up` (..., 3): up direction;
- `conf` (..., NJ + 3): log scales of the expected error per joint, per hand's fingers and of the root, trained on
  the detached error only (they can't lower the pose losses), for the runtime (fading the predicted sets).
"""

import math

import torch
from torch import nn

from ..model import IDENTITY_6D, rot6d_to_mat
from .model import NF, NJ, OFFSETS, frame_dim, to6d

SETS = (0.0, 0.05, 0.1)
PREV_DIM = NJ * 6 + 2 * NF + 3 + 3
N_CONF = NJ + 3


def prev_vector(st):
    """Previous output state {G, fingers, root, up} -> (..., PREV_DIM); rotations root-relative like the output."""
    G = st["G"]
    rel = G[..., :1, :, :].transpose(-1, -2) @ G
    rel = torch.cat([G[..., :1, :, :], rel[..., 1:, :, :]], -3)
    return torch.cat([to6d(rel).flatten(-2), st["fingers"].flatten(-2), st["root"], st["up"]], -1)


class MergerAbs(nn.Module):
    def __init__(self, enc=128, hidden=512):
        super().__init__()
        n = len(OFFSETS)
        self.nj, self.root = NJ, True
        self.frame = nn.Sequential(nn.Linear(frame_dim(NJ, True), 256), nn.GELU(), nn.Linear(256, enc))
        self.offset_emb = nn.Parameter(torch.zeros(n, enc))
        self.prev = nn.Sequential(nn.Linear(PREV_DIM + 2, 256), nn.GELU(), nn.Linear(256, enc))
        self.per_set = NJ * 6 + 2 * NF + 3 + 3
        self.n_out = len(SETS) * (self.per_set + N_CONF)
        din = (2 * n - 1) * enc + enc
        self.mlp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, self.n_out))
        # start: identity rotations, root 1.5 m ahead, up = camera -y (camera y points down)
        nn.init.zeros_(self.mlp[-1].weight)
        b = torch.zeros(self.n_out)
        for s in range(len(SETS)):
            o = s * self.per_set
            b[o:o + NJ * 6] = IDENTITY_6D.repeat(NJ)
            o += NJ * 6 + 2 * NF
            b[o + 2] = math.log(1.5)
            b[o + 4] = -1.0
        self.mlp[-1].bias.data.copy_(b)

    def forward(self, x, prev, lever, dt):
        """x (..., len(OFFSETS), FRAME_DIM) newest first, prev (..., PREV_DIM), lever (...,), dt (...,) s ->
        list over SETS of dicts G, fingers, root, up, conf."""
        e = self.frame(x) + self.offset_emb
        h = torch.cat([e, e[..., :-1, :] - e[..., 1:, :]], -2).flatten(-2)
        p = self.prev(torch.cat([prev, lever[..., None], dt[..., None] * 10.0], -1))
        o = self.mlp(torch.cat([h, p], -1))
        out = []
        nc = len(SETS) * self.per_set
        for s in range(len(SETS)):
            a = o[..., s * self.per_set:(s + 1) * self.per_set]
            R = rot6d_to_mat(a[..., :NJ * 6].unflatten(-1, (NJ, 6)))
            G = torch.cat([R[..., :1, :, :], R[..., :1, :, :] @ R[..., 1:, :, :]], -3)
            k = NJ * 6
            fingers = a[..., k:k + 2 * NF].unflatten(-1, (2, NF))
            r = a[..., k + 2 * NF:k + 2 * NF + 3]
            z = torch.exp(r[..., 2]).clamp(0.2, 10.0)
            root = torch.stack([r[..., 0] * z, r[..., 1] * z, z], -1)
            up = nn.functional.normalize(a[..., k + 2 * NF + 3:k + 2 * NF + 6], dim=-1)
            conf = o[..., nc + s * N_CONF:nc + (s + 1) * N_CONF]
            out.append({"G": G, "fingers": fingers, "root": root, "up": up, "conf": conf})
        return out


def base_state(b, frame):
    """A state at a batch frame from the base pose (the hand-written combination), p3's fingers, the body root."""
    from .batch import globals_from_locals
    return {"G": globals_from_locals(b["base"][:, frame]),
            "fingers": torch.stack([b["hand"][s]["fingers"][:, frame] for s in "lr"], 1),
            "root": b["body"]["root"][:, frame], "up": b["body"]["up"][:, frame]}
