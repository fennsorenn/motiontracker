"""Joint model (plan `dev-notes/plans/m5-joint-model.md`, decisions `PLAN.md` §3.3 "Joint model").

Inputs per call (one output frame; history samples newest first, index 0 = the current detector frame):
- `body` (B, S, BODY_DIM): the body landmarks' frame features (`gpugen.features.frame_features`, as the body model);
- `hands` (B, S, 2, HAND_DIM): both hands' frame features (`hands.model2.frame_features`; the right hand mirrored into
  the left hand's frame, as p3);
- `head` (B, S, HEAD_DIM): the face-mesh head pose (6D), image centre, log scale, seen, blendshapes + present;
- `age` (B, S) s, `valid` (B, S) bool: each history sample's exact age and whether it exists (padding);
- `fb` (B, A, FB_DIM), `fb_age` (B, A), `fb_present` (B, A, N_FB): the model's own previous outputs (`fb_vector`) at
  A ages, per feedback part present or not (absent parts get a learned token; the model must work without any);
- `lever` (B,) in [0, 1]: 0 = calm, 1 = responsive (FiLM in every block).

Tokens per history sample (`TOKENS`): the body as torso, arms and legs (landmark groups), the head, and each hand as
a palm token plus one token per finger (the two hands share their encoders). Trunk: interleaved blocks, each
attending over time within every token's track, then across the tokens of each history sample; a readout over the
current sample's tokens plus the feedback tokens; heads as merger v3 (`merger.model3`): three pose sets (now,
+50 ms, +100 ms) with confidences, plus auxiliary per-part outputs (hands: fingers, wrist orientation in the camera
frame) for diagnosis and the hand auxiliary loss.
"""

import math

import torch
import torch.utils.checkpoint
from torch import nn

from ..merger.model import NF, NJ, to6d
from ..merger.model3 import N_CONF, SETS
from ..model import IDENTITY_6D, rot6d_to_mat
from ..skeleton import OUT_JOINTS

# --- input layout -------------------------------------------------------------------------------------------
BODY_DIM = 33 * 3 + 33 * 3 + 33 + 1  # mtcore.features.FRAME_DIM: world (scaled), image, visibility, present
HAND_DIM = 63 + 6 + 2 + 1 + 1 + 1  # hands.model2.FRAME_DIM: canonical points, palm frame rows, wrist image xy,
# log size, lost, score
N_BLEND = 51
HEAD_DIM = 6 + 2 + 1 + 1 + N_BLEND + 1  # head 6D, centre, log scale, seen, blendshapes, blendshapes present

BODY_GROUPS = {"torso": list(range(11)) + [11, 12, 23, 24], "l_arm": [11, 13, 15, 17, 19, 21],
               "r_arm": [12, 14, 16, 18, 20, 22], "l_leg": [23, 25, 27, 29, 31], "r_leg": [24, 26, 28, 30, 32]}
PALM_PTS = [0, 1, 5, 9, 13, 17]
FINGER_PTS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
TOKENS = list(BODY_GROUPS) + ["head"] + [f"{s}_{p}" for s in "lr" for p in ("palm", "f0", "f1", "f2", "f3", "f4")]
N_TOK = len(TOKENS)


def body_index(lms):
    """Landmarks -> indices into the body frame features: world xyz, image xyz, visibility per landmark, present."""
    idx = []
    for k in lms:
        idx += [3 * k, 3 * k + 1, 3 * k + 2, 99 + 3 * k, 99 + 3 * k + 1, 99 + 3 * k + 2, 198 + k]
    return idx + [231]


def hand_index(pts, palm):
    idx = [3 * p + c for p in pts for c in range(3)]
    if palm:
        idx += list(range(63, 72))  # palm frame rows, wrist image xy, log size
    return idx + [72, 73]  # lost, score


# --- feedback layout ----------------------------------------------------------------------------------------
J = {n: i for i, n in enumerate(OUT_JOINTS)}
HAND_WRISTS = (J["l_wrist"], J["r_wrist"])
FB_PARTS = {"body": [J[n] for n in ("root", "c_spine0", "c_spine1", "c_spine2", "c_spine3", "l_upleg", "l_lowleg",
                                    "l_subtalar", "r_upleg", "r_lowleg", "r_subtalar")],
            "head": [J["c_neck"], J["c_head"]],
            "l_arm": [J[n] for n in ("l_clavicle", "l_uparm", "l_lowarm", "l_wrist_twist", "l_wrist")],
            "r_arm": [J[n] for n in ("r_clavicle", "r_uparm", "r_lowarm", "r_wrist_twist", "r_wrist")],
            "l_fingers": [], "r_fingers": []}
N_FB = len(FB_PARTS)
FB_DIM = NJ * 6 + 2 * NF + 3 + 3


def fb_vector(st):
    """Output state {G (..., NJ, 3, 3), fingers (..., 2, NF), root (..., 3) camera frame m, up (..., 3)} -> (..., FB_DIM):
    the root's global and every other joint relative to the root (6D, as the output), fingers, root as
    (x / z, y / z, log z), up."""
    G = st["G"]
    rel = G[..., :1, :, :].transpose(-1, -2) @ G
    rel = torch.cat([G[..., :1, :, :], rel[..., 1:, :, :]], -3)
    r = st["root"]
    z = r[..., 2:3].clamp_min(0.2)
    root = torch.cat([r[..., :2] / z, torch.log(z)], -1)
    return torch.cat([to6d(rel).flatten(-2), st["fingers"].flatten(-2), root, st["up"]], -1)


def fb_slices():
    """Per feedback part: indices into fb_vector."""
    out = {}
    for name, joints in FB_PARTS.items():
        if name.endswith("fingers"):
            o = NJ * 6 + (0 if name[0] == "l" else NF)
            out[name] = list(range(o, o + NF))
        else:
            out[name] = [6 * j + c for j in joints for c in range(6)]
    out["body"] += list(range(NJ * 6 + 2 * NF, FB_DIM))  # root position and up with the body
    return out


# --- layers -------------------------------------------------------------------------------------------------
def mlp(din, dout, hidden=None):
    hidden = hidden or max(dout, 128)
    return nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Linear(hidden, dout))


class TimeEnc(nn.Module):
    """Age (s) -> (..., d): sinusoids over periods 0.05-6.4 s, then a linear map."""

    def __init__(self, d, n=8):
        super().__init__()
        self.register_buffer("w", 2 * math.pi / (0.05 * 2.0 ** torch.arange(n, dtype=torch.float32)))
        self.lin = nn.Linear(2 * n + 1, d)

    def forward(self, age):
        a = age[..., None] * self.w
        return self.lin(torch.cat([a.sin(), a.cos(), age[..., None]], -1))


class Attn(nn.Module):
    """Plain multi-head self-attention over dim -2, optional key mask (..., L) bool (True = usable)."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, mask=None):
        L = x.shape[-2]
        q, k, v = self.qkv(x).unflatten(-1, (3, self.h, self.dh)).unbind(-3)  # (..., L, h, dh)
        q, k, v = (t.transpose(-2, -3) for t in (q, k, v))  # (..., h, L, dh)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if mask is not None:
            s = s.masked_fill(~mask[..., None, None, :], -1e4)
        o = (s.softmax(-1) @ v).transpose(-2, -3).reshape(*x.shape[:-2], L, -1)
        return self.out(o)


class FiLM(nn.Module):
    """Lever -> per-feature scale and shift for n norms; starts neutral."""

    def __init__(self, d, n):
        super().__init__()
        self.n, self.d = n, d
        self.net = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 2 * n * d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, lever):
        return self.net(lever[..., None]).unflatten(-1, (self.n, 2, self.d)).unbind(-3)  # n x (..., 2, d)


def modulate(x, gb):
    """x (B, ..., d), gb (B, 2, d)."""
    g, b = gb[:, 0], gb[:, 1]
    shape = (x.shape[0],) + (1,) * (x.dim() - 2) + (x.shape[-1],)
    return x * (1 + g.reshape(shape)) + b.reshape(shape)


class Block(nn.Module):
    """Interleaved: attention over time within each token's track, then across the tokens of each sample, then MLP."""

    def __init__(self, d, heads, ff):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.t, self.p = Attn(d, heads), Attn(d, heads)
        self.ff = mlp(d, d, ff)
        self.film = FiLM(d, 3)

    def forward(self, x, valid, lever):
        """x (B, S, N, d), valid (B, S)."""
        f = self.film(lever)
        xt = x.transpose(1, 2)  # (B, N, S, d)
        xt = xt + self.t(modulate(self.n1(xt), f[0]), valid[:, None, :].expand(-1, xt.shape[1], -1))
        x = xt.transpose(1, 2)
        x = x + self.p(modulate(self.n2(x), f[1]))
        return x + self.ff(modulate(self.n3(x), f[2]))


class Readout(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.a = Attn(d, heads)
        self.ff = mlp(d, d, ff)
        self.film = FiLM(d, 2)

    def forward(self, x, lever):
        f = self.film(lever)
        x = x + self.a(modulate(self.n1(x), f[0]))
        return x + self.ff(modulate(self.n2(x), f[1]))


# --- model --------------------------------------------------------------------------------------------------
class JointModel(nn.Module):
    def __init__(self, d=128, heads=4, blocks=3, readout=2, ff=256, hidden=512, hand_input=False, hand_residual=False):
        super().__init__()
        self.d = d
        # next run (owner 2026-11-26): the hand tokens' estimate as the base of the main output's wrists and fingers
        # (main = correction on top); fz1's auxiliary head kept twist (gain 0.51 vs 0.35) and fingers (8.0 vs 9.6 deg)
        # that the trunk lost
        self.hand_residual = hand_residual
        # owner 2026-11-25 (final run): the hand tokens' own estimate (fingers and wrist orientation, the auxiliary
        # head) also goes into the final head as an explicit input, so the trunk can't bury the hand's orientation
        self.hand_input = hand_input
        self.checkpoint = False
        for name, lms in BODY_GROUPS.items():
            self.register_buffer(f"ix_{name}", torch.tensor(body_index(lms)), persistent=False)
        self.register_buffer("ix_palm", torch.tensor(hand_index(PALM_PTS, True)), persistent=False)
        self.register_buffer("ix_fing", torch.tensor([hand_index(p, False) for p in FINGER_PTS]), persistent=False)
        fs = fb_slices()
        for name in FB_PARTS:
            self.register_buffer(f"fx_{name}", torch.tensor(fs[name]), persistent=False)
        # part encoders (pretrained on part data, frozen in joint training)
        self.body_enc = nn.ModuleDict({n: mlp(len(body_index(l)), d, 256) for n, l in BODY_GROUPS.items()})
        self.head_enc = mlp(HEAD_DIM, d, 256)
        self.palm_enc = mlp(len(hand_index(PALM_PTS, True)), d, 256)
        self.fing_enc = mlp(len(hand_index(FINGER_PTS[0], False)), d, 192)
        self.tok_emb = nn.Parameter(torch.zeros(N_TOK, d))
        self.time = TimeEnc(d)
        # feedback encoders (own path), absent tokens
        self.fb_enc = nn.ModuleDict({n: mlp(len(fs[n]), d, 192) for n in FB_PARTS})
        self.fb_absent = nn.Parameter(torch.zeros(N_FB, d))
        self.fb_emb = nn.Parameter(torch.zeros(N_FB, d))
        self.blocks = nn.ModuleList([Block(d, heads, ff) for _ in range(blocks)])
        self.readout = nn.ModuleList([Readout(d, heads, ff) for _ in range(readout)])
        self.norm = nn.LayerNorm(d)
        # outputs as merger v3
        self.per_set = NJ * 6 + 2 * NF + 3 + 3
        self.n_out = len(SETS) * (self.per_set + N_CONF)
        self.head = nn.Sequential(nn.Linear(N_TOK * d + (2 * (NF + 6) if hand_input else 0), hidden), nn.GELU(),
                                  nn.Linear(hidden, self.n_out))
        nn.init.zeros_(self.head[-1].weight)
        b = torch.zeros(self.n_out)
        for s in range(len(SETS)):
            o = s * self.per_set
            b[o:o + NJ * 6] = IDENTITY_6D.repeat(NJ)
            o += NJ * 6 + 2 * NF
            b[o + 2] = math.log(1.5)
            b[o + 4] = -1.0
        self.head[-1].bias.data.copy_(b)
        # auxiliary per-hand outputs from the hand tokens (shared head; the token embeddings tell the sides apart):
        # fingers, the wrist's global rotation (camera axes, rest-relative, as the main output)
        self.aux_hand = nn.Sequential(nn.Linear(6 * d, hidden), nn.GELU(), nn.Linear(hidden, NF + 6))
        nn.init.zeros_(self.aux_hand[-1].weight)
        self.aux_hand[-1].bias.data[NF:].copy_(IDENTITY_6D)

    def tokens(self, body, hands, head):
        """Per-frame encoders: (B, S, ...) -> (B, S, N_TOK, d). Order as TOKENS."""
        t = [self.body_enc[n](body[..., getattr(self, f"ix_{n}")]) for n in BODY_GROUPS]
        t.append(self.head_enc(head))
        for i in range(2):
            h = hands[..., i, :]
            t.append(self.palm_enc(h[..., self.ix_palm]))
            f = self.fing_enc(h[..., self.ix_fing])  # (B, S, 5, d)
            t += list(f.unbind(-2))
        return torch.stack(t, -2)

    def feedback(self, fb, fb_age, fb_present):
        """(B, A, FB_DIM) -> (B, A * N_FB, d)."""
        toks = []
        for i, n in enumerate(FB_PARTS):
            e = self.fb_enc[n](fb[..., getattr(self, f"fx_{n}")])
            e = torch.where(fb_present[..., i, None], e, self.fb_absent[i].expand_as(e))
            toks.append(e + self.fb_emb[i])
        x = torch.stack(toks, -2) + self.time(fb_age)[..., None, :]
        return x.flatten(1, 2)

    def forward(self, body, hands, head, age, valid, fb, fb_age, fb_present, lever):
        x = self.tokens(body, hands, head) + self.tok_emb + self.time(age)[..., None, :]
        for blk in self.blocks:
            if self.training and self.checkpoint:  # activation memory: recompute each block in the backward pass
                x = torch.utils.checkpoint.checkpoint(blk, x, valid, lever, use_reentrant=False)
            else:
                x = blk(x, valid, lever)
        cur = torch.cat([x[:, 0], self.feedback(fb, fb_age, fb_present)], 1)
        for r in self.readout:
            cur = r(cur, lever)
        cur = self.norm(cur[:, :N_TOK])
        hand_tok = cur[:, N_TOK - 12:].unflatten(1, (2, 6)).flatten(2)  # (B, 2, 6d)
        a = self.aux_hand(hand_tok)
        h_in = cur.flatten(1)
        if self.hand_input:
            h_in = torch.cat([h_in, a.flatten(1)], 1)
        o = self.head(h_in)
        out = decode(o, self.per_set)
        aw = rot6d_to_mat(a[..., NF:])
        if self.hand_residual:
            for o_ in out:
                G = o_["G"]
                R0t = G[..., :1, :, :].transpose(-1, -2)
                Gw = [aw[:, k] @ (R0t[:, 0] @ G[..., j, :, :]) for k, j in enumerate(HAND_WRISTS)]
                G = G.clone()
                for k, j in enumerate(HAND_WRISTS):
                    G[..., j, :, :] = Gw[k]
                o_["G"] = G
                o_["fingers"] = a[..., :NF] + o_["fingers"]
        out[0]["aux"] = {"fingers": a[..., :NF], "wrist": aw}
        return out


def decode(o, per_set):
    out = []
    nc = len(SETS) * per_set
    for s in range(len(SETS)):
        a = o[..., s * per_set:(s + 1) * per_set]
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


# --- history layout -----------------------------------------------------------------------------------------
DENSE_S = 0.3  # every detector frame up to this age
INTERP_AGES = (0.4, 0.6, 0.8, 1.2, 1.6)  # older samples, interpolated at fixed ages (the body model reads 1.6 s)
FB_AGES = (None, 0.1, 0.3, 0.8)  # feedback: the previous output (its exact age), then interpolated


def n_samples(max_fps=30.0):
    return int(math.floor(DENSE_S * max_fps + 1e-6)) + 1 + len(INTERP_AGES)
