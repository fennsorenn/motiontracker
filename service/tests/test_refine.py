"""The screen refinement (`mtcore.screen_refine`): the fit on a small made-up skeleton (no bundle needed), the
pose-wrist anchor, and the live trackers with it switched on (needs the gitignored bundles in data/)."""

import argparse
import json

import numpy as np
import pytest

from mtcore.paths import DATA
from mtcore.screen_refine import HAND_JOINTS, HAND_LM, N_ROOT, ScreenRefine, WristAnchor, rodrigues, rotvec

from mtservice.cli import DEFAULT_ALGO, DEFAULT_BUNDLE, DEFAULT_MERGER, JOINT_RUNS, Trackers, refine_state

LANDMARKS = DATA / "videos" / "seated-v1-full" / "face.landmarks.jsonl"
FX = 1.2


def table():
    """A stick figure with MHR's joint names: spine up (-y in MHR world is down, so +y up), arms out along x."""
    names, parents, pos = ["root", "c_spine3"], [-1, 0], [[0, 0, 0], [0, 40, 0]]
    for s, sg in (("l", 1.0), ("r", -1.0)):
        base = len(names)
        names += [f"{s}_clavicle", f"{s}_uparm", f"{s}_lowarm", f"{s}_wrist_twist", f"{s}_wrist"]
        parents += [1, base, base + 1, base + 2, base + 3]
        pos += [[sg * 3, 45, 0], [sg * 18, 45, 0], [sg * 46, 45, 0], [sg * 60, 45, 0], [sg * 72, 45, 0]]
        w = base + 4
        for k, n in enumerate(HAND_JOINTS):
            names.append(f"{s}_{n}")
            parents.append(w)
            pos.append([sg * (80 if k < 3 else 90), 45 + 2 * (k % 4 - 1.5), 2 * (k - 3.5)])
    rest = np.zeros((len(names), 8))
    rest[:, :3], rest[:, 6], rest[:, 7] = pos, 1.0, 1.0
    out = [n for n in names if not any(n.endswith(h) for h in HAND_JOINTS)]
    return {"joint_names": names, "parents": parents, "rest_state": rest.tolist(), "out_joints": out,
            "out_parent_idx": [-1 if parents[names.index(n)] < 0 else out.index(names[parents[names.index(n)]]) for n in out]}


def project(sr, L, hp, root):
    G, P = sr.fk(L)
    res = []
    for s in range(2):
        _, jl, jw = sr.fit[s]
        C = np.concatenate([P[[jl, jw]], P[jw] + hp[s] @ G[jw].T]) + root
        res.append((FX * C[:, :2] / C[:, 2:3], C))
    return res


def facing(sr):
    """Local rotations of a figure facing the camera (MHR world -> camera axes at the root)."""
    L = np.broadcast_to(np.eye(3), (len(sr.out), 3, 3)).copy()
    L[0] = np.diag([1.0, -1.0, -1.0])
    return L


def test_fit_moves_the_arms_onto_the_screen_points():
    sr = ScreenRefine(table(), fx=FX, anchor=False, root_from_shoulders=False)
    hp, root = sr.hand_points(None), np.array([0.05, 0.1, 1.5])
    L0 = facing(sr)
    rng = np.random.default_rng(0)
    true = L0.copy()
    for s in range(2):
        for j in sr.fit[s]:  # turned in the picture plane: the points' depth stays, as the fit holds it
            true[j] = L0[j] @ rodrigues(np.array([0.0, 0.0, rng.normal(0, 0.25)]))
    tg = [(uv, np.ones(len(uv), bool)) for uv, _ in project(sr, true, hp, root)]
    L1 = sr.solve(L0, hp, root, tg)
    err = lambda L: np.mean([np.linalg.norm(u - t[0], axis=-1).mean() for (u, _), t in zip(project(sr, L, hp, root), tg)])
    assert err(L1) < 0.1 * err(L0)
    fit = {j for s in range(2) for j in sr.fit[s]}
    for k in range(len(L0)):  # only the arm chain turns
        assert (k in fit) or np.allclose(L1[k], L0[k])
    for (_, C1), (_, C0) in zip(project(sr, L1, hp, root), project(sr, L0, hp, root)):  # the depth stays about the same
        assert np.abs(C1[:, 2] - C0[:, 2]).mean() < 0.05
    assert all(abs(np.linalg.det(L1[j]) - 1) < 1e-9 and np.allclose(L1[j] @ L1[j].T, np.eye(3), atol=1e-9) for j in fit)


def test_unseen_points_leave_the_pose():
    sr = ScreenRefine(table(), fx=FX, anchor=False, root_from_shoulders=False)
    L0 = facing(sr)
    tg = [(np.zeros((2 + len(HAND_LM), 2)), np.zeros(2 + len(HAND_LM), bool))] * 2
    assert np.array_equal(sr.solve(L0, sr.hand_points(None), np.array([0, 0, 1.5]), tg), L0)
    assert np.array_equal(sr(0.0, {}, L0, None, np.array([0, 0, 1.5])), L0)  # a frame without landmarks


def test_camera_root_puts_the_shoulders_on_their_landmarks():
    sr = ScreenRefine(table(), fx=FX)
    _, P = sr.fk(facing(sr))
    root = np.array([-0.1, 0.05, 1.3])
    sh = P[sr.shoulders] + root
    r = sr.camera_root(0.0, P, np.array([0.0, 0.0, 3.0]), FX * sh[:, :2] / sh[:, 2:3], np.ones(2, bool))
    assert np.allclose(r, root, atol=1e-6)
    r = sr.camera_root(0.1, P, np.array([0.0, 0.0, 3.0]), np.zeros((2, 2)), np.array([True, False]))
    assert np.allclose(r, [0, 0, 3.0])  # a shoulder not seen: the tracker's own


def test_wrist_anchor_steadies_a_jumping_root_and_follows_motion():
    rng = np.random.default_rng(1)
    hand = np.zeros((21, 2))
    hand[:, 0] = np.linspace(0, 0.1, 21)
    a, out, raw = WristAnchor(), [], []
    for i in range(60):  # a still hand whose wrist and knuckles jump
        h = hand.copy()
        h[[0] + list(HAND_LM[:N_ROOT])] += rng.normal(0, 0.02, (1 + N_ROOT, 2))
        raw.append(h[0].copy())
        out.append(a(i * 0.1, h, np.array([-0.02, 0.0]))[0].copy())
    acc = lambda x: np.linalg.norm(np.diff(np.array(x), 2, axis=0), axis=-1).mean()
    assert acc(out[10:]) < 0.35 * acc(raw[10:])
    a, lag = WristAnchor(), []
    for i in range(30):  # a hand moving at 0.8 image widths / s: the target stays on the hand's own wrist
        h = hand + np.array([0.08 * i, 0.0])
        lag.append(np.linalg.norm(a(i * 0.1, h, h[0] + np.array([-0.02, 0.0]))[0] - h[0]))
    assert max(lag[5:]) < 0.004


def test_rotvec_inverts_rodrigues():
    d = np.array([[0.3, -0.2, 0.5], [0.0, 0.0, 0.0], [1.5, 0.4, -0.9]])
    assert np.allclose(rotvec(rodrigues(d)), d, atol=1e-9)


# --- with the bundles ------------------------------------------------------------------------------------------------
bundles = pytest.mark.skipif(not (DEFAULT_MERGER / "merger.json").exists() or not LANDMARKS.exists(),
                             reason="merger bundle or landmarks dump not in data/")


def args(**kw):
    a = dict(merger=None, bundle=DEFAULT_BUNDLE, algo=DEFAULT_ALGO, no_merger=False, tracker="mg3", no_head3d=False,
             no_fingers=False, no_legs=False)
    a.update(kw)
    return argparse.Namespace(**a)


def frames(n):
    rows = [json.loads(line) for _, line in zip(range(n), open(LANDMARKS))]
    return [(r["t"] / 1000.0, {k: v if k == "blendshapes" or not isinstance(v, list) else np.asarray(v) for k, v in r.items()})
            for r in rows]


@bundles
@pytest.mark.parametrize("name,bundle", [("mg3", DEFAULT_MERGER / "merger.json"), ("s2h", JOINT_RUNS / "s2h" / "live" / "joint.json"),
                                         ("nz2b", JOINT_RUNS / "nz2b" / "live" / "joint.json")])
def test_trackers_with_refinement(name, bundle):
    if not bundle.exists():
        pytest.skip(f"{name} bundle not in data/")
    fr = frames(20)
    res = {}
    for on in (False, True):
        m = Trackers(args(tracker=name)).model
        assert m.refines and not m.refine_on  # available, off by default
        m.refine_on = on
        for t, obs in fr:
            res[on] = m.step(t, obs)
    off, on = res[False][0], res[True][0]
    for q in on.values():
        assert np.isfinite(q).all() and abs(np.linalg.norm(q) - 1) < 1e-6
    arm = ("UpperArm", "LowerArm", "Hand")
    assert any(not np.allclose(on[b], off[b], atol=1e-4) for b in on if any(w in b for w in arm))
    for b in ("hips", "spine", "chest", "head", "leftShoulder", "rightShoulder", "leftIndexProximal", "leftUpperLeg"):
        if b in on:
            assert np.allclose(on[b], off[b], atol=1e-9), b  # nothing but the arm chain changes
    info = m._refiner.info
    assert info and all(after <= before + 1e-9 for before, after in info.values())
    assert np.allclose(res[True][3], res[False][3])  # the hip position sent is the tracker's own


@bundles
def test_refine_state():
    tk = Trackers(args(tracker="mg3"))
    assert refine_state(tk.model, True, None) == {"enabled": True, "active": True, "fx": 1.0, "reason": None}
    assert refine_state(tk.model, False, 2.2) == {"enabled": False, "active": False, "fx": 2.2, "reason": None}
    if (DEFAULT_ALGO / "skel.npz").exists():
        st = refine_state(tk.get("algo"), True, None)
        assert st["enabled"] and not st["active"] and st["reason"]


@bundles
def test_m1_lifter_with_refinement():
    """The M1 lifter: no hip position and no finger pose here, so the camera comes from the shoulders and the
    elbows, wrists and knuckles are fitted."""
    if not (DEFAULT_BUNDLE / "lifter.json").exists():
        pytest.skip("M1 bundle not in data/")
    fr = frames(20)
    res = {}
    for on in (False, True):
        m = Trackers(args(tracker="m1")).model
        assert m.refines and not m.refine_on
        m.refine_on = on
        for t, obs in fr:
            res[on] = m.step(t, obs)[0]
    off, on = res[False], res[True]
    assert all(np.isfinite(q).all() and abs(np.linalg.norm(q) - 1) < 1e-6 for q in on.values())
    assert any(not np.allclose(on[b], off[b], atol=1e-4) for b in on if "Arm" in b)
    assert all(np.allclose(on[b], off[b], atol=1e-9) for b in ("hips", "spine", "head") if b in on)
    info = m.lifter._refiner.info
    assert info and all(after <= before + 1e-9 for before, after in info.values())
    assert refine_state(m, True, None)["active"]
