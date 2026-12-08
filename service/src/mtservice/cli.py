"""mtservice: camera or video -> MediaPipe Holistic -> learned models -> VMC.

    mtservice [--camera N|ID [--camera-name NAME] | --video FILE [--realtime]] [--fps N] [--history-shift none|every|alternate] [--vmc HOST:PORT] [--merger DIR | --no-merger [--bundle DIR]]
              [--tracker mg3|m1|s2h|nz2b|algo] [--algo DIR]
              [--task FILE] [--avatar-vrm FILE] [--retarget] [--screen-refine] [--refine-fx FX] [--face-mesh full|lite] [--no-face] [--face-rate HZ] [--no-eye-filter]
              [--no-fingers] [--no-legs] [--stdio] [--dump-poses FILE]
              [--dump-landmarks FILE] [--no-head3d] [--list-cameras]

Models: by default the merger bundle (`mttrain.merger.export`, `mtcore.merged`): body model, pair hand model, face-mesh
head pose and the merger -> body, leg and finger bones, hip position and up direction. --no-merger: the M1 lifter
alone (--bundle, upper body) with hands.py's fingers, as before 2026-11-14 (also used when the default merger
bundle is missing).
--tracker: the tracker to start with (default mg3), switchable live with the stdin `tracker` command: mg3 (merger),
m1 (the M1 lifter, as --no-merger), s2h / nz2b (joint models, `mtcore.joint_live`; bundles under data/joint/runs/<name>/live),
algo (the deterministic tracker, `mtcore.algo.live`; bundle --algo, default data/algo/live). Only trackers whose bundles
exist are offered. All but m1 need the merger bundle (skeleton table, avatar, retargeting: `mtcore.merged.LiveOutput`).
A tracker is loaded on first use and kept; switching carries the avatar, retargeting and history shift over and resets
the new tracker's state.
--fps: frames processed per second (default 10, the rate the models were trained at). The models look back by age
(`mtcore.merged.TRAIN_DT`, `mtcore.features.OFFSETS`), so other rates work without retraining; each frame costs
one detector pass (~25 ms on one core), so CPU use grows with the rate.
--history-shift (experiment, merger bundle, for 20 FPS): shift history steps half a step older so neighbouring
outputs mix both sets of frames ("every" step but the newest, or every "alternate" one; `mtcore.merged`).
--no-legs: no leg bones (receivers without a lower-body mask). Hip position and up direction go out as /MT/Root and
/MT/Up (vmc.py).
--avatar-vrm: the bones are computed for this avatar's rest pose. Without a VRM: the default avatar's rest pose.
--retarget: with the merger bundle and a VRM avatar, retarget to its proportions (`mtcore.relretarget`: hands keep
their relations to the body and each other; the human side is MHR's mean body, the bundle's `retarget.npz`) instead
of copying rotations. Off by default; switchable live with the stdin `retarget` command. Needs a VRM (an avatar given
as rest positions only has no mesh): without one it stays requested and applies once a VRM avatar is set.
--screen-refine: after the tracker's pose, turn the arms and hands onto MediaPipe's on-screen landmarks
(`mtcore.screen_refine`: fixes crossed or overlapping hands in contact poses; about 3 ms per frame). Off by default;
switchable live with the stdin `refine` command. For every tracker that does not fit the screen itself: mg3, s2h,
nz2b and m1 (m1: elbows, wrists and knuckles only, its fingers are solved separately); not the deterministic tracker,
which already fits the screen. --refine-fx: the camera's focal length in image widths for it
(default 1.0, about 53 deg horizontal; the result changes little between 0.65 and 2.2).

--face-mesh: MediaPipe face mesh for the blendshapes: "full" (default, Face Landmarker's mesh in the
Holistic bundle) or "lite" (stock Holistic, slightly cheaper, less accurate blendshapes; detector.py).
--no-face: no blendshapes. --no-fingers: no finger bones.
--face-rate: blendshapes go out on their own at this rate (default 60 Hz), glided between detector frames (face.py);
0 sends them with each detector frame (for receivers that interpolate themselves). --no-eye-filter: raw eye shapes
(no resting-level, look-down and left/right correction, mtcore.face_filter). --dump-landmarks keeps the raw values.

Standalone: runs until Ctrl+C or the end of the video; log lines go to stderr.

--stdio (driven by a parent such as vspark's Learned Tracking behavior): JSON lines.
  stdin (commands):  {"cmd": "avatar", "vrm_path": "/abs/avatar.vrm"}   avatar rest pose and retargeting from its file
                     {"cmd": "retarget", "enabled": bool}  retargeting on/off (answered by a "retarget" event)
                     {"cmd": "refine", "enabled": bool, "fx": number | null}  screen refinement on/off; fx optional
                         (focal length, image widths; null: the default) (answered by a "refine" event)
                     {"cmd": "tracker", "name": "mg3" | "m1" | "s2h" | "nz2b" | "algo"}  switch tracker
                         (answered by a "tracker" event, then "retarget", "refine" and "settings")
                     {"cmd": "fps", "value": n}            frames processed per second
                     {"cmd": "history_shift", "mode": "none" | "every" | "alternate"}
                         (both answered by a "settings" event)
                     {"cmd": "preview", "image": bool, "landmarks": bool}  camera preview (preview.py); both false: off
                     {"cmd": "avatar", "rest_positions": {vrmBone: [x, y, z]} | null}  (null: default)
                     {"cmd": "camera", "index": n}      switch camera, by index
                     {"cmd": "camera", "id": str, "name": str}  ... or by persistent id, with the name as fallback
                     {"cmd": "cameras"}                 list cameras
                     {"cmd": "stop"}                    exit (closing stdin does the same)
  stdout (events):   {"event": "ready", "model": ..., "bones": [...], "face": "full" | "lite" | null,
                                      "fingers": bool, "legs": bool, "merger": bool, "retarget": bool,
                                      "tracker": name, "trackers": [{"name", "label"}]}
                     {"event": "tracker", "name": ..., "bones": [...], "trackers": [...]}  after each tracker command
                     {"event": "status", "fps", "detect_ms", "model_ms", "latency_ms", "present"}  (about 1/s)
                     {"event": "cameras", "cameras": [{"index", "name", "id"}]}  id: persistent (Linux), or null
                     {"event": "camera", "camera": n, "id", "name", "requested"}  after a camera switch
                     {"event": "preview", "t", "width", "height", "mirrored", "image"?, "landmarks"?}
                         per processed frame while the preview is on (preview.py)
                     {"event": "settings", "fps": n, "history_shift": str | null}  after ready and each change
                         (history_shift null: not available without the merger bundle)
                     {"event": "retarget", "enabled": bool, "active": bool, "reason": str | null}
                         after the retarget command and each avatar change: enabled = requested, active = applied;
                         reason: why it is requested but not applied (no merger / no VRM avatar / setup failed)
                     {"event": "refine", "enabled": bool, "active": bool, "fx": number, "reason": str | null}
                         after ready, the refine command and each tracker change: enabled = requested, active =
                         applied; reason: why it is requested but not applied (tracker without it)
                     {"event": "error", "message": ...}
                     {"event": "stopped", "reason": ...}
stdout carries nothing else; MediaPipe's own logging goes to stderr.
"""

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

from mtcore.paths import DATA

from .detector import Detector, model_path, prepare
from .face import EyeFilter, FaceStream
from .hands import solve_hands
from .lifter import LiveLifter
from .preview import Preview
from mtcore.merged import LiveMerged, LiveOutput
from .sources import CameraSource, VideoSource, list_cameras, resolve_camera
from .vmc import VmcSender

DEFAULT_BUNDLE = DATA / "m1" / "runs" / "m1-v10" / "live"
DEFAULT_MERGER = DATA / "merger" / "runs" / "mg3" / "live"
DEFAULT_ALGO = DATA / "algo" / "live"
JOINT_RUNS = DATA / "joint" / "runs"
LEG_WORDS = ("UpperLeg", "LowerLeg", "Foot", "Toes")
FINGER_WORDS = ("Thumb", "Index", "Middle", "Ring", "Little")


class LifterModel:
    """--no-merger: the M1 lifter with hands.py's fingers, in LiveMerged's shape."""

    def __init__(self, bundle, head3d, fingers):
        self.lifter, self.fingers = LiveLifter(bundle, head3d=head3d), fingers
        self.meta, self.bones = self.lifter.meta, self.lifter.bones
        self.name = self.meta["source"]["run"]

    @property
    def rest(self):
        return self.lifter.rest

    refines = property(lambda self: self.lifter.refines)
    refine_on = property(lambda self: self.lifter.refine_on, lambda self, v: setattr(self.lifter, "refine_on", bool(v)))
    refine_fx = property(lambda self: self.lifter.refine_fx, lambda self, v: setattr(self.lifter, "refine_fx", float(v) if v else None))

    def set_avatar(self, rest_positions=None):
        self.lifter.set_avatar(rest_positions)

    def set_avatar_vrm(self, path):
        self.lifter.set_avatar_vrm(path)

    def reset(self):
        self.lifter.reset()

    def step(self, t, obs):
        bones, conf, present = self.lifter.step(t, obs)
        if self.fingers:
            bones.update(solve_hands(obs))  # only hands seen this frame; receivers keep the last value
        return bones, conf, present, None, None


class MergerModel(LiveMerged):
    def __init__(self, bundle, head3d, fingers, legs):
        super().__init__(bundle, head3d=head3d)
        self.name = f"{self.meta['source']['merger']} ({self.meta['source']['body']}, {self.meta['source']['hands']})"
        self.bones = [b for b in self.bones if (fingers or not any(w in b for w in FINGER_WORDS))
                      and (legs or not any(w in b for w in LEG_WORDS))]


def keep_bones(model, fingers, legs):
    model.bones = [b for b in model.bones if (fingers or not any(w in b for w in FINGER_WORDS))
                   and (legs or not any(w in b for w in LEG_WORDS))]
    return model


def trackers(a):
    """The trackers this install can run: name -> (label, loader). The merger bundle also carries the skeleton
    table, avatar and retargeting data every tracker but the M1 lifter needs (`mtcore.merged.LiveOutput`)."""
    merger = a.merger or DEFAULT_MERGER
    have_merger = (merger / "merger.json").exists()
    out = {}
    if have_merger:
        out["mg3"] = ("Merger mg3 (learned, default)",
                      lambda: MergerModel(merger, not a.no_head3d, not a.no_fingers, not a.no_legs))
    out["m1"] = ("M1 lifter (learned, upper body)", lambda: LifterModel(a.bundle, not a.no_head3d, not a.no_fingers))
    if have_merger:
        for name, label in (("s2h", "Joint model s2h (learned)"), ("nz2b", "Joint model nz2b (learned)")):
            b = JOINT_RUNS / name / "live"
            if (b / "joint.json").exists():
                out[name] = (label, lambda b=b: joint_model(merger, b, a))
        if (a.algo / "skel.npz").exists():
            out["algo"] = ("Deterministic (fitted skeleton)", lambda: algo_model(merger, a))
    return out


def algo_model(merger, a):
    from mtcore.algo.live import LiveAlgo
    return keep_bones(LiveAlgo(merger, a.algo), not a.no_fingers, not a.no_legs)


def joint_model(merger, bundle, a):
    from mtcore.joint_live import LiveJoint
    return keep_bones(LiveJoint(merger, bundle), not a.no_fingers, not a.no_legs)


class Trackers:
    """Loaded trackers (each built once, on first use) and the active one."""

    def __init__(self, a):
        self.table = trackers(a)
        self.loaded = {}
        name = "m1" if a.no_merger else a.tracker
        if name not in self.table:
            fallback = "mg3" if "mg3" in self.table else "m1"
            log(f"tracker {name} not available: {fallback}")
            name = fallback
        self.name = name
        self.model = self.get(name)

    def get(self, name):
        if name not in self.loaded:
            t0 = time.monotonic()
            self.loaded[name] = self.table[name][1]()
            log(f"tracker {name} loaded ({(time.monotonic() - t0) * 1000:.0f} ms)")
        return self.loaded[name]

    def listing(self):
        return [{"name": n, "label": l} for n, (l, _) in self.table.items()]


class Events:
    def __init__(self, enabled):
        self.enabled, self.lock = enabled, threading.Lock()

    def __call__(self, event, **kw):
        if not self.enabled:
            return
        with self.lock:
            sys.stdout.write(json.dumps({"event": event, **kw}) + "\n")
            sys.stdout.flush()


def log(*a):
    print("[mtservice]", *a, file=sys.stderr, flush=True)


def stdin_commands(q):
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            q.put(json.loads(line))
        except json.JSONDecodeError as e:
            q.put({"cmd": "_bad", "error": str(e)})
    q.put({"cmd": "stop", "reason": "stdin closed"})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", default=None, help="camera index, or a persistent id from --list-cameras")
    ap.add_argument("--camera-name", default=None, help="used when the --camera id is not connected: the first camera with this name")
    src.add_argument("--video", type=Path)
    ap.add_argument("--realtime", action="store_true", help="video: pace to the wall clock")
    ap.add_argument("--vmc", default="127.0.0.1:39539", help="HOST:PORT, or 'off'")
    ap.add_argument("--merger", type=Path, help=f"merger bundle (default {DEFAULT_MERGER} if present)")
    ap.add_argument("--no-merger", action="store_true", help="M1 lifter alone (--bundle) with hands.py's fingers")
    ap.add_argument("--tracker", default="mg3", help="tracker to start with: mg3, m1, s2h, nz2b, algo (stdin 'tracker')")
    ap.add_argument("--algo", type=Path, default=DEFAULT_ALGO, help="deterministic tracker bundle")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="M1 lifter bundle for --no-merger")
    ap.add_argument("--fps", type=float, default=10.0, help="frames processed per second (default 10)")
    ap.add_argument("--history-shift", choices=["none", "every", "alternate"], default="none",
                    help="shift history steps half a step older (experiment, for 20 FPS)")
    ap.add_argument("--no-legs", action="store_true", help="don't send leg bones")
    ap.add_argument("--task", type=Path, help="Holistic .task file (default: pinned model, downloaded once)")
    ap.add_argument("--stdio", action="store_true")
    ap.add_argument("--dump-poses", type=Path)
    ap.add_argument("--dump-landmarks", type=Path)
    ap.add_argument("--avatar-vrm", type=Path, help="avatar .vrm: the bones are computed for its rest pose")
    ap.add_argument("--retarget", action="store_true",
                    help="retarget to the VRM avatar's proportions (default: rotation copy; stdin command 'retarget')")
    ap.add_argument("--screen-refine", action="store_true",
                    help="turn the arms and hands onto the on-screen landmarks after the tracker (stdin command 'refine')")
    ap.add_argument("--refine-fx", type=float, default=None, help="screen refinement: the camera's focal length, image widths")
    ap.add_argument("--face-mesh", choices=["full", "lite"], default="full",
                    help="face mesh for the blendshapes (default full; ignored with --task)")
    ap.add_argument("--no-face", action="store_true", help="don't compute or send face blendshapes")
    ap.add_argument("--face-rate", type=float, default=60.0,
                    help="send blendshapes on their own at this rate, glided (default 60; 0: with each detector frame)")
    ap.add_argument("--no-eye-filter", action="store_true", help="raw eye blendshapes (no resting/look-down/symmetry fix)")
    ap.add_argument("--no-fingers", action="store_true", help="don't compute or send finger bones")
    ap.add_argument("--no-head3d", action="store_true")
    ap.add_argument("--list-cameras", action="store_true")
    a = ap.parse_args(argv)
    if a.list_cameras:
        print(json.dumps(list_cameras()))
        return 0
    emit = Events(a.stdio)
    try:
        reason = run(a, emit)
        code = 0
    except Exception as e:  # report, then fail
        emit("error", message=f"{type(e).__name__}: {e}")
        log(f"error: {type(e).__name__}: {e}")
        reason, code = "error", 1
    emit("stopped", reason=reason)
    log(f"stopped: {reason}")
    return code


def set_avatar_vrm(lifter, path, emit):
    """Avatar from a VRM file; a retargeting setup failure is reported (when retargeting is on) and leaves the
    rotation copy."""
    t0 = time.monotonic()
    lifter.set_avatar_vrm(path)
    err = getattr(lifter, "retarget_error", None)
    if err:
        if getattr(lifter, "retarget_on", False):
            emit("error", message=f"retarget: {err}")
        log(f"retargeting unavailable: {err}")
    elif getattr(lifter, "retarget", None) is not None:
        log(f"retargeting to {Path(path).name} set up ({(time.monotonic() - t0) * 1000:.0f} ms)")


def retarget_state(lifter):
    """The `retarget` event's fields."""
    if not isinstance(lifter, LiveOutput):
        return {"enabled": False, "active": False, "reason": "not available with the M1 lifter"}
    reason = None
    if lifter.retarget_on and lifter.retarget is None:
        reason = f"setup failed: {lifter.retarget_error}" if lifter.retarget_error else "needs a VRM avatar"
    return {"enabled": lifter.retarget_on, "active": lifter.retarget_active, "reason": reason}


def refine_state(lifter, enabled, fx):
    """The `refine` event's fields."""
    from mtcore.screen_refine import DEFAULT_FX
    can = getattr(lifter, "refines", False)
    reason = None if can or not enabled else "not used by this tracker"
    return {"enabled": enabled, "active": bool(enabled and can), "fx": float(fx or DEFAULT_FX), "reason": reason}


def settings_state(a, lifter):
    """The `settings` event's fields."""
    return {"fps": a.fps, "history_shift": lifter.history_shift if isinstance(lifter, LiveMerged) else None}


def set_source_fps(source, fps):
    """Change a running source's rate (camera: the capture interval; video: the replay step)."""
    if isinstance(source, CameraSource):
        source.interval = 1.0 / fps
    else:
        source.step = 1.0 / fps


def open_source(a, camera):
    """camera: (index or id, fallback name); resolved now, so a replugged camera is found at its new index."""
    if a.video:
        return VideoSource(a.video, fps=a.fps, realtime=a.realtime)
    return CameraSource(resolve_camera(*camera), fps=a.fps)


def camera_state(source, camera):
    """The camera in use, for the `ready` and `camera` events."""
    info = next((c for c in list_cameras() if c["index"] == source.index), {})
    return {"camera": source.index, "id": info.get("id"), "name": info.get("name"), "requested": camera[0]}


def run(a, emit):
    """Main loop; returns the stop reason."""
    commands = queue.Queue()
    if a.stdio:
        threading.Thread(target=stdin_commands, args=(commands,), daemon=True).start()
    tk = Trackers(a)
    lifter = tk.model
    avatar = ("vrm", a.avatar_vrm) if a.avatar_vrm else ("rest", None)  # re-applied to a tracker switched to
    retarget_on = bool(a.retarget)
    refine_on, refine_fx = bool(a.screen_refine), a.refine_fx

    def configure(m):
        if isinstance(m, LiveOutput):
            m.retarget_on = retarget_on
        if hasattr(m, "refine_on"):
            m.refine_on, m.refine_fx = refine_on, refine_fx
        if isinstance(m, LiveMerged):
            m.history_shift = a.history_shift
        if avatar[0] == "vrm":
            set_avatar_vrm(m, avatar[1], emit)
        else:
            m.set_avatar(avatar[1])
        m.reset()
    configure(lifter)
    detector = Detector(model_path(a.task, face_mesh=a.face_mesh, log=log), blendshapes=not a.no_face)
    vmc = None
    if a.vmc != "off":
        host, port = a.vmc.rsplit(":", 1)
        vmc = VmcSender(host, int(port))
        vmc.set_rest(lifter.rest)
    camera = (a.camera, a.camera_name)
    source = open_source(a, camera)
    src_state = {"video": str(a.video)} if a.video else camera_state(source, camera)
    eyes = None if a.no_face or a.no_eye_filter else EyeFilter()
    paced = not a.video or a.realtime  # the face stream glides on the wall clock
    face = FaceStream(vmc, a.face_rate) if vmc and not a.no_face and a.face_rate > 0 and paced else None
    dump_p = open(a.dump_poses, "w") if a.dump_poses else None
    dump_l = open(a.dump_landmarks, "w") if a.dump_landmarks else None
    merged = isinstance(lifter, LiveMerged)
    emit("ready", model=lifter.meta["source"] if tk.name in ("mg3", "m1") else {"tracker": tk.name}, bones=lifter.bones,
         face=None if a.no_face else a.face_mesh,
         fingers=not a.no_fingers, legs=isinstance(lifter, LiveOutput) and not a.no_legs, merger=merged,
         retarget=isinstance(lifter, LiveOutput) and lifter.retarget_active,
         tracker=tk.name, trackers=tk.listing(),
         source=src_state)
    emit("retarget", **retarget_state(lifter))
    emit("refine", **refine_state(lifter, refine_on, refine_fx))
    emit("settings", **settings_state(a, lifter))
    log(f"running: model {lifter.name}, " + (f"video {a.video}" if a.video else f"camera {src_state['camera']} ({src_state['name']})")
        + (f", VMC -> {a.vmc}" if vmc else ""))
    stats = {"n": 0, "det": 0.0, "mod": 0.0, "lat": 0.0, "present": 0}
    last_status = time.monotonic()
    preview = Preview()
    try:
        it = iter(source)
        while True:
            restart = False
            while not commands.empty():
                c = commands.get()
                cmd = c.get("cmd")
                if cmd == "stop":
                    return c.get("reason", "stop command")
                if cmd == "avatar":
                    try:
                        if c.get("vrm_path"):
                            avatar = ("vrm", c["vrm_path"])
                            set_avatar_vrm(lifter, c["vrm_path"], emit)
                        else:
                            avatar = ("rest", c.get("rest_positions"))
                            lifter.set_avatar(c.get("rest_positions"))
                    except Exception as e:  # keep running with the previous avatar
                        emit("error", message=f"avatar: {type(e).__name__}: {e}")
                    if vmc:
                        vmc.set_rest(lifter.rest)
                    emit("retarget", **retarget_state(lifter))
                elif cmd == "tracker":
                    name = c.get("name")
                    if name not in tk.table:
                        emit("error", message=f"tracker: unknown or unavailable: {name}")
                    elif name != tk.name:
                        try:
                            m = tk.get(name)
                            configure(m)
                            lifter, tk.name, tk.model = m, name, m
                            if vmc:
                                vmc.set_rest(lifter.rest)
                            log(f"tracker {name}: {lifter.name}")
                        except Exception as e:  # keep the previous tracker
                            emit("error", message=f"tracker {name}: {type(e).__name__}: {e}")
                    emit("tracker", name=tk.name, bones=lifter.bones, trackers=tk.listing())
                    emit("retarget", **retarget_state(lifter))
                    emit("refine", **refine_state(lifter, refine_on, refine_fx))
                    emit("settings", **settings_state(a, lifter))
                elif cmd == "retarget":
                    retarget_on = bool(c.get("enabled"))
                    if isinstance(lifter, LiveOutput):
                        lifter.retarget_on = retarget_on
                    st = retarget_state(lifter)
                    emit("retarget", **st)
                    log(f"retarget {'on' if st['active'] else 'off'}" + (f" ({st['reason']})" if st["reason"] else ""))
                elif cmd == "refine":
                    try:
                        if c.get("fx") is not None and not 0.2 <= float(c["fx"]) <= 10:
                            raise ValueError("fx must be 0.2..10 image widths")
                        refine_on = bool(c.get("enabled"))
                        if "fx" in c:
                            refine_fx = None if c["fx"] is None else float(c["fx"])
                        if hasattr(lifter, "refine_on"):
                            lifter.refine_on, lifter.refine_fx = refine_on, refine_fx
                    except (TypeError, ValueError) as e:
                        emit("error", message=f"refine: {e}")
                    st = refine_state(lifter, refine_on, refine_fx)
                    emit("refine", **st)
                    log(f"screen refinement {'on' if st['active'] else 'off'}" + (f" ({st['reason']})" if st["reason"] else ""))
                elif cmd == "preview":
                    preview.configure(c.get("image"), c.get("landmarks"))
                elif cmd == "fps":
                    try:
                        fps = float(c["value"])
                        if not 1 <= fps <= 60:
                            raise ValueError("fps must be 1..60")
                        a.fps = fps
                        set_source_fps(source, fps)
                    except (KeyError, TypeError, ValueError) as e:
                        emit("error", message=f"fps: {e}")
                    emit("settings", **settings_state(a, lifter))
                    log(f"fps {a.fps:g}")
                elif cmd == "history_shift":
                    if c.get("mode") in ("none", "every", "alternate"):
                        a.history_shift = c.get("mode")  # kept for a merger switched to later
                    if isinstance(lifter, LiveMerged):
                        try:
                            lifter.history_shift = c.get("mode")
                        except ValueError as e:
                            emit("error", message=f"history_shift: {e}")
                    emit("settings", **settings_state(a, lifter))
                    log(f"history shift {settings_state(a, lifter)['history_shift']}")
                elif cmd == "cameras":
                    emit("cameras", cameras=list_cameras())
                elif cmd == "camera" and not a.video:
                    camera = (c["id"], c.get("name")) if c.get("id") or c.get("name") else (int(c["index"]), None)
                    restart = True
                elif cmd == "_bad":
                    emit("error", message=f"bad command: {c['error']}")
                else:
                    emit("error", message=f"unknown command: {cmd}")
            if restart:
                source.close()
                source = open_source(a, camera)
                it = iter(source)
                if not a.video:
                    emit("camera", **camera_state(source, camera))
                lifter.reset()
                if eyes:
                    eyes.reset()
                if face:
                    face.reset()
            try:
                item = next(it)
            except StopIteration:
                return "end of video"
            if item is None:  # the camera sent nothing yet: back to the commands (a stalled camera must not block stop)
                continue
            t, frame = item
            wall0 = time.monotonic()
            rgb = prepare(frame)
            obs = detector.detect(rgb, t * 1000 + 1)
            wall1 = time.monotonic()
            bones, conf, present, root, up = lifter.step(t, obs)
            shapes = obs.get("blendshapes")
            if shapes and eyes:
                shapes = eyes.step(t, shapes)
            wall2 = time.monotonic()
            if face:
                face.push(shapes)
            if vmc:
                vmc.send(t, bones, conf, present, None if face else shapes, root=root, up=up)
            if preview.on and a.stdio:
                emit("preview", **preview.event(t * 1000, rgb, obs))
            if dump_p:
                rec = {"t": round(t * 1000, 1), "bones": {b: [round(float(v), 6) for v in q] for b, q in bones.items()},
                       "conf": {j: round(c, 3) for j, c in conf.items()}}
                if root is not None:  # camera frame: metres, unit vector
                    rec.update(root=[round(float(v), 4) for v in root], up=[round(float(v), 4) for v in up])
                dump_p.write(json.dumps(rec) + "\n")
            if dump_l:
                f = {"t": round(t * 1000, 1)}
                for k, v in obs.items():
                    if k == "blendshapes":
                        f[k] = {n: round(float(x), 4) for n, x in v.items()}
                    else:
                        f[k] = [[round(float(x), 5) for x in row] for row in v]
                dump_l.write(json.dumps(f) + "\n")
            stats["n"] += 1
            stats["det"] += wall1 - wall0
            stats["mod"] += wall2 - wall1
            if not a.video:
                stats["lat"] += wall2 - (source.t0 + t)
            stats["present"] += present
            now = time.monotonic()
            if now - last_status >= 1.0:
                n = stats["n"]
                emit("status", fps=round(n / (now - last_status), 1), detect_ms=round(1000 * stats["det"] / n, 1),
                     model_ms=round(1000 * stats["mod"] / n, 2), latency_ms=round(1000 * stats["lat"] / n, 1) if not a.video else None,
                     present=round(stats["present"] / n, 2))
                stats = {"n": 0, "det": 0.0, "mod": 0.0, "lat": 0.0, "present": 0}
                last_status = now
    finally:
        if face:
            face.close()
        source.close()
        detector.close()
        if vmc:
            vmc.close()
        for f in (dump_p, dump_l):
            if f:
                f.close()


if __name__ == "__main__":
    sys.exit(main())
