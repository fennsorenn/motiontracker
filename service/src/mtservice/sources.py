"""Frame sources. Each yields (t seconds, BGR frame) at the recorder's 10 FPS rhythm.

- CameraSource: a reader thread keeps only the newest camera frame (no buffered lag); every 1/fps
  seconds the newest frame is taken, like the recorder's throttled capture loop. t = capture time
  since start (monotonic). The camera is asked for MJPEG at 30 FPS (cameras without it stay on their
  default format) and keeps the driver's normal buffers: a single buffer (as before 2026-11-23) drops
  every frame that starts while the reader still holds the last one, halving the rate (measured: a
  30 FPS camera gave 15, a webcam's 12.6 FPS YUYV gave 6.4; the same webcam gives 25 FPS as MJPEG).
  While no frame arrives it yields None (the caller keeps reading its commands) and raises CameraError
  after STALL_S: a camera that opens but sends nothing is an error, not a wait.
- list_cameras / resolve_camera: cameras by a persistent id (Linux by-id name) next to the index, which
  changes when a camera is replugged.
- VideoSource: the recorder's stepped replay (ts = k / fps + 1 ms, latest frame at or before ts);
  deterministic. realtime=True paces it to the wall clock (for driving vspark from a file).
"""

import glob
import os
import re
import sys
import threading
import time
from pathlib import Path

import cv2


BY_ID = "/dev/v4l/by-id"
STALL_S = 5.0  # a camera that sends nothing for this long counts as stalled


class CameraError(RuntimeError):
    """The camera cannot be found or opened, or it stopped sending frames."""


def device_ids(by_id=BY_ID):
    """{video node number: persistent id} from the by-id links (Linux; vendor, model and serial, the same on
    any USB port). Empty where the directory does not exist."""
    out = {}
    for link in sorted(glob.glob(os.path.join(by_id, "*"))):
        m = re.fullmatch(r"video(\d+)", os.path.basename(os.path.realpath(link)))
        if m:
            out.setdefault(int(m.group(1)), os.path.basename(link))
    return out


def list_cameras(sysfs="/sys/class/video4linux", by_id=BY_ID):
    """[{'index': n, 'name': str, 'id': str | None}] of capture devices. Linux: from sysfs (metadata nodes
    skipped), id = the by-id name, which survives replugging (the index does not). Elsewhere: probed, no id."""
    out = []
    if sys.platform.startswith("linux"):
        ids = device_ids(by_id)
        for d in sorted(glob.glob(os.path.join(sysfs, "video*")), key=lambda p: int(p.rsplit("video", 1)[1])):
            try:
                if Path(d, "index").read_text().strip() != "0":
                    continue
                n = int(d.rsplit("video", 1)[1])
                out.append({"index": n, "name": Path(d, "name").read_text().strip(), "id": ids.get(n)})
            except OSError:
                continue
        return out
    for i in range(6):  # elsewhere: probe
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            out.append({"index": i, "name": f"camera {i}", "id": None})
        cap.release()
    return out


def resolve_camera(spec, name=None, cameras=None):
    """The index to open for a camera choice. spec: an index (int or digits), used as it is; or a persistent id
    (list_cameras' 'id'), looked up among the connected cameras, then `name` as a fallback (the first camera
    with that name). CameraError when neither is connected: never some other camera at an old index."""
    if isinstance(spec, int) or (isinstance(spec, str) and spec.strip().isdigit()):
        return int(spec)
    cameras = list_cameras() if cameras is None else cameras
    if spec:
        for c in cameras:
            if c.get("id") == spec:
                return c["index"]
    if name:
        for c in cameras:
            if c.get("name") == name:
                return c["index"]
    if not spec and not name:
        return 0
    raise CameraError(f"camera not connected: {name or spec}")


class CameraSource:
    def __init__(self, index, fps=10.0, width=640, height=480, stall_s=STALL_S):
        api = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        self.index, self.stall_s = index, stall_s
        self.cap = cv2.VideoCapture(index, api)
        if not self.cap.isOpened():
            raise CameraError(f"cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # ignored if unsupported
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.interval = 1.0 / fps
        self.t0 = time.monotonic()
        self.latest, self.seq, self.running = None, 0, True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        # The reader owns the capture and releases it: a read can sit in the driver for seconds when the
        # camera sends nothing, and releasing from another thread meanwhile is not safe.
        try:
            while self.running:
                ok, frame = self.cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                with self.cond:
                    self.latest = (time.monotonic() - self.t0, frame)
                    self.seq += 1
                    self.cond.notify_all()
        finally:
            self.cap.release()

    def __iter__(self):
        """(t, frame) per interval; None about every 0.25 s while no frame arrives, so the caller keeps
        handling its commands; CameraError once nothing arrived for stall_s."""
        last_seq, next_at, last_frame = 0, time.monotonic(), time.monotonic()
        while self.running:
            wait = next_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            with self.cond:
                self.cond.wait_for(lambda: self.seq != last_seq or not self.running, timeout=0.25)
                if not self.running:
                    return
                item = None
                if self.seq != last_seq:
                    last_seq, item = self.seq, self.latest
            now = time.monotonic()
            if item is None:
                if now - last_frame > self.stall_s:
                    raise CameraError(f"camera {self.index} sends no frames (for {self.stall_s:.0f} s)")
                yield None
                continue
            last_frame = now
            next_at = now + self.interval
            yield item

    def close(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        self.thread.join(timeout=2)  # still in a read: it releases the camera itself when that returns


class VideoSource:
    def __init__(self, path, fps=10.0, realtime=False):
        if not os.path.exists(path):
            raise RuntimeError(f"no such video: {path}")
        self.path, self.step, self.realtime, self.running = path, 1.0 / fps, realtime, True

    def __iter__(self):
        cap = cv2.VideoCapture(str(self.path))
        try:
            ok, frame = cap.read()
            cur = (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, frame) if ok else None
            nxt = None
            start = time.monotonic()
            k = 0
            while self.running and cur is not None:
                ts = k * self.step + 0.001
                while True:  # advance to the latest frame at or before ts
                    if nxt is None:
                        ok, f = cap.read()
                        nxt = (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, f) if ok else False
                    if nxt and nxt[0] <= ts:
                        cur, nxt = nxt, None
                    else:
                        break
                if nxt is False and ts >= cur[0] + 0.001:
                    return  # past the last frame (as spikes/mp-python-parity)
                if self.realtime:
                    wait = start + ts - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                yield ts, cur[1]
                k += 1
        finally:
            cap.release()

    def close(self):
        self.running = False
