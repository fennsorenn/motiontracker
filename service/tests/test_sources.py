"""Camera listing by persistent id, camera choice resolution, and the stalled-camera behaviour."""

import os
import time

import numpy as np
import pytest

from mtservice import sources
from mtservice.sources import CameraError, CameraSource, device_ids, list_cameras, resolve_camera


def fake_devices(tmp_path, nodes, links):
    """nodes: {n: (name, index)} as sysfs dirs; links: {id: n} as by-id links onto dev/videoN."""
    sysfs, dev, by_id = tmp_path / "sys", tmp_path / "dev", tmp_path / "by-id"
    for d in (sysfs, dev, by_id):
        d.mkdir()
    for n, (name, index) in nodes.items():
        (sysfs / f"video{n}").mkdir()
        (sysfs / f"video{n}" / "name").write_text(name + "\n")
        (sysfs / f"video{n}" / "index").write_text(f"{index}\n")
        (dev / f"video{n}").write_text("")
    for link, n in links.items():
        os.symlink(dev / f"video{n}", by_id / link)
    return str(sysfs), str(by_id)


def test_list_cameras_carries_the_persistent_id(tmp_path):
    sysfs, by_id = fake_devices(
        tmp_path,
        {1: ("Web Camera", 0), 3: ("Other Cam", 0), 4: ("Web Camera", 1), 10: ("No Link", 0)},
        {"usb-Web_Camera_S1-video-index0": 1, "usb-Web_Camera_S1-video-index1": 4, "usb-Other_Cam_S2-video-index0": 3},
    )
    assert device_ids(by_id) == {1: "usb-Web_Camera_S1-video-index0", 4: "usb-Web_Camera_S1-video-index1",
                                 3: "usb-Other_Cam_S2-video-index0"}
    assert list_cameras(sysfs, by_id) == [  # metadata node 4 skipped, numeric order
        {"index": 1, "name": "Web Camera", "id": "usb-Web_Camera_S1-video-index0"},
        {"index": 3, "name": "Other Cam", "id": "usb-Other_Cam_S2-video-index0"},
        {"index": 10, "name": "No Link", "id": None},
    ]
    assert device_ids(str(tmp_path / "missing")) == {}


CAMS = [{"index": 4, "name": "Web Camera", "id": "usb-web"}, {"index": 3, "name": "Other Cam", "id": "usb-other"},
        {"index": 6, "name": "Other Cam", "id": None}]


def test_resolve_camera():
    assert resolve_camera(2, cameras=CAMS) == 2  # an index is used as it is
    assert resolve_camera("2", cameras=CAMS) == 2
    assert resolve_camera(None, cameras=CAMS) == 0  # nothing chosen: the first camera
    assert resolve_camera("usb-web", cameras=CAMS) == 4
    assert resolve_camera("usb-gone", "Other Cam", cameras=CAMS) == 3  # id not connected: by name, the first
    assert resolve_camera("usb-other", "Web Camera", cameras=CAMS) == 3  # the id wins over the name
    assert resolve_camera(None, "Web Camera", cameras=CAMS) == 4
    with pytest.raises(CameraError, match="camera not connected: Gone Cam"):
        resolve_camera("usb-gone", "Gone Cam", cameras=CAMS)
    with pytest.raises(CameraError, match="camera not connected: usb-gone"):
        resolve_camera("usb-gone", cameras=CAMS)


class FakeCap:
    """Delivers `frames` frames, then nothing (like a camera that hung)."""

    def __init__(self, frames):
        self.frames, self.released = frames, False

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def read(self):
        time.sleep(0.005)
        if self.frames > 0:
            self.frames -= 1
            return True, np.zeros((2, 2, 3), np.uint8)
        return False, None

    def release(self):
        self.released = True


def test_stalled_camera_yields_none_then_raises(monkeypatch):
    cap = FakeCap(3)
    monkeypatch.setattr(sources.cv2, "VideoCapture", lambda *a: cap)
    src = CameraSource(7, fps=100.0, stall_s=0.6)
    got, nones = 0, 0
    with pytest.raises(CameraError, match="camera 7 sends no frames"):
        for item in src:
            if item is None:
                nones += 1  # the caller gets control back while nothing arrives
            else:
                got += 1
    assert got >= 1 and nones >= 2
    src.close()
    assert cap.released  # by the reader thread, once it left its read


def test_camera_that_never_sends_raises(monkeypatch):
    monkeypatch.setattr(sources.cv2, "VideoCapture", lambda *a: FakeCap(0))
    src = CameraSource(0, stall_s=0.3)
    t0 = time.monotonic()
    with pytest.raises(CameraError):
        for item in src:
            assert item is None
    assert time.monotonic() - t0 < 2.0
    src.close()
