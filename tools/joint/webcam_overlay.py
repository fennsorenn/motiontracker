"""The joint model's MHR body drawn over the webcam frames of a recorded session, from the webcam's viewpoint: the
mesh (rendered with a transparent background) at 50% plus its skeleton. Diagnosis of screen-space offsets on real
footage (owner 2026-11-26).

    python tools/joint/mhr_video.py <landmarks.jsonl> <ckpt> <out> --body data/joint/calib/owner_body_scale.npy
    MT_TRANSPARENT=1 blender -b -t 8 --python tools/render/render_blender.py -- <out>/seq.npz <out>/mesh
    python tools/joint/webcam_overlay.py <session video.webm> <out> <out>/overlay.mp4 [--fx 0.65]

<out> must hold mhr_video.py's seq.npz, times.npy, joints.npy, parents.npy, joint_names.txt and the mesh frames. The
webcam video is the raw camera image; the landmarks (and the model's camera frame) are in the mirrored image, so the
model is drawn mirrored. fx: the webcam's focal length in image widths (0.65 fitted for the owner's camera).
"""
import argparse
import subprocess
import numpy as np
from mtcore.lifter_pose import R0

W, H, ASP = 640, 480, 4 / 3
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SKIP = ("leg", "foot", "talo", "tars", "ball", "jaw", "teeth", "tongue", "eye", "body_world")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("dir"); ap.add_argument("out")
    ap.add_argument("--fx", type=float, default=0.65)
    a = ap.parse_args()
    times = np.load(f"{a.dir}/times.npy")
    J = np.load(f"{a.dir}/joints.npy") @ R0.T
    par = np.load(f"{a.dir}/parents.npy"); names = open(f"{a.dir}/joint_names.txt").read().split()
    u = W - 1 - (0.5 + a.fx * J[..., 0] / J[..., 2]) * W
    v = (0.5 + a.fx * ASP * J[..., 1] / J[..., 2]) * H
    keep = [j for j, n in enumerate(names) if par[j] >= 0 and "twist" not in n and "_proc" not in n
            and not n.endswith("_null") and not any(f in n for f in SKIP)]

    def link(j):
        p = par[j]
        while p >= 0 and ("twist" in names[p] or "_proc" in names[p]):
            p = par[p]
        return p

    def colour(n):
        if any(f in n for f in FINGERS):
            return ((255, 255, 0) if n.startswith("l_") else (255, 0, 255)), 1
        return {"l_": (0, 220, 255), "r_": (255, 140, 0)}.get(n[:2], (255, 255, 255)), 2

    def disk(img, x, y, c, r):
        x0, x1, y0, y1 = max(int(x) - r, 0), min(int(x) + r + 1, W), max(int(y) - r, 0), min(int(y) + r + 1, H)
        if x0 < x1 and y0 < y1:
            img[y0:y1, x0:x1] = c

    def seg(img, p, q, c, r):
        n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 1
        for s in np.linspace(0, 1, min(n, 2000)):
            disk(img, p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]), c, r)

    # webcam frames at the landmark times, mesh frames (mirrored) at 50%
    src = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", a.video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-vf", "fps=30", "-"],
                           stdout=subprocess.PIPE)
    mesh = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-framerate", "10", "-i", f"{a.dir}/mesh/%05d.png", "-vf", "hflip",
                             "-f", "rawvideo", "-pix_fmt", "rgba", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H * 1}",
                            "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    fi, frame = -1, None
    for i, t in enumerate(times):
        k = int(round(t * 30))
        while fi < k:
            buf = src.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break
            frame = np.frombuffer(buf, np.uint8).reshape(H, W, 3); fi += 1
        mb = mesh.stdout.read(W * H * 4)
        if frame is None or len(mb) < W * H * 4:
            break
        m = np.frombuffer(mb, np.uint8).reshape(H, W, 4).astype(np.float32)
        al = 0.5 * m[..., 3:4] / 255.0
        img = (frame.astype(np.float32) * (1 - al) + m[..., :3] * al).astype(np.uint8)
        for j in keep:
            p = link(j)
            if p < 0 or names[p] == "body_world" or J[i, j, 2] < 0.05 or J[i, p, 2] < 0.05:
                continue
            c, r = colour(names[j])
            seg(img, (u[i, p], v[i, p]), (u[i, j], v[i, j]), (0, 0, 0), r + 1)
            seg(img, (u[i, p], v[i, p]), (u[i, j], v[i, j]), c, r)
        for j in keep:
            if J[i, j, 2] > 0.05:
                disk(img, u[i, j], v[i, j], (255, 255, 255), 2)
        enc.stdin.write(img.tobytes())
    enc.stdin.close(); enc.wait(); src.kill(); mesh.kill()
    print(f"{i + 1} frames -> {a.out}")


if __name__ == "__main__":
    main()
