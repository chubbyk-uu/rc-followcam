"""
Read track.csv, smooth the trajectory, fill gaps, and write per-frame crop
rectangles. Then encode the cropped video with ffmpeg.

Source is 3840x2160. We crop a 1280x720 window centered on the car (=> 3x
digital zoom), then upscale to 1920x1080 output. Cropping from a sharp 4K
plate keeps the result clean even after the 1.5x upscale.
"""
import csv
import json
import numpy as np
import subprocess
from pathlib import Path

import argparse

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--preset", choices=["720p_3x", "1080p_2x"], default="720p_3x")
parser.add_argument("--src", default=str(ROOT / "src/微信视频2026-05-16_224334_795.mp4"))
parser.add_argument("--track", default=str(ROOT / "work/track.csv"))
parser.add_argument("--cmd", default=str(ROOT / "work/crop.cmd"),
                    help="path to write the ffmpeg sendcmd script")
parser.add_argument("--out", default=None, help="override output path")
args = parser.parse_args()

SRC = Path(args.src)
TRACK = Path(args.track)

# Detect source dimensions (after any rotation metadata) by asking ffprobe.
probe = subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0",
     "-show_entries", "stream=width,height:stream_side_data=rotation",
     "-of", "json", str(SRC)],
    capture_output=True, text=True, check=True,
)
info = json.loads(probe.stdout)["streams"][0]
SRC_W, SRC_H = info["width"], info["height"]
rot = 0
for sd in info.get("side_data_list", []):
    if "rotation" in sd:
        rot = int(sd["rotation"])
if rot in (90, -90, 270, -270):
    SRC_W, SRC_H = SRC_H, SRC_W
PORTRAIT = SRC_H > SRC_W
print(f"source: {SRC_W}x{SRC_H} (rotation={rot}, portrait={PORTRAIT})")

# Crop sizes: 3x and 2x zoom relative to the source. For portrait we swap so
# the crop window matches the source aspect (otherwise the crop wouldn't fit).
if args.preset == "720p_3x":
    if PORTRAIT:
        CROP_W, CROP_H = 720, 1280
    else:
        CROP_W, CROP_H = 1280, 720
    default_out = str(ROOT / "outputs/tracked/out_tracked.mp4")
else:  # 1080p_2x
    if PORTRAIT:
        CROP_W, CROP_H = 1080, 1920
    else:
        CROP_W, CROP_H = 1920, 1080
    default_out = str(ROOT / "outputs/tracked/out_tracked_1080p.mp4")
OUT_W, OUT_H = CROP_W, CROP_H
OUT = Path(args.out or default_out)
print(f"preset={args.preset}  crop={CROP_W}x{CROP_H}  out={OUT}")

rows = []
with open(TRACK) as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        rows.append([int(row[0]), int(row[1]), int(row[2]),
                     int(row[3]), int(row[4]), float(row[5]), int(row[6])])

N = len(rows)
cx = np.array([r[1] for r in rows], dtype=float)
cy = np.array([r[2] for r in rows], dtype=float)
ok = np.array([r[6] for r in rows], dtype=bool)

# 1) Reject outliers — points that jump way too far frame-to-frame are
#    spurious detections. Mark them as not ok and interpolate.
prev = None
for i in range(N):
    if not ok[i]:
        continue
    if prev is not None and i - prev[0] <= 5:
        jump = np.hypot(cx[i] - prev[1], cy[i] - prev[2])
        if jump > 250:        # >250px in <=5 frames is a teleport at this scale
            ok[i] = False
            continue
    prev = (i, cx[i], cy[i])

# 2) Fill gaps. For interior gaps: linear interpolation between neighbors.
#    For a trailing gap (car has left the frame): hold last position and let
#    a small velocity extrapolation carry the framing past the edge for a beat,
#    then clamp.
good_idx = np.where(ok)[0]
if len(good_idx) == 0:
    raise SystemExit("no detections")

cx_filled = cx.copy()
cy_filled = cy.copy()

# leading gap — hold first known
if good_idx[0] > 0:
    cx_filled[:good_idx[0]] = cx[good_idx[0]]
    cy_filled[:good_idx[0]] = cy[good_idx[0]]

# interior interpolation
cx_filled[good_idx] = cx[good_idx]
cy_filled[good_idx] = cy[good_idx]
all_idx = np.arange(N)
cx_filled = np.interp(all_idx, good_idx, cx[good_idx])
cy_filled = np.interp(all_idx, good_idx, cy[good_idx])

# trailing gap — extrapolate briefly using last velocity, then clamp
last_good = good_idx[-1]
if last_good < N - 1:
    # estimate velocity from the last 30 good frames
    tail = good_idx[good_idx >= max(0, last_good - 30)]
    if len(tail) >= 2:
        vx = (cx[tail[-1]] - cx[tail[0]]) / max(1, tail[-1] - tail[0])
        vy = (cy[tail[-1]] - cy[tail[0]]) / max(1, tail[-1] - tail[0])
    else:
        vx = vy = 0.0
    for i in range(last_good + 1, N):
        # extrapolate for up to 20 frames, then hold (otherwise we drift wildly)
        steps = min(i - last_good, 20)
        cx_filled[i] = cx[last_good] + vx * steps
        cy_filled[i] = cy[last_good] + vy * steps

# 3) Smooth with a Gaussian-ish moving average. 0.5s window @ 60fps = 30 frames.
def smooth(x, win):
    k = np.exp(-0.5 * (np.arange(-win, win + 1) / (win / 2.0))**2)
    k /= k.sum()
    # reflective padding to avoid edge collapse
    pad = np.concatenate([x[win-1::-1], x, x[-1:-win-1:-1]])
    return np.convolve(pad, k, mode="same")[win:win + len(x)]

cx_s = smooth(cx_filled, 18)
cy_s = smooth(cy_filled, 18)

# 4) Convert centers to crop top-left and clamp to image bounds
x0 = np.clip(cx_s - CROP_W / 2, 0, SRC_W - CROP_W)
y0 = np.clip(cy_s - CROP_H / 2, 0, SRC_H - CROP_H)
# round to even pixels — required by some encoders for the crop filter
x0 = (np.round(x0) // 2 * 2).astype(int)
y0 = (np.round(y0) // 2 * 2).astype(int)

# 5) Write a sendcmd script that animates ffmpeg's crop filter frame-by-frame.
#    Using sendcmd is far cheaper than writing 1003 frames to disk then re-encoding.
fps = 60.07406939097392   # measured earlier
sendcmd_path = Path(args.cmd)
with open(sendcmd_path, "w") as f:
    for i in range(N):
        t = i / fps
        f.write(f"{t:.6f} crop x {x0[i]}, crop y {y0[i]};\n")

print(f"wrote {sendcmd_path} ({N} commands)")
print(f"trajectory range: x [{x0.min()}, {x0.max()}], y [{y0.min()}, {y0.max()}]")

# 6) Encode. We use sendcmd to drive crop, then scale to output size, then x264.
#    -crf 18 keeps it visually lossless; preset slow for better compression.
# Trim trailing frames where the car has fully exited the source frame —
# otherwise the last ~1.2s shows nothing but empty grass.
trim_end = (last_good + 6) / fps   # tiny buffer past the last detection
print(f"trimming output to {trim_end:.2f}s (was {N/fps:.2f}s)")

cmd = [
    "ffmpeg", "-y",
    "-i", str(SRC),
    "-t", f"{trim_end:.3f}",
    "-filter_complex",
    # No scale step — output frame size equals crop size, pixel-perfect from 4K.
    f"sendcmd=f={sendcmd_path},crop={CROP_W}:{CROP_H}:0:0",
    # CRF 14 + slower preset — at this resolution the bitrate cost is small
    # and we want max retention of the source's detail.
    "-c:v", "libx264", "-preset", "slower", "-crf", "14",
    "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "192k",
    str(OUT),
]
print("running:", " ".join(cmd))
subprocess.run(cmd, check=True)
print(f"done -> {OUT}")
