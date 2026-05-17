"""
Detect the RC car (blue body + red top) in each frame of the source video and
write a per-frame center trajectory to track.csv. Camera is static, so we use
background subtraction combined with color filtering.
"""
import cv2
import numpy as np
import csv
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(ROOT / "src/微信视频2026-05-16_224334_795.mp4"))
ap.add_argument("--out", default=str(ROOT / "work/track.csv"))
ap.add_argument("--debug-dir", default="/tmp/rc_debug")
ap.add_argument("--max-area", type=int, default=200000,
                help="reject blobs larger than this (helps exclude big distractors)")
ap.add_argument("--max-y", type=int, default=None,
                help="reject blobs whose center y is below this row")
args = ap.parse_args()

SRC = Path(args.src)
OUT_CSV = Path(args.out)
DEBUG_DIR = Path(args.debug_dir)
DEBUG_DIR.mkdir(exist_ok=True)

cap = cv2.VideoCapture(str(SRC))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
FPS = cap.get(cv2.CAP_PROP_FPS)
print(f"video: {W}x{H} {FPS}fps {N} frames")

# Build a clean background by taking the per-pixel median over ~30 sample frames.
# Static camera + the car only occupies a tiny region, so the median washes the
# car out and gives us a clean grass plate.
sample_idx = np.linspace(0, N - 1, 30, dtype=int)
samples = []
for i in sample_idx:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, f = cap.read()
    if ok:
        # Downsample for speed — median at full 4K would be slow & memory-hungry.
        samples.append(cv2.resize(f, (W // 4, H // 4)))
print(f"collected {len(samples)} samples for background")
bg_small = np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)
bg = cv2.resize(bg_small, (W, H))
cv2.imwrite(str(DEBUG_DIR / "bg.jpg"), bg)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# Color ranges in HSV for the car. The car is bright blue (cyan-ish) with red
# accents on the roof and wheels. Grass is green/yellow, so these ranges should
# not match background.
def car_color_mask(hsv):
    # blue range
    blue = cv2.inRange(hsv, (90, 80, 60), (125, 255, 255))
    # red wraps around hue 0
    red1 = cv2.inRange(hsv, (0, 110, 60), (10, 255, 255))
    red2 = cv2.inRange(hsv, (165, 110, 60), (180, 255, 255))
    return cv2.bitwise_or(blue, cv2.bitwise_or(red1, red2))

bg_hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
bg_color = car_color_mask(bg_hsv)  # things in background that share car colors

rows = []  # (frame_idx, x, y, w, h, score)
last = None  # (x, y) — last good detection
frame_idx = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    # 1) motion mask vs static background
    diff = cv2.absdiff(frame, bg)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, motion = cv2.threshold(diff_gray, 35, 255, cv2.THRESH_BINARY)

    # 2) car color mask, minus colors that exist in background
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    color = car_color_mask(hsv)
    color = cv2.bitwise_and(color, cv2.bitwise_not(bg_color))

    # 3) AND them — the car is something that both moved AND matches car colors
    mask = cv2.bitwise_and(motion, color)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    # 4) find blobs, pick the most car-like one (size + proximity to last detection)
    num, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    best_score = -1
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 800 or area > args.max_area:
            continue
        aspect = w / max(h, 1)
        if aspect < 0.4 or aspect > 4.0:
            continue
        cx, cy = cents[i]
        if args.max_y is not None and cy > args.max_y:
            continue
        score = area
        if last is not None:
            d = np.hypot(cx - last[0], cy - last[1])
            # Prefer blobs near the previous position. Heavy penalty if far.
            score = area / (1 + d / 80.0)
        if score > best_score:
            best_score = score
            best = (int(cx), int(cy), int(w), int(h), float(area))

    if best is not None:
        cx, cy, w_, h_, area = best
        last = (cx, cy)
        rows.append([frame_idx, cx, cy, w_, h_, area, 1])
    else:
        # No detection — record NaN, we'll interpolate / hold later.
        rows.append([frame_idx, -1, -1, 0, 0, 0, 0])

    if frame_idx % 60 == 0:
        # save a debug overlay every second
        dbg = frame.copy()
        if best is not None:
            cv2.rectangle(dbg, (best[0] - best[2] // 2, best[1] - best[3] // 2),
                          (best[0] + best[2] // 2, best[1] + best[3] // 2),
                          (0, 255, 255), 4)
        cv2.imwrite(str(DEBUG_DIR / f"dbg_{frame_idx:04d}.jpg"),
                    cv2.resize(dbg, (W // 3, H // 3)))
        print(f"frame {frame_idx}: {best}")

    frame_idx += 1

cap.release()

with open(OUT_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "cx", "cy", "w", "h", "area", "ok"])
    w.writerows(rows)

print(f"wrote {len(rows)} rows to {OUT_CSV}")
hits = sum(1 for r in rows if r[6] == 1)
print(f"detected on {hits}/{len(rows)} frames ({100*hits/len(rows):.1f}%)")
