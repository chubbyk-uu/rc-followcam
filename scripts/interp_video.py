"""
0.5x slow-motion via RIFE frame interpolation. For each consecutive pair of
source frames we generate one mid-frame; output frame count is 2N-1, output
fps unchanged so playback is half-speed.

Decode source with ffmpeg → numpy frames → torch on CUDA → RIFE → encode back
with ffmpeg. Same pipe pattern as sr_video.py.
"""
import sys, os, time, subprocess, argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
# RIFE model + code. Adding this dir to sys.path lets the network files'
# `from model.warplayer import warp` and `from train_log.IFNet_HDv3 import *`
# resolve as expected.
RIFE_DIR = ROOT / "models/rife"
sys.path.insert(0, str(RIFE_DIR))

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", default=None)
ap.add_argument("--scale", type=float, default=1.0,
                help="RIFE internal scale. 1.0 = full-res (best quality, more VRAM); "
                     "0.5 = half-res flow (recommended for >= 4K input)")
ap.add_argument("--encoder", default="x264",
                choices=["x264", "h264_nvenc", "hevc_nvenc"],
                help="x264 = libx264 slow CPU (highest compression efficiency); "
                     "*_nvenc = GPU hardware encode on NVENC chip (frees CPU, 3-5x faster)")
ap.add_argument("--ss", default=None, help="optional start time for sampling")
ap.add_argument("--t", default=None, help="optional duration for sampling")
args = ap.parse_args()

SRC = Path(args.src)
OUT = Path(args.out or SRC.with_name(SRC.stem + "_slowmo" + SRC.suffix))

# Probe source dimensions + fps
_probe = subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0",
     "-show_entries", "stream=width,height,r_frame_rate",
     "-of", "json", str(SRC)],
    capture_output=True, text=True, check=True,
)
_info = json.loads(_probe.stdout)["streams"][0]
W, H = _info["width"], _info["height"]
_num, _den = _info["r_frame_rate"].split("/")
FPS = float(_num) / float(_den)
print(f"src: {W}x{H} @ {FPS:.4f}fps  ->  out: {OUT}  (2x frames, same fps -> 0.5x speed)")

device = torch.device("cuda")
# RIFE 4.x uses fp16-safe ops; bf16 also works on Blackwell, slightly more headroom.
dtype = torch.float16

# Padding rule from RIFE inference: dimensions must be multiples of `tmp`
tmp = max(128, int(128 / args.scale))
PH = ((H - 1) // tmp + 1) * tmp
PW = ((W - 1) // tmp + 1) * tmp
PAD = (0, PW - W, 0, PH - H)   # left, right, top, bottom for F.pad on last 2 dims
print(f"  rife scale={args.scale}  pad to {PW}x{PH}")

print("loading RIFE…")
from train_log.RIFE_HDv3 import Model
model = Model()
model.load_model(str(RIFE_DIR / "train_log"), -1)
model.eval()
# load_model leaves params on cuda but in fp32. Cast flownet to fp16.
model.flownet = model.flownet.to(device).to(dtype)

torch.set_grad_enabled(False)
torch.backends.cudnn.benchmark = True

# Decode pipe
dec_cmd = ["ffmpeg", "-v", "error"]
if args.ss:
    dec_cmd += ["-ss", args.ss]
dec_cmd += ["-i", str(SRC)]
if args.t:
    dec_cmd += ["-t", args.t]
dec_cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=10**8)

# Encode pipe — output fps == source fps, but we emit 2x frames -> 0.5x speed
enc_cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", f"{FPS:.6f}",
           "-i", "-"]
# Don't try to mux audio — its timing would no longer match. Slowmo is silent.
if args.encoder == "x264":
    enc_cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "16",
                "-pix_fmt", "yuv420p"]
else:
    # NVENC: p7 = slowest preset = highest quality; cq controls quality similar
    # to crf. cq 20 ≈ visually lossless for live-action SR output.
    enc_cmd += ["-c:v", args.encoder, "-preset", "p7", "-tune", "hq",
                "-rc", "vbr", "-cq", "20", "-b:v", "0",
                "-pix_fmt", "yuv420p"]
enc_cmd += [str(OUT)]
enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=10**8)

frame_bytes = W * H * 3


def read_frame():
    buf = dec.stdout.read(frame_bytes)
    if len(buf) < frame_bytes:
        return None
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(H, W, 3).copy()
    return arr


def to_tensor(arr):
    # uint8 HxWx3 → fp16 1x3xHxW padded
    t = torch.from_numpy(arr).to(device, non_blocking=True)
    t = t.permute(2, 0, 1).unsqueeze(0).to(dtype) / 255.0
    return F.pad(t, PAD)


def to_uint8(t):
    # crop padding off, clamp, denorm
    t = t[:, :, :H, :W]
    t = (t.clamp(0, 1) * 255.0).to(torch.uint8)
    return t.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy()


# Streaming loop: maintain a single GPU-resident "prev" frame. Read next from
# stdin, interpolate, write [interp, next]. Write the very first frame once at
# the start. Result: 2N-1 frames total.
prev_np = read_frame()
if prev_np is None:
    raise SystemExit("source empty")
prev_t = to_tensor(prev_np)
enc.stdin.write(prev_np.tobytes())   # emit original frame 0

n_out = 1
n_pairs = 0
t0 = time.time()
with torch.inference_mode():
    while True:
        cur_np = read_frame()
        if cur_np is None:
            break
        cur_t = to_tensor(cur_np)
        mid = model.inference(prev_t, cur_t, timestep=0.5, scale=args.scale)
        enc.stdin.write(to_uint8(mid).tobytes())
        enc.stdin.write(cur_np.tobytes())
        n_out += 2
        n_pairs += 1
        prev_t = cur_t

        if n_pairs % 30 == 0:
            el = time.time() - t0
            print(f"  pair {n_pairs}  out_frames={n_out}  {n_pairs/el:.1f} pairs/s  ({el:.1f}s)",
                  flush=True)

enc.stdin.close()
enc.wait()
dec.wait()
el = time.time() - t0
print(f"done: {n_pairs} interp + {n_out} total frames in {el:.1f}s ({n_pairs/el:.1f} pair/s)")
print(f"output: {OUT}")
