"""
Super-resolve the tracked 720p video to 1440p using realesr-general-x4v3 on GPU.
SR'd at 4x then downsampled to 2x on GPU (this "4x then half" pattern usually
preserves more detail than a native 2x model).

Decode source with ffmpeg → numpy frames → torch on CUDA → SR model → encode
back with ffmpeg. Audio is muxed in from the source video.
"""
import sys, os, time, subprocess, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from spandrel import ModelLoader

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(ROOT / "outputs/tracked/out_tracked.mp4"),
                help="cropped source video to super-resolve")
ap.add_argument("--out", default=None)
ap.add_argument("--ss", default=None, help="start time for sampling (e.g. '8')")
ap.add_argument("--t", default=None, help="duration in seconds (e.g. '1')")
args = ap.parse_args()

SRC = Path(args.src)
MODEL = ROOT / "models/sr/realesr-general-x4v3.pth"
MODEL_SCALE = 4
default_out = str(ROOT / "outputs/sr/out_tracked_sr_general.mp4")
OUT = Path(args.out or default_out)

# Auto-detect source resolution + framerate so the same script works for
# landscape (1280x720) and portrait (720x1280) crops.
import json as _json
_probe = subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0",
     "-show_entries", "stream=width,height,r_frame_rate",
     "-of", "json", str(SRC)],
    capture_output=True, text=True, check=True,
)
_info = _json.loads(_probe.stdout)["streams"][0]
IN_W, IN_H = _info["width"], _info["height"]
_num, _den = _info["r_frame_rate"].split("/")
FPS = f"{float(_num) / float(_den):.8f}"
# Final output is always 2x of input, independent of model scale.
# For the 4x model, we downscale on GPU after SR — this is the "SR4x then
# downsample to 2x" pattern, which typically yields sharper detail than a
# native 2x model.
OUT_W, OUT_H = IN_W * 2, IN_H * 2
print(f"src: {IN_W}x{IN_H} @ {FPS}fps  ->  out: {OUT_W}x{OUT_H}")

device = torch.device("cuda")
dtype = torch.float16

print("loading model…")
model = ModelLoader().load_from_file(str(MODEL))
print(f"  arch={model.architecture.name}  scale={model.scale}  in_nc=3")
model = model.model.to(device).to(dtype).eval()

# Decode pipe: raw rgb24 frames at native size
dec_cmd = ["ffmpeg", "-v", "error"]
if args.ss:
    dec_cmd += ["-ss", args.ss]
dec_cmd += ["-i", str(SRC)]
if args.t:
    dec_cmd += ["-t", args.t]
dec_cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=10**8)

# Encode pipe: raw rgb24 in, x264 out. Sample mode (--ss/--t) drops audio to
# keep it simple; full runs mux audio from the original source.
enc_cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{OUT_W}x{OUT_H}", "-r", FPS,
           "-i", "-"]
if not args.ss and not args.t:
    enc_cmd += ["-i", str(SRC), "-map", "0:v:0", "-map", "1:a:0?"]
enc_cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "16",
            "-pix_fmt", "yuv420p"]
if not args.ss and not args.t:
    enc_cmd += ["-c:a", "aac", "-b:a", "192k"]
enc_cmd += [str(OUT)]
enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=10**8)

frame_bytes = IN_W * IN_H * 3
n = 0
t0 = time.time()
torch.set_grad_enabled(False)
with torch.inference_mode():
    while True:
        buf = dec.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        # rgb24 → tensor [1,3,H,W] in [0,1]
        np_img = np.frombuffer(buf, dtype=np.uint8).reshape(IN_H, IN_W, 3)
        x = torch.from_numpy(np_img).to(device, non_blocking=True)
        x = x.permute(2, 0, 1).unsqueeze(0).to(dtype) / 255.0

        y = model(x)
        if MODEL_SCALE == 4:
            # 4x output → downsample to 2x using area filter (preserves detail,
            # avoids ringing). On GPU so it's basically free.
            y = F.interpolate(y, size=(OUT_H, OUT_W),
                              mode="area")
        y = (y.clamp(0, 1) * 255.0).to(torch.uint8)
        y_np = y.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy()
        enc.stdin.write(y_np.tobytes())

        n += 1
        if n % 30 == 0:
            elapsed = time.time() - t0
            print(f"  frame {n}  {n/elapsed:.1f} fps  ({elapsed:.1f}s elapsed)",
                  flush=True)

enc.stdin.close()
enc.wait()
dec.wait()

elapsed = time.time() - t0
print(f"done: {n} frames in {elapsed:.1f}s ({n/elapsed:.1f} fps)")
print(f"output: {OUT}")
