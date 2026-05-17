# 遥控车视频跟随放大 + 超分 + 慢放流水线

把"镜头离得很远"的 4K 草地遥控车视频，自动**追踪小车 → 数字裁切跟随放大 → 超分提清晰度 → 0.5× 慢放插帧**，输出可看的特写镜头。

整条流水线本地跑通，全 GPU 加速。在 RTX 5080 上，一段 18 秒源视频跑完全流程约 3 分钟。

---

## 流水线四阶段

```
源 4K 60fps          → 追踪 + 裁切            → 超分                 → 0.5× 慢放
src/*.mp4              outputs/tracked/*.mp4    outputs/sr/*.mp4      outputs/slowmo/*.mp4
3840×2160 / 2160×3840  1280×720 / 720×1280      2560×1440 / 1440×2560 同分辨率，时长 2×
```

| 阶段 | 脚本 | 关键技术 |
|---|---|---|
| 1. 追踪 | `scripts/track_car.py` | OpenCV：背景差分（30 帧采样中位数）+ HSV 颜色掩膜（蓝车身 + 红轮）+ 形态学清洗 + 连通域评分 |
| 2. 裁切跟随 | `scripts/make_crop.py` | 异常点剔除 → 线性插值补洞 → 尾部速度外推 → 高斯平滑（±18 帧）→ ffmpeg `sendcmd` 逐帧裁切 |
| 3. 超分 | `scripts/sr_video.py` | Real-ESRGAN `realesr-general-x4v3`（SRVGGNetCompact），4× SR 后 GPU 上 `area` 降采到 2×，比原生 2× 模型更保留细节 |
| 4. 慢放插帧 | `scripts/interp_video.py` | RIFE v4.26 光流插帧，每两帧之间生成一帧（`timestep=0.5`），帧数翻倍、帧率不变 → 0.5× 慢放 |

---

## 目录结构

```
tt/
├── src/                  源视频（不入仓库）
├── outputs/              所有处理结果（不入仓库）
│   ├── tracked/          裁切跟随，无 SR
│   ├── sr/               超分到 1440p
│   └── slowmo/           0.5× 慢放
├── work/                 中间产物：track*.csv、crop*.cmd（不入仓库）
├── scripts/              4 个流水线脚本
└── models/               模型权重 + 网络代码
    ├── sr/               realesr-general-x4v3.pth
    └── rife/
        ├── model/        warplayer.py + loss.py（RIFE 共用模块）
        └── train_log/    flownet.pkl + IFNet_HDv3.py + RIFE_HDv3.py + refine.py
```

---

## 快速开始

源视频放进 `src/`，从项目根运行：

```bash
# 1. 追踪小车，输出每帧位置到 work/track.csv
python3 scripts/track_car.py --src src/INPUT.mp4 --out work/track.csv

# 1.1 （可选）如果画面里有大块红/蓝干扰物（包、衣物等），加约束：
python3 scripts/track_car.py --src src/INPUT.mp4 --out work/track.csv \
        --max-area 60000        # blob 面积上限，挡掉大块干扰
        --max-y 2900            # blob y 坐标上限，挡掉底部干扰

# 2. 裁切跟随。preset 决定裁切窗口大小：
#    720p_3x  → 1280×720 / 720×1280（3× 放大）
#    1080p_2x → 1920×1080 / 1080×1920（2× 放大）
python3 scripts/make_crop.py --src src/INPUT.mp4 --track work/track.csv \
        --cmd work/crop.cmd --out outputs/tracked/INPUT.mp4 --preset 720p_3x

# 3. 超分（720p → 1440p 或 1080p → 2160p）
python3 scripts/sr_video.py --src outputs/tracked/INPUT.mp4 \
        --out outputs/sr/INPUT.mp4

# 4. 0.5× 慢放，60fps 保持
python3 scripts/interp_video.py --src outputs/sr/INPUT.mp4 \
        --out outputs/slowmo/INPUT.mp4 --encoder hevc_nvenc
```

---

## 实现细节 & 设计取舍

### 横竖屏自动识别

源视频的 `rotation` 元数据（手机录像常见 `-90`）由 ffprobe 读取后，`make_crop.py` 自动交换 `SRC_W/SRC_H` 并按对应方向选裁切窗口。OpenCV 和 ffmpeg 在解码时都自动应用旋转，所以工作分辨率一致。

### 为什么裁切不上采样

第一次尝试是 `crop 1280×720 → scale 1920×1080`，结果用户反馈"清晰度下降很多"。原因是 Lanczos 上采样把 4K 的细节稀释了。改成**裁切后不缩放**，每个输出像素都 1:1 来自 4K 源 —— 锐度立刻回来。需要高分辨率时改去走 SR 阶段。

### 为什么 SR 用 4× 模型再降到 2×

Real-ESRGAN 的原生 2× 模型（`x2plus`）训练目标偏去噪，结果偏柔；用 `realesr-general-x4v3`（4×）后在 GPU 用 `F.interpolate(mode="area")` 降到 2×，细节保留显著更多。

试过更重的 transformer 模型 `4xRealWebPhoto_v4_dat2`（DAT2），观感略好但慢 100× 以上，性价比低，已弃用。

### 为什么 RIFE 慢放不带音轨

时间轴被拉到 2×，原音轨不再同步。如果要加音轨需要 `atempo=0.5`（保持音调）或直接 0.5× 重采样（音调降一个八度，机械声更带"慢动作感"）。当前实现选择不复用音频，输出无声。

### 为什么编码器分两条路

CPU 软编（`libx264 -preset slow`）压缩效率最高、但单线程吃满 CPU；NVENC HEVC（GPU 独立编码芯片，**不占用 CUDA 核心**）速度快 3–5×、CPU 几乎闲置，同质量文件可缩小到 1/5。`interp_video.py` 默认 `x264`，也接受 `--encoder hevc_nvenc` 或 `--encoder h264_nvenc`。

### 关于追踪失败的兜底

`track_car.py` 给 blob 评分时同时考虑面积和与上一帧的距离（`area / (1 + d/80)`），所以临时跳变的杂点会被惩罚。**但如果车真的出框、画面里又有跟车颜色相近的大块物体（塑料袋、包等），tracker 会锁错**。两层防线：

1. tracker 端：用 `--max-area` 限制 blob 大小、`--max-y` 限制位置；
2. crop 端：`make_crop.py` 内置异常点剔除（`>250 px 在 ≤5 帧`视为跳变）+ 尾部速度外推（最多 20 帧后保持），出框后画面自然停在边缘。

### 关于 RIFE 在 fp16 下的修正

`models/rife/model/warplayer.py` 里 `backwarp_tenGrid` 默认用 fp32 构造，与 fp16 输入做 `grid_sample` 时会 `RuntimeError: expected scalar type Half but found Float`。打了个小补丁：构造网格时 `.to(dtype=tenFlow.dtype)`，缓存键也加上 dtype，fp16 / bf16 / fp32 各算各的。

---

## 环境

- Python 3.11
- PyTorch 2.10.0 + CUDA 12.8
- GPU: 测试用 RTX 5080（Blackwell sm_120, 16 GB），其他 8 GB+ CUDA 卡也够
- Python 包：`torch`, `numpy`, `opencv-python`, `spandrel`
- 系统：ffmpeg ≥ 6（要带 NVENC 支持），ffprobe

---

## 模型来源

- **Real-ESRGAN general-x4v3**：[xinntao/Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases) → `realesr-general-x4v3.pth`
- **RIFE v4.26**：[hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE) README 里的 Google Drive / 百度网盘链接，下载 `RIFEv4.26_0921.zip`，解压后 `train_log/` 整个放到 `models/rife/train_log/`，并保留 `model/warplayer.py`、`model/loss.py`

模型权重已经一起提交进仓库（合计约 28 MB），开箱即用。
