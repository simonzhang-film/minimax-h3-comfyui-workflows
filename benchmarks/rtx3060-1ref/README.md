## RTX 3060 12GB 实测 / RTX 3060 12GB Benchmark

一次 Windows 冷加载实测：**单图参考，720p / 24 fps / 8 步，10 分 45 秒完成 4.458 秒音画输出，无显存溢出。** 此结果仅覆盖单图参考（槽位 1）；未验证同时使用 6 个槽位，也不是 A100 对照测试。

One cold run on Windows: **a 4.458 s clip with audio in 10m 45s at 720p / 24 fps / 8 steps, with no out-of-memory error.** Only reference slot 1 was used. This is not a six-reference or A100 benchmark.

| 项目 / Metric | 本次记录 / Result |
|---|---|
| GPU / Driver | NVIDIA GeForce RTX 3060 (12,288 MiB), driver `621.24` |
| 系统内存 / RAM | 32 GB |
| 环境 / Environment | Windows · ComfyUI `0.46.3` · PyTorch `2.12.1+cu130` · Python `3.13.12` |
| 工作流 / Workflow | MiniMax H3 3060 多图版的单图测试副本 / Single-reference test copy of the H3 RTX 3060 multi-reference workflow |
| 生成设置 / Settings | 1280×720 · 24 fps · 8 steps · CFG 1.0 · Turbo LoRA model strength 1.0 · `res_multistep` / `simple` · SigmaShift 12.0 / 3.0 · `ref_image_size = match` |
| 参考图和随机种子 / Reference & seed | 1 slot, `<Picture 1>` · synthetic red square · fixed seed `20261219` |
| 总耗时 / End-to-end time | **645.26 s (10m 45.26s)**, cold run, from API submission to MP4 write completion |
| 显存 / Whole-GPU VRAM | Idle: **798 MiB used** · Sampled peak: **11,619 / 12,288 MiB** (`nvidia-smi`, 500 ms interval, 1,285 run samples) |
| 成片 / Actual output | **1280×720 · 24 fps · 107 frames · 4.458 s** · H.264 High / `yuv420p` |
| 音轨 / Audio | Non-silent stereo AAC-LC · 32 kHz |
| 运行结果 / Status | Success, no OOM; no resolution reduction or fallback |

**帧数说明 / Frame count:** 本次工作流输入 `length=97`，但这版 H3 节点向上对齐到 `17k+5` 的帧数档位。以 `ffprobe` 为准，实际输出 107 帧，而非 97 帧。/ In this node version, `length=97` was rounded up to the `17k+5` frame grid; `ffprobe` reported 107 frames, not 97.

### 样片与工作流 / Sample & workflow

![红方块实测样片中间帧 / Mid-frame from the actual test clip](bench_midframe.png)

- [原始成片 / Original MP4](h3_3060_bench_1ref_00001_.mp4)
- [红方块参考图 / Reference PNG](h3_bench_red_square_720p.png)
- [ComfyUI 单图工作流 / UI workflow](minimax_h3_r2v_3060_multiref_1ref_test.json) · [API prompt](api_prompt_1ref.json)

把参考 PNG 放在 ComfyUI 的 `input/` 下，再加载工作流 JSON。UI 工作流仅更新了说明文字，生成节点、连线和参数未改。API prompt 来自成片内嵌元数据，已移除运行缓存字段。/ Put the reference PNG in ComfyUI's `input/` directory before loading the workflow. Only UI annotations were edited; generation nodes, links and settings were kept. The API prompt was extracted from the MP4 with the runtime cache field removed.

已独立复核成片规格和音轨。参考 PNG 的 SHA-256 与成片内嵌的输入记录一致：`a3a4635e7bdecc5dcc7be343a34b3ec56839ad4486da9e2af62aa1186bbf37fa`。耗时和显存来自实跑报告，未附原始采样。/ Clip specs and audio were independently checked. The bundled PNG matches the SHA-256 recorded for the input in the MP4 metadata. Runtime and VRAM are from the run report; raw samples are not included.

### 复现设置 / Reproduce

1. 在工作流测试副本中，只把参考图接到槽位 1。图片为白底 1280×720，正中是 360×360 的红方块（`#E52521`）。/ On a copy of the workflow, connect only slot 1. The input is a 360×360 red square (`#E52521`) centered on a 1280×720 white canvas.
2. 保留表内参数，设置 `length=97`，将 seed 固定为 `20261219`。/ Use the settings above, keep `length=97`, and fix the seed to `20261219`.
3. 记录从队列提交到 MP4 写完的时间。每 500 ms 记录一次整卡显存，再用 `ffprobe` 核对成片。/ Time from queue submission to MP4 write completion, sample whole-GPU VRAM every 500 ms, and check the output with `ffprobe`.

```text
A matte red square cube matching <Picture 1> rests on a clean white studio tabletop, slowly rotating 45 degrees in soft natural daylight with subtle ambient room tone and gentle table friction sound. Static locked camera, 50mm lens, 24fps.
```

耗时和显存是单次测量，不是平均值或最低硬件要求。500 ms 采样可能漏掉更短的显存尖峰。/ These are single-run measurements, not averages or minimum hardware requirements. A 500 ms sampling interval may miss short-lived VRAM spikes.
