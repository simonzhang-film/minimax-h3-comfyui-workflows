# MiniMax H3 Ref2VA · ComfyUI 多图参考开源工作流

<p align="center">
  <a href="https://colab.research.google.com/github/simonzhang-film/minimax-h3-comfyui-workflows/blob/main/notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
  </a>
  <img src="https://img.shields.io/badge/ComfyUI-100%25%20原生核心节点-2ea44f" alt="100% Native ComfyUI" />
  <img src="https://img.shields.io/badge/Model-MiniMax%20H3%20Ref2VA-6f42c1" alt="MiniMax H3 Ref2VA" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" />
</p>

<p align="center">
  <a href="./README.md">English</a> | <strong>简体中文</strong>
</p>

两套**零第三方自定义节点依赖（100% 原生 ComfyUI）** 的 **MiniMax H3 Ref2VA（多图参考生视频+音频）** 开源工作流，支持 **最多 6 槽位参考图（`<Picture 1>`~`<Picture 6>`）**，一次推理同步输出 **24fps 视频 + 原生立体声与对白口型**。

本仓库同时提供**面向 12GB 消费级显卡**与**面向云端大显存旗舰**的双版本工作流：

1. **RTX 3060 12GB 轻量消费版**：裁剪版 INT8 底模 + INT8 视频 VAE + 8 步 Turbo LoRA，用于本地 `1280×720` 多图参考生成；下方已附 **RTX 3060 单图实测基准与样片**。
2. **A100 80GB / Colab G4 96GB 旗舰版**：满血 BF16（或完整未裁剪 INT8）底模 + FP16 无损防色带视频 VAE + `ref_image_size="max"`，原生直出 `1344×768`、`10.125 秒 (243f)` 长镜头，内置 **8 步快抽 / 24 步精修双档切换开关**；已由作者在 **Google Colab G4（96GB）** 实跑通过。

---

## 双工作流规格对比

| 对比维度 | 12GB 轻量消费版 ([JSON](./workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json)) | 高显存旗舰版 ([JSON](./workflows/minimax_h3_r2v_a100_g4_flagship.json)) |
| :--- | :--- | :--- |
| **适用显卡** | RTX 3060 12GB / 12–16GB NVIDIA CUDA 显卡 | Colab G4 (96GB) / A100 80GB / H100 *（A100 40GB 可换 INT8）* |
| **验证状态** | 已公开实测（RTX 3060 12GB 单图冷加载：10 分 45 秒、峰值 11,619 MiB、无 OOM；2–6 槽位并发暂未公开基准，建议先从 1–3 槽测起） | 已由作者在 Google Colab G4（96GB）实跑通过 *（暂未留存计时/显存采样日志；欢迎社区补充 A100 40GB/80GB 实测 PR）* |
| **自定义节点依赖** | **0 个（100% 原生 ComfyUI 节点）** | **0 个（100% 原生 ComfyUI 节点）** |
| **多图参考槽位** | 6 槽位（`<Picture 1>` ~ `<Picture 6>`） | 6 槽位（`<Picture 1>` ~ `<Picture 6>`） |
| **扩散底模 (UNET)** | `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（`weight_dtype=fp8_e4m3fn`） | `minimax_h3_ref2va_bf16.safetensors` *（可选未裁剪 `int8_convrot`）* |
| **多模态编码器** | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| **视频 VAE** | `minimax_h3_video_vae_int8_convrot.safetensors`（~2.81 GB） | `minimax_h3_video_vae_fp16.safetensors`（~5.21 GB，*暗场防色带*） |
| **音频 VAE** | `minimax_h3_audio_vae_fp32.safetensors`（~0.56 GB） | `minimax_h3_audio_vae_fp32.safetensors`（~0.56 GB） |
| **分辨率与帧数** | `1280×720 @ 24fps` · 输入 `length=97`（`17k+5` 对齐 `107f / 4.46s`）或 `length=65`（`73f / 3.04s`） | `1344×768 @ 24fps` · 输入 `length=243`（`243f / 10.125s`） |
| **参考图精度** | `ref_image_size = "match"` | `ref_image_size = "max"` *（最高 2048px 细节贯通）* |
| **Turbo 8-Step LoRA** | 默认开启（`1.0`）· 8 步直出 | 双档开关（`0.0`=24步精修 / `1.0`=8步快速抽卡） |
| **SigmaShift (视频/音频)** | `12.0 / 3.0` | `11.0 / 3.0` |
| **采样器 / CFG** | `res_multistep` · `simple` · `CFG = 1.0` (`ConditioningZeroOut`) | `res_multistep` · `simple` · `CFG = 1.0` (`ConditioningZeroOut`) |

---

## 快速上手

### 环境前置要求

- **显卡要求**：**本地推理必须使用 NVIDIA CUDA GPU**，不支持 Apple Silicon / MPS（macOS 仅可用于运行辅助脚本或连接远程 / Colab ComfyUI 服务）。
- **系统内存（RAM）**：12GB 显卡本地运行建议 **`>= 32 GB RAM`**（裁剪版 UNET ~19.5 GB + Qwen3-VL ~14.6 GB 依赖系统内存 offload，RTX 3060 实测机为 32 GB RAM）。
- **ComfyUI 与依赖**：最新版原生 [ComfyUI](https://github.com/comfyanonymous/ComfyUI)（已在 `0.46.3` 实测通过，零自定义节点），以及 `huggingface_hub[cli,hf_transfer]`、`av`、`imageio-ffmpeg`。
- **磁盘空间**：`12gb` ≈ **~39.3 GB** · `flagship-int8` ≈ **~53.9 GB** · `flagship-bf16` ≈ **~88.5 GB** *（BF16 下载与暂存建议预留 `>= 150 GB` 可用空间）*。

### 方案 A：本地部署（RTX 3060 12GB / NVIDIA CUDA 显卡）

1. **将 [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 更新到最新版本**（无需安装任何自定义插件），并在 ComfyUI 的 Python 环境中安装所需依赖：

   ```bash
   pip install -U "huggingface_hub[cli,hf_transfer]" av imageio-ffmpeg
   ```

2. **克隆本仓库并运行下载脚本：**

   **Windows (PowerShell)：**
   ```powershell
   git clone https://github.com/simonzhang-film/minimax-h3-comfyui-workflows.git
   cd minimax-h3-comfyui-workflows
   .\scripts\download_models.ps1 -Preset 12gb -ComfyUIDir "C:\ComfyUI" -Fast
   ```

   **Linux / WSL / Cloud Shell：**
   ```bash
   git clone https://github.com/simonzhang-film/minimax-h3-comfyui-workflows.git
   cd minimax-h3-comfyui-workflows
   bash ./scripts/download_models.sh --preset 12gb --comfyui-dir /path/to/ComfyUI --fast
   ```

3. 将 [`workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json`](./workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json) 直接拖入 ComfyUI 画布。
4. **运行前务必替换默认占位图并注意槽位连续性：**
   - 模板中的 `ref_01_character_a.png`~`ref_06_micro_detail.png` 为占位文件名，你的 `ComfyUI/input/` 目录下默认不存在，直接运行会报文件缺失。
   - 若只需少于 6 张参考图，请**从 Node 7（`<Picture 1>`）起连续占用**以防 `<Picture N>` 标签错位，并对所有未使用的 `LoadImage` 节点（如 Node 8、9、31、32、33）按 **`Ctrl+M` 静音**或断开连线。
   - 修改 **Node 10** 提示词后点击运行。

### 方案 B：Google Colab 一键运行（G4 96GB / A100 80GB / A100 40GB）

点击下方按钮即可一键打开配套 Notebook，内置显存自适应（`>= 75,000 MiB` 自动开启 `--highvram`）、权重下载与预置双工作流。**已由作者在 Google Colab G4（96GB）实跑通过。**

**Notebook Cell 3 默认下载 `flagship-int8`（~53.9 GB）并自动将预置旗舰工作流的 Node 1 (`UNETLoader`) 同步为 `minimax_h3_ref2va_int8_convrot.safetensors`**，开箱即可直接运行（80GB/96GB 显卡如需满血 BF16，可在 Cell 3 下拉切为 `flagship-bf16`）：

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simonzhang-film/minimax-h3-comfyui-workflows/blob/main/notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb)

完整命令行部署与省 CU 策略请查看 **[docs/colab_guide_zh.md](./docs/colab_guide_zh.md)**。

---

## RTX 3060 12GB 单图实测

720p / 24 fps / 8 步，单次冷加载 **10 分 45 秒**，整卡采样峰值 **11,619 / 12,288 MiB**，无显存溢出。输入 `length=97`，实际输出 **107 帧 / 4.458 秒**（`17k+5` 帧数网格对齐），带非静音 32 kHz 立体声 AAC-LC 音轨。本次只测试了 1 个参考槽位（`<Picture 1>`）。

- [完整实测记录、样片及复现文件](benchmarks/rtx3060-1ref/README.md) · [直达实测样片 (MP4)](benchmarks/rtx3060-1ref/h3_3060_bench_1ref_00001_.mp4)

<details>
<summary>展开查看 RTX 3060 单图实测中间帧截图</summary>

![RTX 3060 单图实测样片中间帧](benchmarks/rtx3060-1ref/bench_midframe.png)

</details>

---

## 所需模型清单（`Comfy-Org/MiniMax-H3`）

所有模型权重均来自 Hugging Face 官方仓库：**[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)**。

| 模型组件 | 文件名 | ComfyUI 存放目录 | 约计体积 | 12GB 版 | 旗舰版 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **底模（12GB 裁剪 INT8）** | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | `models/diffusion_models/` | ~19.5 GB | 必选 | — |
| **底模（完整未裁剪 INT8）** | `minimax_h3_ref2va_int8_convrot.safetensors` | `models/diffusion_models/` | ~31.7 GB | — | 可选（Colab 省时 / 40GB） |
| **底模（满血 BF16）** | `minimax_h3_ref2va_bf16.safetensors` | `models/diffusion_models/` | ~66.3 GB | — | 默认（80GB / 96GB） |
| **多模态文本编码器** | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `models/text_encoders/` | ~14.6 GB | 必选 | 必选 |
| **视频 VAE（INT8）** | `minimax_h3_video_vae_int8_convrot.safetensors` | `models/vae/` | ~2.81 GB | 必选 | — |
| **视频 VAE（FP16 无损）** | `minimax_h3_video_vae_fp16.safetensors` | `models/vae/` | ~5.21 GB | — | 必选 |
| **音频 VAE（FP32）** | `minimax_h3_audio_vae_fp32.safetensors` | `models/vae/` | ~0.56 GB | 必选 | 必选 |
| **Turbo 8 步加速 LoRA** | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | `models/loras/` | ~1.82 GB | 必选 | 推荐（第 1 阶段抽卡） |

> **各预设总下载体积：** `12gb` ≈ **~39.3 GB** · `flagship-int8` ≈ **~53.9 GB** · `flagship-bf16` ≈ **~88.5 GB**。

---

## 旗舰版两阶段出片工作法（8 步快测 → 24 步精修）

在 `1344×768` + `243 帧`（10.125 秒）规格下，建议先低成本验证提示词与参考图组合，再切回 24 步精出成片：

1. **第 1 阶段（8 步 Turbo 快测）**：将 **Node 5 (`LoraLoader`)** 设为 `strength_model = 1.0`，**Node 12 (`KSampler`)** 设为 `steps = 8`、`cfg = 1.0`。快速出 2–3 条草稿验证 `<Picture 1>`~`<Picture 6>` 槽位绑定、角色还原度、镜头节奏与台词时长。
2. **第 2 阶段（24 步旗舰精修）**：确认提示词与参考图组合无误后，将 **Node 5** 改回 `strength_model = 0.0`、**Node 12** 改回 `steps = 24`、`cfg = 1.0`，渲染最终 10.125 秒电影母版。

> **关于随机种子（`seed`）的两点重要说明：**
> - **8 步 Turbo 与 24 步原版之间不保证同种子同画面**：关闭蒸馏加速 LoRA 并将步数从 `8` 改为 `24` 会改变去噪轨迹，**复用第 1 阶段的 `seed` 不能保证 1:1 复现相同的构图、动作或口型**；切到 24 步精修后，通常仍需按需要抽 1–2 个 seed 选优。
> - **如何复现某次成片**：两条工作流默认 `control_after_generate = randomize`（每次点击运行后输入框会自动跳成下一个随机数）。如需在**相同的模型、LoRA 强度与步数**下复现某条视频或做提示词 A/B 对比，请先从 ComfyUI 队列历史（History）或已保存 MP4 的元数据中取回当次实际使用的 seed，填回 **Node 12** 并将 `control_after_generate` 设为 `fixed`。

---

## 常见报错排查

<details>
<summary>展开查看高频报错与解决方法</summary>

| 报错 / 异常现象 | 常见原因 | 解决方法 |
| :--- | :--- | :--- |
| 找不到 `MiniMaxH3ReferenceToVideo` 或 `MiniMaxH3SigmaShift` | ComfyUI 核心版本过旧 | 更新原生 [ComfyUI](https://github.com/comfyanonymous/ComfyUI)（`git pull` + `pip install -r requirements.txt`），**不要**安装第三方插件。 |
| `SaveVideo` / `CreateVideo` 封装 MP4 失败 | 缺少 Python 视频编码后端 | 在 ComfyUI 的 Python 环境中运行 `pip install -U av imageio-ffmpeg`。 |
| `LoadImage` 报 `ref_02_...` 等占位文件不存在 | 未使用的模板槽位仍保持连接 | 从 Node 7（`<Picture 1>`）起连续替换要用的图片，并将所有多余的 `LoadImage` 节点按 **`Ctrl+M` 静音**或断开连线。 |
| `Value not in list: unet_name: minimax_h3_ref2va_bf16.safetensors` | 手动下载了 `flagship-int8` 但未同步 Node 1 | 将 Node 1 (`UNETLoader`) 改为 `minimax_h3_ref2va_int8_convrot.safetensors`（Colab Notebook Cell 3 会自动完成切换）。 |
| 12GB 显卡运行报 CUDA OOM | 权重/参数不对、内存不足 `< 32 GB` 或并发槽位过多 | 确认使用 `pruned_int8_convrot` + `weight_dtype=fp8_e4m3fn` + INT8 视频 VAE + `ref_image_size="match"` + `length <= 97`；建议 `>= 32 GB` 系统内存；从 1–3 张参考图测起，连跑间隙释放显存，或启动加 `--lowvram`。 |
| 8 步出图异常/噪点，或调高 `CFG > 1.0` 报错 | 8 步漏开 Turbo LoRA，或 `negative` 误接了 `CLIPTextEncode` | 8 步时确认 **Node 5 `strength_model = 1.0`**（24 步精修改为 `0.0`）；如需 `cfg > 1.0`，切勿把普通 `CLIPTextEncode` 接入 `KSampler.negative`，应复制一个 `MiniMaxH3ReferenceToVideo` 节点。 |

</details>

---

## 节点拓扑结构

<details>
<summary>展开查看原生 ComfyUI 节点流程图</summary>

```mermaid
flowchart LR
    subgraph G1["① 模型加载 Model Loaders"]
        UNET["UNETLoader<br/>MiniMax H3 Ref2VA"] --> LORA["LoraLoader<br/>Turbo 8-Step 双档开关"]
        CLIP["CLIPLoader<br/>Qwen3-VL 32B NVFP4"] --> LORA
        LORA --> SHIFT["MiniMaxH3SigmaShift<br/>视频/音频偏移"]
        VVAE["VAELoader<br/>Video VAE"]
        AVAE["VAELoader<br/>Audio VAE FP32"]
    end

    subgraph G2["② 6 槽位多图参考"]
        R1["LoadImage 1 → &lt;Picture 1&gt;"]
        R2["LoadImage 2 → &lt;Picture 2&gt;"]
        R3["LoadImage 3 → &lt;Picture 3&gt;"]
        R4["LoadImage 4 → &lt;Picture 4&gt;"]
        R5["LoadImage 5 → &lt;Picture 5&gt;"]
        R6["LoadImage 6 → &lt;Picture 6&gt;"]
    end

    subgraph G3["③ 提示词与条件编码"]
        R2V["MiniMaxH3ReferenceToVideo<br/>Prompt + 6图参考 + 音视频潜变量"]
        ZERO["ConditioningZeroOut<br/>CFG=1.0 省50%算力"]
        R2V --> ZERO
    end

    subgraph G4["④ 采样与音画分离"]
        KS["KSampler<br/>res_multistep / simple"]
        SEP["LTXVSeparateAVLatent"]
        KS --> SEP
    end

    subgraph G5["⑤ 解码与封装输出"]
        VD["VAEDecode"]
        AD["VAEDecodeAudio"]
        CV["CreateVideo (24fps)"]
        SV["SaveVideo (带音轨 MP4)"]
        VD --> CV
        AD --> CV
        CV --> SV
    end

    LORA --> R2V
    VVAE --> R2V
    AVAE --> R2V
    R1 & R2 & R3 & R4 & R5 & R6 --> R2V
    SHIFT --> KS
    R2V --> KS
    ZERO --> KS
    SEP --> VD
    SEP --> AD
    VVAE --> VD
    AVAE --> AD
```

</details>

---

## 配套 Agent Skill

将 [`skills/minimax-h3-comfyui/`](./skills/minimax-h3-comfyui/SKILL.md) 安装到 AI 编程助手（Antigravity、Claude Code、Codex），自动完成预设选型、`<Picture 1>`~`<Picture 6>` 提示词校验、无损 UI/API 工作流生成、ComfyUI API 跑图与显存采样，以及 `ffprobe` 音视频验收（零 `pip` 依赖）：

```bash
npx skills add simonzhang-film/minimax-h3-comfyui-workflows
```

也可直接将 [`skills/minimax-h3-comfyui/`](./skills/minimax-h3-comfyui/) 复制到对应工具的 skills 目录（如 `.agents/skills/`、`.claude/skills/` 或 `~/.gemini/config/skills/`）。

---

## 配套文档与脚本

- **[6 槽位多图参考提示词编写指南（中文）](./docs/prompt_guide_zh.md)** | **[English](./docs/prompt_guide.md)** — `<Picture 1>`~`<Picture 6>` 绑定语法、6 模块电影感 Prompt 模板、`17k+5` 帧数规范、原生立体声/对白技巧与 CFG 避坑说明。
- **[Google Colab G4 / A100 部署指南（中文）](./docs/colab_guide_zh.md)** | **[English](./docs/colab_guide.md)** — 显卡对比表、显存策略与命令行部署方案。
- **[跨平台模型下载脚本](./scripts/)** — 提供 Bash（`download_models.sh`）和 Windows PowerShell（`download_models.ps1`），支持 `--preset 12gb | flagship-int8 | flagship-bf16 | all`。
- **[配套 Agent Skill](#配套-agent-skill)** — 开放标准 Skill，内置零依赖 Python 辅助脚本。

---

## 仓库目录结构

```text
minimax-h3-comfyui-workflows/
├── workflows/
│   ├── minimax_h3_r2v_rtx3060_12gb_multiref.json   # 12GB 消费级版（720p, length=97 -> 107f / 4.46s, 8 步 Turbo）
│   └── minimax_h3_r2v_a100_g4_flagship.json        # 高显存旗舰版（1344x768, 243f / 10.125s, 24/8 步双档）
├── skills/
│   └── minimax-h3-comfyui/                         # 开放 Agent Skill（SKILL.md + 参考手册 + 零依赖脚本）
├── benchmarks/
│   └── rtx3060-1ref/                               # RTX 3060 12GB 单图实测记录、样片与复现文件
├── scripts/
│   ├── download_models.sh                          # Linux / WSL / Colab 权重下载脚本
│   └── download_models.ps1                         # Windows PowerShell 权重下载脚本
├── notebooks/
│   └── MiniMax_H3_ComfyUI_Colab_Flagship.ipynb     # Google Colab G4 / A100 一键启动 Notebook
├── docs/
│   ├── colab_guide.md                              # Colab 部署指南（EN）
│   ├── colab_guide_zh.md                           # Colab 部署指南（ZH）
│   ├── prompt_guide.md                             # 6 槽位多图参考提示词指南（EN）
│   └── prompt_guide_zh.md                          # 6 槽位多图参考提示词指南（ZH）
├── README.md
├── README_ZH.md
└── LICENSE
```

---

## 开源协议

本仓库基于 [MIT License](./LICENSE) 开源。MiniMax H3 模型权重遵循上游 **MiniMax H3** 及 **Comfy-Org/MiniMax-H3** 的对应授权协议。
