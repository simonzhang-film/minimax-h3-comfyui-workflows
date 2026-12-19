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

两套经过实战验证、**零第三方自定义节点依赖（100% 原生 ComfyUI）** 的 **MiniMax H3 Ref2VA（多图参考生视频+音频）** 开源工作流，支持 **最多 6 槽位参考图（`<Picture 1>`~`<Picture 6>`）**，一次推理同步输出 **24fps 电影级画面 + 原生立体声与对白口型**。

本仓库同时提供**面向 12GB 消费级显卡**与**面向云端大显存旗舰**的完整对照双版本：

1. **RTX 3060 12GB 轻量消费级版**：裁剪版 INT8 底模 + INT8 视频 VAE + 8 步 Turbo LoRA，用于本地生成 `1280×720` 多图参考音画；单图实测见下。
2. **A100 80GB / Colab G4 96GB 旗舰版**：满血 BF16（或完整未裁剪 INT8）底模 + FP16 无损防色带视频 VAE + `ref_image_size="max"`，原生直出 `1344×768`、`10.1 秒 (243f)` 电影级长镜头，内置 **8 步快抽 / 24 步精修双档切换开关**。

---

## 双工作流规格对比

| 对比维度 | 12GB 轻量消费版 ([JSON](./workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json)) | 高显存旗舰版 ([JSON](./workflows/minimax_h3_r2v_a100_g4_flagship.json)) |
| :--- | :--- | :--- |
| **适用显卡** | RTX 3060 12GB / 12–16GB 本地显卡 | Colab G4 (96GB) / A100 80GB / H100 *（A100 40GB 可换 INT8）* |
| **自定义节点依赖** | **0 个（100% 原生 ComfyUI 节点）** | **0 个（100% 原生 ComfyUI 节点）** |
| **多图参考槽位** | 6 槽位（`<Picture 1>` ~ `<Picture 6>`） | 6 槽位（`<Picture 1>` ~ `<Picture 6>`） |
| **扩散底模 (UNET)** | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (`fp8_e4m3fn`) | `minimax_h3_ref2va_bf16.safetensors` *（可选未裁剪 `int8_convrot`）* |
| **多模态编码器** | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| **视频 VAE** | `minimax_h3_video_vae_int8_convrot.safetensors` | `minimax_h3_video_vae_fp16.safetensors` *（暗场防色带）* |
| **音频 VAE** | `minimax_h3_audio_vae_fp32.safetensors` | `minimax_h3_audio_vae_fp32.safetensors` |
| **分辨率与时长** | `1280×720` @ 24fps · `length` 而非输出帧数：`97` / `65` | `1344×768` · `243f` (10.12s) @ 24fps |
| **参考图精度** | `ref_image_size = "match"` | `ref_image_size = "max"` *（最高 2048px 细节贯通）* |
| **Turbo 8-Step LoRA** | 默认开启（`1.0`）· 8 步直出 | 双档开关（`0.0`=24步精修 / `1.0`=8步快速抽卡） |
| **SigmaShift (视频/音频)** | `12.0 / 3.0` | `11.0 / 3.0` |
| **采样器 / CFG** | `res_multistep` · `simple` · `CFG = 1.0` (`ConditioningZeroOut`) | `res_multistep` · `simple` · `CFG = 1.0` (`ConditioningZeroOut`) |

---

## RTX 3060 12GB 单图实测

720p / 24 fps / 8 步，单次冷加载 **10 分 45 秒**，整卡采样峰值 **11,619 MiB**，无显存溢出。输入 `length=97`，实际输出 **107 帧 / 4.458 秒**，带立体声音轨。本次只测试了 1 个参考槽位。

[实测记录、样片及复现文件](benchmarks/rtx3060-1ref/README.md)

## 节点拓扑结构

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

---

## 所需模型清单（`Comfy-Org/MiniMax-H3`）

所有模型权重均来自 Hugging Face 官方仓库：**[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)**。

| 模型组件 | 文件名 | ComfyUI 存放目录 | 12GB 版 | 旗舰版 |
| :--- | :--- | :--- | :---: | :---: |
| **底模（12GB 裁剪 INT8）** | `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（~19.5 GB） | `models/diffusion_models/` | 必选 | — |
| **底模（完整未裁剪 INT8）** | `minimax_h3_ref2va_int8_convrot.safetensors`（~31.7 GB） | `models/diffusion_models/` | — | 可选（Colab 省时 / 40GB） |
| **底模（满血 BF16）** | `minimax_h3_ref2va_bf16.safetensors`（~66.3 GB） | `models/diffusion_models/` | — | 默认（80GB / 96GB） |
| **多模态文本编码器** | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（~14.6 GB） | `models/text_encoders/` | 必选 | 必选 |
| **视频 VAE（INT8）** | `minimax_h3_video_vae_int8_convrot.safetensors` | `models/vae/` | 必选 | — |
| **视频 VAE（FP16 无损）** | `minimax_h3_video_vae_fp16.safetensors` | `models/vae/` | — | 必选 |
| **音频 VAE（FP32）** | `minimax_h3_audio_vae_fp32.safetensors`（~0.56 GB） | `models/vae/` | 必选 | 必选 |
| **Turbo 8 步加速 LoRA** | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`（~1.82 GB） | `models/loras/` | 必选 | 推荐（第 1 阶段抽卡） |

---

## 快速上手

### 方案 A：本地部署（RTX 3060 12GB / 消费级显卡）

1. **将 ComfyUI 更新到最新版本**（无需安装任何自定义插件，仅需确保环境中有 `av` 与 `imageio-ffmpeg`）。
2. **运行配套脚本一键下载模型**：

   **Windows (PowerShell)：**
   ```powershell
   pip install -U "huggingface_hub[cli,hf_transfer]"
   .\scripts\download_models.ps1 -Preset 12gb -ComfyUIDir "C:\ComfyUI" -Fast
   ```

   **Linux / macOS：**
   ```bash
   pip install -U "huggingface_hub[cli,hf_transfer]"
   bash ./scripts/download_models.sh --preset 12gb --comfyui-dir /path/to/ComfyUI --fast
   ```

3. 将 [`workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json`](./workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json) 直接拖入 ComfyUI 画布。
4. 在 **Node 7、8、9、31、32、33** 中上传你的参考图（若只需 1–3 张参考图，选中多余的 `LoadImage` 按 `Ctrl+M` 静音或断开连线即可），修改 **Node 10** 提示词后点击运行。

### 方案 B：Google Colab 一键运行（G4 96GB / A100 80GB / A100 40GB）

点击下方按钮即可一键打开配套 Notebook，内置显存自适应（`>=75GB` 自动开启 `--highvram`）、极速权重下载与预置双工作流。**Notebook Cell 3 默认下载 `flagship-int8`（~53 GB）并自动将预置旗舰工作流的 Node 1 (`UNETLoader`) 同步为 `minimax_h3_ref2va_int8_convrot.safetensors`**，开箱即可直接运行（80GB/96GB 显卡如需满血 BF16，可在 Cell 3 下拉切为 `flagship-bf16`）：

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simonzhang-film/minimax-h3-comfyui-workflows/blob/main/notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb)

完整命令行部署与省 CU 策略请查看 **[docs/colab_guide_zh.md](./docs/colab_guide_zh.md)**。

---

## 旗舰版两阶段出片工作法（8 步快测 → 24 步精修）

在 `1344×768` + `243 帧`（10.1 秒）规格下，建议先低成本验证提示词与参考图组合，再切回 24 步精出成片：

1. **第 1 阶段（8 步 Turbo 快测）**：将 **Node 5 (`LoraLoader`)** 设为 `strength_model = 1.0`，**Node 12 (`KSampler`)** 设为 `steps = 8`、`cfg = 1.0`。快速出 2–3 条草稿验证 `<Picture 1>`~`<Picture 6>` 槽位绑定、角色还原度、镜头节奏与台词时长。
2. **第 2 阶段（24 步旗舰精修）**：确认提示词与参考图组合无误后，将 **Node 5** 改回 `strength_model = 0.0`、**Node 12** 改回 `steps = 24`、`cfg = 1.0`，渲染最终 10.1 秒电影母版。

> **关于随机种子（`seed`）的两点重要说明：**
> - **8 步 Turbo 与 24 步原版之间不保证同种子同画面**：关闭蒸馏加速 LoRA 并将步数从 `8` 改为 `24` 会改变去噪轨迹，**复用第 1 阶段的 `seed` 不能保证 1:1 复现相同的构图、动作或口型**；切到 24 步精修后，通常仍需按需要抽 1–2 个 seed 选优。
> - **如何复现某次成片**：两条工作流默认 `control_after_generate = randomize`（每次点击运行后输入框会自动跳成下一个随机数）。如需在**相同的模型、LoRA 强度与步数**下复现某条视频或做提示词 A/B 对比，请先从 ComfyUI 队列历史（History）或已保存 MP4 的元数据中取回当次实际使用的 seed，填回 **Node 12** 并将 `control_after_generate` 设为 `fixed`。

---

## 配套文档与脚本

- **[6 槽位多图参考提示词编写指南（中文）](./docs/prompt_guide_zh.md)** | **[English](./docs/prompt_guide.md)** — `<Picture 1>`~`<Picture 6>` 绑定语法、6 模块电影感 Prompt 模板、帧数规范、原生立体声/对白技巧与 CFG 避坑说明。
- **[Google Colab G4 / A100 部署指南（中文）](./docs/colab_guide_zh.md)** | **[English](./docs/colab_guide.md)** — 显卡对比表、显存策略与命令行部署方案。
- **[跨平台模型下载脚本](./scripts/)** — 提供 Bash（`download_models.sh`）和 Windows PowerShell（`download_models.ps1`），支持 `--preset 12gb | flagship-int8 | flagship-bf16 | all`。
- **[配套 Agent Skill（`skills/minimax-h3-comfyui`）](./skills/minimax-h3-comfyui/SKILL.md)** — 跨工具开源 Skill（兼容 `npx skills add simonzhang-film/minimax-h3-comfyui-workflows`、Antigravity、Claude Code 与 Codex），内置零依赖 Python 辅助脚本，覆盖显卡/预设选型、`<Picture 1>`~`<Picture 6>` 提示词校验、无损 UI/API 工作流副本生成、ComfyUI API 跑图与显存采样，以及 `ffprobe` 音视频验收。

---

## 配套 Agent Skill

可通过开源 Agent Skills CLI 一键安装到你的 AI 编程助手中，自动完成预设选型、提示词槽位校验、无损工作流改写、API 驱动与 `ffprobe` 成片核验：

```bash
npx skills add simonzhang-film/minimax-h3-comfyui-workflows
```

也可直接将 [`skills/minimax-h3-comfyui/`](./skills/minimax-h3-comfyui/) 复制到对应工具的 skills 目录（如 `.agents/skills/`、`.claude/skills/` 或 `~/.gemini/config/skills/`）。

---

## 开源协议

本仓库基于 [MIT License](./LICENSE) 开源。MiniMax H3 模型权重遵循上游 **MiniMax H3** 及 **Comfy-Org/MiniMax-H3** 的对应授权协议。
