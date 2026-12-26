# MiniMax H3 Ref2VA · ComfyUI Multi-Reference Workflows

<p align="center">
  <a href="https://colab.research.google.com/github/simonzhang-film/minimax-h3-comfyui-workflows/blob/main/notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
  </a>
  <img src="https://img.shields.io/badge/ComfyUI-100%25%20Native%20Nodes-2ea44f" alt="100% Native ComfyUI" />
  <img src="https://img.shields.io/badge/Model-MiniMax%20H3%20Ref2VA-6f42c1" alt="MiniMax H3 Ref2VA" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" />
</p>

<p align="center">
  <strong>English</strong> | <a href="./README_ZH.md">简体中文</a>
</p>

**Zero-custom-node (100% native ComfyUI)** workflows for **MiniMax H3 Reference-to-Video & Audio (Ref2VA)** — supporting **up to 6 simultaneous reference image slots (`<Picture 1>`–`<Picture 6>`)** with synchronized **24fps video + native stereo audio / lip-synced dialogue**.

This repository ships **two companion workflows**:

1. **12GB Consumer Edition (`RTX 3060 12GB`)** — Pruned INT8 UNET + INT8 Video VAE + 8-step Turbo LoRA for local `1280×720` generation. Includes a verified **RTX 3060 12GB single-reference benchmark** and sample MP4 below.
2. **High-VRAM Flagship Edition (`A100 80GB / Colab G4 96GB`)** — Full BF16 (or unpruned INT8) UNET + FP16 Video VAE + `ref_image_size="max"` for native `1344×768`, `10.125s (243f)` renders with a built-in **8-step Draft / 24-step Master dual-mode switch**. Run-verified by the author on **Google Colab G4 (96GB)**.

---

## Workflow Comparison

| Feature | 12GB Local Edition ([JSON](./workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json)) | High-VRAM Flagship ([JSON](./workflows/minimax_h3_r2v_a100_g4_flagship.json)) |
| :--- | :--- | :--- |
| **Target Hardware** | RTX 3060 12GB / 12–16GB NVIDIA CUDA GPUs | Colab G4 (96GB) / A100 80GB / H100 *(A100 40GB w/ INT8)* |
| **Verification Status** | Benchmarked (RTX 3060 12GB, 1-ref cold run: 10m 45s, 11,619 MiB peak, no OOM; 2–6 concurrent slots not yet publicly benchmarked — start with 1–3 slots) | Run-verified by author on Google Colab G4 (96GB) *(no timed/VRAM log archived yet; A100 40GB/80GB benchmark PRs welcome)* |
| **Custom Nodes Required** | **None (100% Native ComfyUI)** | **None (100% Native ComfyUI)** |
| **Reference Slots** | 6 (`<Picture 1>` – `<Picture 6>`) | 6 (`<Picture 1>` – `<Picture 6>`) |
| **Diffusion UNET** | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (`weight_dtype=fp8_e4m3fn`) | `minimax_h3_ref2va_bf16.safetensors` *(or unpruned `int8_convrot`)* |
| **Text / Vision Encoder** | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| **Video VAE** | `minimax_h3_video_vae_int8_convrot.safetensors` (~2.81 GB) | `minimax_h3_video_vae_fp16.safetensors` (~5.21 GB, *anti-banding*) |
| **Audio VAE** | `minimax_h3_audio_vae_fp32.safetensors` (~0.56 GB) | `minimax_h3_audio_vae_fp32.safetensors` (~0.56 GB) |
| **Resolution & Frame Count** | `1280×720 @ 24fps` · input `length=97` (`107f / 4.46s` on `17k+5` grid) or `length=65` (`73f / 3.04s`) | `1344×768 @ 24fps` · input `length=243` (`243f / 10.125s`) |
| **Reference Precision** | `ref_image_size = "match"` | `ref_image_size = "max"` *(up to 2048px detail retention)* |
| **Turbo 8-Step LoRA** | Enabled (`1.0`) · 8 steps | Dual-mode switch (`0.0` = 24-step master / `1.0` = 8-step draft) |
| **SigmaShift (V / A)** | `12.0 / 3.0` | `11.0 / 3.0` |
| **Sampler / CFG** | `res_multistep` · `simple` · `CFG = 1.0` (`ConditioningZeroOut`) | `res_multistep` · `simple` · `CFG = 1.0` (`ConditioningZeroOut`) |

---

## Quick Start

### Prerequisites

- **GPU:** **NVIDIA CUDA GPU required** for local inference. Apple Silicon / MPS is not supported for local runs (macOS can only run helper scripts or connect to a remote / Colab ComfyUI server).
- **System RAM:** **`>= 32 GB RAM`** recommended for 12GB local runs (the ~19.5 GB pruned UNET and ~14.6 GB Qwen3-VL encoder rely on CPU-RAM offload; the verified RTX 3060 machine has 32 GB RAM).
- **ComfyUI & Python packages:** Latest native [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (verified on `0.46.3`, zero custom nodes) plus `huggingface_hub[cli,hf_transfer]`, `av`, and `imageio-ffmpeg`.
- **Disk Space:** `12gb` ≈ **~39.3 GB** · `flagship-int8` ≈ **~53.9 GB** · `flagship-bf16` ≈ **~88.5 GB** *(keep `>= 150 GB` free for BF16 download/staging)*.

### Option A — Local Setup (RTX 3060 12GB / NVIDIA CUDA GPU)

1. **Update [ComfyUI](https://github.com/comfyanonymous/ComfyUI)** to a recent version (no custom nodes needed) and install the required Python packages into ComfyUI's Python environment:

   ```bash
   pip install -U "huggingface_hub[cli,hf_transfer]" av imageio-ffmpeg
   ```

2. **Clone this repository and download model weights:**

   **Windows (PowerShell):**
   ```powershell
   git clone https://github.com/simonzhang-film/minimax-h3-comfyui-workflows.git
   cd minimax-h3-comfyui-workflows
   .\scripts\download_models.ps1 -Preset 12gb -ComfyUIDir "C:\ComfyUI" -Fast
   ```

   **Linux / WSL / Cloud Shell:**
   ```bash
   git clone https://github.com/simonzhang-film/minimax-h3-comfyui-workflows.git
   cd minimax-h3-comfyui-workflows
   bash ./scripts/download_models.sh --preset 12gb --comfyui-dir /path/to/ComfyUI --fast
   ```

3. **Drag and drop** [`workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json`](./workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json) into ComfyUI.
4. **Replace placeholder reference images before queuing:**
   - The shipped JSONs reference placeholder filenames (`ref_01_character_a.png`–`ref_06_micro_detail.png`) that do **not** exist in your `ComfyUI/input/` folder — leaving an unreplaced slot connected will fail with a missing-file error.
   - If using fewer than 6 references, occupy slots **contiguously starting at Node 7 (`<Picture 1>`)** so `<Picture N>` tags never drift, and **Mute (`Ctrl+M`)** or disconnect all unused `LoadImage` nodes (Nodes 8, 9, 31, 32, 33 as needed).
   - Edit the prompt in **Node 10** and click **Queue Prompt**.

### Option B — One-Click Google Colab (G4 96GB / A100 80GB / A100 40GB)

Click the badge below to launch ComfyUI with auto-VRAM `--highvram` detection (`>= 75,000 MiB`), automatic model downloads, and both workflows pre-installed. **Run-verified on Google Colab G4 (96GB).**

**By default, Cell 3 downloads `flagship-int8` (~53.9 GB) and automatically switches the pre-loaded flagship workflow's Node 1 (`UNETLoader`) to `minimax_h3_ref2va_int8_convrot.safetensors`** so it runs out of the box (select `flagship-bf16` in Cell 3 for full ~88.5 GB BF16 on 80GB/96GB GPUs):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simonzhang-film/minimax-h3-comfyui-workflows/blob/main/notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb)

Or follow the full CLI & cost-optimization walkthrough in **[docs/colab_guide.md](./docs/colab_guide.md)**.

---

## RTX 3060 12GB Single-Reference Benchmark

720p / 24 fps / 8 steps: **10m 45s** in one cold run, **11,619 / 12,288 MiB** sampled whole-GPU peak, no OOM. Input `length=97` yielded **107 frames / 4.458 s** (aligned to the `17k+5` frame grid) with non-silent 32 kHz stereo AAC-LC audio. Only reference slot 1 (`<Picture 1>`) was tested.

- [Full benchmark log, sample MP4, and reproduction files](benchmarks/rtx3060-1ref/README.md) · [Direct sample clip (MP4)](benchmarks/rtx3060-1ref/h3_3060_bench_1ref_00001_.mp4)

<details>
<summary>Preview mid-frame from the RTX 3060 test clip</summary>

![Mid-frame from the RTX 3060 single-reference test clip](benchmarks/rtx3060-1ref/bench_midframe.png)

</details>

---

## Required Model Weights (`Comfy-Org/MiniMax-H3`)

All weights come directly from the official Hugging Face repository: **[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)**.

| Component | Filename | Target ComfyUI Folder | Approx. Size | 12GB | Flagship |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **UNET (12GB Pruned INT8)** | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | `models/diffusion_models/` | ~19.5 GB | Required | — |
| **UNET (Unpruned INT8)** | `minimax_h3_ref2va_int8_convrot.safetensors` | `models/diffusion_models/` | ~31.7 GB | — | Optional (fast Colab / 40GB) |
| **UNET (Full BF16)** | `minimax_h3_ref2va_bf16.safetensors` | `models/diffusion_models/` | ~66.3 GB | — | Default (80GB / 96GB) |
| **Text / Vision Encoder** | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `models/text_encoders/` | ~14.6 GB | Required | Required |
| **Video VAE (INT8)** | `minimax_h3_video_vae_int8_convrot.safetensors` | `models/vae/` | ~2.81 GB | Required | — |
| **Video VAE (FP16)** | `minimax_h3_video_vae_fp16.safetensors` | `models/vae/` | ~5.21 GB | — | Required |
| **Audio VAE (FP32)** | `minimax_h3_audio_vae_fp32.safetensors` | `models/vae/` | ~0.56 GB | Required | Required |
| **Turbo 8-Step LoRA** | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | `models/loras/` | ~1.82 GB | Required | Recommended (Stage 1 Draft) |

> **Total download size by preset:** `12gb` ≈ **~39.3 GB** · `flagship-int8` ≈ **~53.9 GB** · `flagship-bf16` ≈ **~88.5 GB**.

---

## Two-Stage Draft-to-Master Workflow (Flagship Edition)

Validate your prompt and reference setup cheaply before spending 24-step compute on 10-second `1344×768` renders:

1. **Stage 1 — Fast Prompt & Reference Check (8 Steps):** Set **Node 5 (`LoraLoader`)** `strength_model = 1.0` and **Node 12 (`KSampler`)** `steps = 8`, `cfg = 1.0`. Run 2–3 quick drafts to verify `<Picture 1>`–`<Picture 6>` bindings, character likeness, prompt pacing, and dialogue length.
2. **Stage 2 — Flagship Master Render (24 Steps):** Once the prompt and reference images work well, switch **Node 5** `strength_model = 0.0` and **Node 12** `steps = 24`, `cfg = 1.0` for the final 10.125-second cinema master.

> **Important Note on Seeds (`randomize` vs `fixed`):**
> - **Seeds do not transfer 1:1 across 8-step Turbo LoRA and 24-step base runs:** Disabling the distilled Turbo LoRA and changing `steps` from `8` to `24` alters the denoising trajectory, so reusing a Stage 1 `seed` will **not** guarantee identical framing, motion, or lip-sync in Stage 2. Expect to roll 1–2 seeds in Stage 2 if needed.
> - **Reproducing a specific clip:** Both workflows default to `control_after_generate = randomize` (the seed box updates to a new random number after each queue). To reproduce or A/B-test under the **same model, LoRA strength, and step count**, retrieve the actual seed used from ComfyUI's Queue History or the saved video metadata, enter it in **Node 12**, and switch `control_after_generate` to `fixed`.

---

## Troubleshooting

<details>
<summary>Common errors and quick fixes</summary>

| Symptom / Error | Likely Cause | Fix |
| :--- | :--- | :--- |
| `MiniMaxH3ReferenceToVideo` or `MiniMaxH3SigmaShift` missing | Outdated ComfyUI core | Update [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (`git pull` + `pip install -r requirements.txt`). Do **not** install third-party custom nodes. |
| `SaveVideo` / `CreateVideo` fails exporting MP4 | Missing Python media backends | Run `pip install -U av imageio-ffmpeg` inside ComfyUI's Python environment. |
| `LoadImage` fails with `ref_02_...` (placeholder file not found) | Unused template slot left connected | Replace active slots starting at Node 7 (`<Picture 1>`) and **Mute (`Ctrl+M`)** or disconnect every unused `LoadImage` node. |
| `Value not in list: unet_name: minimax_h3_ref2va_bf16.safetensors` | Downloaded `flagship-int8` manually without syncing Node 1 | Change Node 1 (`UNETLoader`) to `minimax_h3_ref2va_int8_convrot.safetensors` (Colab Notebook Cell 3 does this automatically). |
| CUDA Out of Memory (OOM) on 12GB GPU | Wrong weights/settings, `< 32 GB RAM`, or too many concurrent slots | Confirm `pruned_int8_convrot` + `weight_dtype=fp8_e4m3fn` + INT8 Video VAE + `ref_image_size="match"` + `length <= 97`; verify `>= 32 GB` system RAM; start with 1–3 reference slots, flush VRAM between runs, or launch with `--lowvram`. |
| Bad/noisy output at 8 steps, or errors with `CFG > 1.0` | Turbo LoRA disabled at 8 steps, or plain `CLIPTextEncode` wired to `negative` | Use **Node 5 `strength_model = 1.0`** for 8-step runs (`0.0` for 24-step master). If raising `cfg > 1.0`, never wire plain `CLIPTextEncode` to `KSampler.negative` — duplicate `MiniMaxH3ReferenceToVideo` instead. |

</details>

---

## Pipeline Architecture

<details>
<summary>Show native ComfyUI node topology diagram</summary>

```mermaid
flowchart LR
    subgraph G1["① Model Loaders"]
        UNET["UNETLoader<br/>MiniMax H3 Ref2VA"] --> LORA["LoraLoader<br/>Turbo 8-Step Switch"]
        CLIP["CLIPLoader<br/>Qwen3-VL 32B NVFP4"] --> LORA
        LORA --> SHIFT["MiniMaxH3SigmaShift<br/>Video / Audio Shift"]
        VVAE["VAELoader<br/>Video VAE"]
        AVAE["VAELoader<br/>Audio VAE FP32"]
    end

    subgraph G2["② 6-Slot Reference Images"]
        R1["LoadImage 1 → &lt;Picture 1&gt;"]
        R2["LoadImage 2 → &lt;Picture 2&gt;"]
        R3["LoadImage 3 → &lt;Picture 3&gt;"]
        R4["LoadImage 4 → &lt;Picture 4&gt;"]
        R5["LoadImage 5 → &lt;Picture 5&gt;"]
        R6["LoadImage 6 → &lt;Picture 6&gt;"]
    end

    subgraph G3["③ Conditioning"]
        R2V["MiniMaxH3ReferenceToVideo<br/>Prompt + 6 Refs + AV Latent"]
        ZERO["ConditioningZeroOut<br/>CFG=1.0 Fast Path"]
        R2V --> ZERO
    end

    subgraph G4["④ Sampling & AV Split"]
        KS["KSampler<br/>res_multistep / simple"]
        SEP["LTXVSeparateAVLatent"]
        KS --> SEP
    end

    subgraph G5["⑤ Decode & Save"]
        VD["VAEDecode"]
        AD["VAEDecodeAudio"]
        CV["CreateVideo (24fps)"]
        SV["SaveVideo (MP4)"]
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

## Companion Agent Skill

Install [`skills/minimax-h3-comfyui/`](./skills/minimax-h3-comfyui/SKILL.md) into your coding agent (Antigravity, Claude Code, Codex) to automate preset selection, `<Picture 1>`–`<Picture 6>` prompt validation, non-destructive UI/API workflow generation, ComfyUI API runs with VRAM sampling, and `ffprobe` audio-video verification (zero `pip` dependencies):

```bash
npx skills add simonzhang-film/minimax-h3-comfyui-workflows
```

Or copy [`skills/minimax-h3-comfyui/`](./skills/minimax-h3-comfyui/) directly into your agent's skills directory (for example `.agents/skills/`, `.claude/skills/`, or `~/.gemini/config/skills/`).

---

## Documentation & Guides

- **[6-Slot Multi-Reference Prompting Guide (EN)](./docs/prompt_guide.md)** | **[中文版](./docs/prompt_guide_zh.md)** — `<Picture 1>`–`<Picture 6>` mapping, 6-module cinema prompt template, `17k+5` frame-count specs, stereo audio/dialogue tips, and CFG caveats.
- **[Google Colab G4 / A100 Guide (EN)](./docs/colab_guide.md)** | **[中文版](./docs/colab_guide_zh.md)** — GPU/VRAM matrix, `--highvram` thresholds, and CLI automation.
- **[Model Downloader Scripts](./scripts/)** — Cross-platform Bash (`download_models.sh`) & PowerShell (`download_models.ps1`) downloaders with `--preset 12gb | flagship-int8 | flagship-bf16 | all`.
- **[Companion Agent Skill](#companion-agent-skill)** — Open-standard skill with zero-dependency Python helpers.

---

## Repository Structure

```text
minimax-h3-comfyui-workflows/
├── workflows/
│   ├── minimax_h3_r2v_rtx3060_12gb_multiref.json   # 12GB consumer GPU (720p, length=97 -> 107f / 4.46s, 8-step Turbo)
│   └── minimax_h3_r2v_a100_g4_flagship.json        # High-VRAM flagship (1344x768, 243f / 10.125s, 24/8-step)
├── skills/
│   └── minimax-h3-comfyui/                         # Open Agent Skill (SKILL.md + references + stdlib scripts)
├── benchmarks/
│   └── rtx3060-1ref/                               # Verified RTX 3060 12GB single-reference benchmark & clip
├── scripts/
│   ├── download_models.sh                          # Linux / WSL / Colab weight downloader
│   └── download_models.ps1                         # Windows PowerShell weight downloader
├── notebooks/
│   └── MiniMax_H3_ComfyUI_Colab_Flagship.ipynb     # One-click Colab G4 / A100 launcher
├── docs/
│   ├── colab_guide.md                              # Colab deployment guide (EN)
│   ├── colab_guide_zh.md                           # Colab deployment guide (ZH)
│   ├── prompt_guide.md                             # 6-slot multi-ref prompting guide (EN)
│   └── prompt_guide_zh.md                          # 6-slot multi-ref prompting guide (ZH)
├── README.md
├── README_ZH.md
└── LICENSE
```

---

## License

Released under the [MIT License](./LICENSE). Model weights are subject to the upstream licenses of **MiniMax H3** and **Comfy-Org/MiniMax-H3**.
