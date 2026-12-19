# Google Colab Deployment Guide (G4 96GB / A100 80GB / A100 40GB)

> **Recommended One-Click Option**: Open [`notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb`](../notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb) directly in Google Colab:
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simonzhang-film/minimax-h3-comfyui-workflows/blob/main/notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb)

This guide covers running the **MiniMax H3 Ref2VA Flagship Workflow** (`1344×768`, `243 frames / 10.12s @ 24fps`, `ref_image_size="max"`, FP16 Video VAE) on Google Colab high-VRAM GPUs.

---

## 1. GPU Selection & VRAM Strategy

| Metric | Colab G4 (RTX PRO 6000, 96 GB) | A100 80GB | A100 40GB |
| :--- | :--- | :--- | :--- |
| **VRAM** | **96 GB** | 80 GB | 40 GB |
| **ComfyUI Launch Flag** | **`--highvram`** (all weights resident, zero swap) | **`--highvram`** | **Default** (do NOT pass `--highvram`) |
| **243f / 1344×768 / `max` Ref** | Smooth, zero CPU offload stalls | Smooth | Works with dynamic CPU-GPU offload |
| **Full BF16 UNET (`~66.3 GB`)** | Supported | Supported | Use `int8_convrot` (`~31.7 GB`) instead |
| **Typical Colab Cost** | ~6.4 – 10.0 CU/hr | ~7.5 CU/hr | ~5.2 – 5.4 CU/hr |

### Choosing Between `flagship-bf16` and `flagship-int8` on Colab

- **Fastest Startup & Best CU Efficiency (`flagship-int8`, ~53 GB download)**:
  - Uses unpruned `minimax_h3_ref2va_int8_convrot.safetensors` (~31.7 GB) + FP16 Video VAE + Qwen3-VL NVFP4 + Audio VAE + Turbo LoRA.
  - Downloads roughly twice as fast as BF16, saving Colab Compute Units during setup. Swap Node 1 (`UNETLoader`) in the flagship JSON to `minimax_h3_ref2va_int8_convrot.safetensors`.
- **Maximum Precision (`flagship-bf16`, ~88 GB download — workflow default)**:
  - Uses full `minimax_h3_ref2va_bf16.safetensors` (~66.3 GB) for A100 80GB / G4 96GB when disk space (`>= 150 GB` free in `/content`) and setup time allow.

---

## 2. Two-Stage CU-Saving Workflow (Highly Recommended)

Generating 243 frames at `1344×768` with 24 steps is compute-intensive. Always use the built-in dual-mode switch in `minimax_h3_r2v_a100_g4_flagship.json`:

1. **Stage 1 — Fast Seed Hunting (8-Step Turbo)**
   - Set **Node 5 (`LoraLoader`)**: `strength_model = 1.0`, `strength_clip = 0.0`
   - Set **Node 12 (`KSampler`)**: `steps = 8`, `cfg = 1.0`
   - Test 2–3 seeds rapidly to lock in character consistency, camera motion, blocking, and lip-sync timing.
2. **Stage 2 — Flagship Master Render (24-Step Full Quality)**
   - Fix `control_after_generate = fixed` on your winning seed in **Node 12**.
   - Set **Node 5 (`LoraLoader`)**: `strength_model = 0.0`, `strength_clip = 0.0`
   - Set **Node 12 (`KSampler`)**: `steps = 24`, `cfg = 1.0`
   - Render the final 10.1-second cinema master.

---

## 3. Manual / Headless Colab Terminal Setup

If you prefer running via Colab terminal or a CLI wrapper instead of the notebook:

### Step 1: Install Native ComfyUI (Zero Custom Nodes)

```bash
cd /content
git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git
cd /content/ComfyUI
pip install -q -r requirements.txt
pip install -q "huggingface_hub[cli,hf_transfer]" av imageio-ffmpeg
```

### Step 2: Clone This Repo & Download Models

```bash
cd /content
git clone --depth 1 https://github.com/simonzhang-film/minimax-h3-comfyui-workflows.git

# Recommended balanced flagship preset (~53 GB):
bash /content/minimax-h3-comfyui-workflows/scripts/download_models.sh \
  --preset flagship-int8 \
  --comfyui-dir /content/ComfyUI \
  --fast

# Or full BF16 preset (~88 GB, A100 80GB / G4 96GB only):
# bash /content/minimax-h3-comfyui-workflows/scripts/download_models.sh \
#   --preset flagship-bf16 \
#   --comfyui-dir /content/ComfyUI \
#   --fast
```

### Step 3: Pre-load Workflows into ComfyUI

```bash
mkdir -p /content/ComfyUI/user/default/workflows
cp /content/minimax-h3-comfyui-workflows/workflows/*.json /content/ComfyUI/user/default/workflows/
```

### Step 4: Auto-VRAM Launch

```python
import subprocess, time, urllib.request

vram_mb = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
).decode().strip().splitlines()[0])

cmd = ["python", "/content/ComfyUI/main.py", "--listen", "127.0.0.1", "--port", "8188"]
if vram_mb >= 75000:
    cmd.append("--highvram")
    print(f"[INFO] Detected {vram_mb} MB VRAM -> enabling --highvram")
else:
    print(f"[INFO] Detected {vram_mb} MB VRAM -> using dynamic VRAM management")

log = open("/content/comfyui.log", "w")
subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)

for _ in range(30):
    try:
        urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2)
        print("[OK] ComfyUI is ready at http://127.0.0.1:8188")
        break
    except Exception:
        time.sleep(2)
```

### Step 5: Export Outputs & Stop Runtime

Always download `/content/ComfyUI/output/*.mp4` and **immediately disconnect/delete the Colab runtime** when finished so Compute Units stop billing.
