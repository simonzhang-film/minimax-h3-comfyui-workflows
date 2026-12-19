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

- **Fastest Startup & Best CU Efficiency (`flagship-int8`, ~53 GB download — Colab Notebook default)**:
  - Uses unpruned `minimax_h3_ref2va_int8_convrot.safetensors` (~31.7 GB) + FP16 Video VAE + Qwen3-VL NVFP4 + Audio VAE + Turbo LoRA.
  - Downloads roughly twice as fast as BF16 and works on A100 40GB, A100 80GB, and G4 96GB. **In the Colab Notebook, Cell 3 automatically updates the pre-loaded `minimax_h3_r2v_a100_g4_flagship.json` Node 1 (`UNETLoader`) to `minimax_h3_ref2va_int8_convrot.safetensors`** so it runs immediately without manual edits. (If deploying manually via Section 3 CLI below, update Node 1 as shown in Step 3.)
- **Maximum Precision (`flagship-bf16`, ~88 GB download — raw JSON workflow default)**:
  - Uses full `minimax_h3_ref2va_bf16.safetensors` (~66.3 GB) for A100 80GB / G4 96GB when disk space (`>= 150 GB` free in `/content`) and setup time allow. Select `flagship-bf16` in Cell 3 of the Notebook to download and sync Node 1 to BF16.

---

## 2. Two-Stage CU-Saving Workflow (Prompt Check → Master Render)

Generating 243 frames at `1344×768` with 24 steps is compute-intensive. Use the built-in dual-mode switch in `minimax_h3_r2v_a100_g4_flagship.json` to iterate on your prompt and references cheaply first:

1. **Stage 1 — Fast Prompt & Reference Validation (8-Step Turbo)**
   - Set **Node 5 (`LoraLoader`)**: `strength_model = 1.0`, `strength_clip = 0.0`
   - Set **Node 12 (`KSampler`)**: `steps = 8`, `cfg = 1.0`
   - Run 2–3 quick drafts to verify `<Picture 1>`–`<Picture 6>` bindings, character consistency, blocking, and dialogue pacing before paying 24-step compute cost.
2. **Stage 2 — Flagship Master Render (24-Step Full Quality)**
   - Once the prompt and reference images are dialed in, set **Node 5 (`LoraLoader`)**: `strength_model = 0.0`, `strength_clip = 0.0`.
   - Set **Node 12 (`KSampler`)**: `steps = 24`, `cfg = 1.0`.
   - Render the final 10.1-second cinema master.

> **Seed Behavior Caveats (`randomize` vs `fixed`):**
> - **Do not expect an identical shot when carrying a seed from Stage 1 to Stage 2:** Turning off the 8-step Turbo LoRA and switching from `8` to `24` steps changes the denoising trajectory. Reusing the same `seed` will usually change composition, timing, or motion — treat Stage 1 as prompt/reference validation and roll 1–2 seeds in Stage 2 if needed.
> - **Locking a seed within the same mode:** Node 12 defaults to `control_after_generate = randomize` (the displayed number advances to a fresh random value after each queue). To reproduce a previous output or A/B-test minor edits under the **exact same model, LoRA strength, and steps**, copy the actual seed from ComfyUI's Queue History or the saved MP4 metadata back into Node 12 and set `control_after_generate = fixed`.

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

# If you downloaded --preset flagship-int8 in Step 2, sync Node 1 (UNETLoader) in the copied flagship JSON
# (skip this block if you downloaded --preset flagship-bf16):
python3 -c 'import json; p="/content/ComfyUI/user/default/workflows/minimax_h3_r2v_a100_g4_flagship.json"; d=json.load(open(p)); [n["widgets_values"].__setitem__(0,"minimax_h3_ref2va_int8_convrot.safetensors") for n in d["nodes"] if n.get("id")==1 and n.get("type")=="UNETLoader"]; json.dump(d,open(p,"w"),ensure_ascii=False,indent=2)'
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
