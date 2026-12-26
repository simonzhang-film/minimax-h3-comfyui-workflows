# Hardware Selection, Model Weights & Troubleshooting

Complete setup reference for **MiniMax H3 Ref2VA** in native ComfyUI (`Comfy-Org/MiniMax-H3`).

---

## 1. Hardware & Preset Matrix

| Target Hardware | Recommended Preset | Workflow File | UNET & Video VAE | Launch Flags | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RTX 3060 12GB / 12–16 GB local GPU** | `12gb` (~39.3 GB) | `workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json` | Pruned INT8 (`fp8_e4m3fn`) + INT8 Video VAE | Default *(or `--lowvram` if background apps use VRAM)* | Verified single-ref 720p/8-step cold run: `10m 45s`, `11,619 / 12,288 MiB` peak, no OOM. Recommend `>= 32 GB` system RAM, `ref_image_size="match"`, and `length <= 97`. |
| **24 GB consumer GPU (3090 / 4090)** | `12gb` or `flagship-int8` | 12GB edition for fast 720p; Flagship w/ INT8 for shorter clips | Pruned INT8 or Unpruned INT8 + FP16 Video VAE | Default (dynamic offload) | Avoid `243` frames + `max` + BF16 on 24 GB; test `length=97` or `161` first. |
| **A100 40GB (Colab / Cloud)** | `flagship-int8` (~53.9 GB) | `workflows/minimax_h3_r2v_a100_g4_flagship.json` *(Node 1 -> `int8_convrot`)* | Unpruned INT8 (`default`) + FP16 Video VAE | **Default — do NOT pass `--highvram`** | Dynamic CPU-GPU offload handles `1344×768` / `243f` / `max`. |
| **A100 80GB / Colab G4 96GB / H100** | `flagship-int8` (~53.9 GB, fastest startup) or `flagship-bf16` (~88.5 GB, max precision) | `workflows/minimax_h3_r2v_a100_g4_flagship.json` | Unpruned INT8 or Full BF16 + FP16 Video VAE | **`--highvram`** *(safe when VRAM `>= 75,000 MiB`)* | Run-verified by author on Google Colab G4 (96GB) *(no timed/VRAM log archived)*. Full BF16 needs `>= 150 GB` free disk in `/content` during download/staging. |

---

## 2. Official Model Manifest (`Comfy-Org/MiniMax-H3`)

Source: `https://huggingface.co/Comfy-Org/MiniMax-H3`

| Component | Exact Filename | ComfyUI Subdirectory | Approx. Size | `12gb` | `flagship-int8` | `flagship-bf16` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **UNET (12GB Pruned INT8)** | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | `models/diffusion_models/` | ~19.5 GB | Yes | — | — |
| **UNET (Unpruned INT8)** | `minimax_h3_ref2va_int8_convrot.safetensors` | `models/diffusion_models/` | ~31.7 GB | — | Yes | — |
| **UNET (Full BF16)** | `minimax_h3_ref2va_bf16.safetensors` | `models/diffusion_models/` | ~66.3 GB | — | — | Yes |
| **Text / Vision Encoder** | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `models/text_encoders/` | ~14.6 GB | Yes | Yes | Yes |
| **Video VAE (INT8)** | `minimax_h3_video_vae_int8_convrot.safetensors` | `models/vae/` | ~2.81 GB | Yes | — | — |
| **Video VAE (FP16)** | `minimax_h3_video_vae_fp16.safetensors` | `models/vae/` | ~5.21 GB | — | Yes | Yes |
| **Audio VAE (FP32)** | `minimax_h3_audio_vae_fp32.safetensors` | `models/vae/` | ~0.56 GB | Yes | Yes | Yes |
| **Turbo 8-Step LoRA** | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | `models/loras/` | ~1.82 GB | Yes | Yes | Yes |

### Safe Download Commands

Both repository download scripts isolate each file in a temporary `.h3-download.*` staging directory, fall back automatically between `split_files/<subdir>/<file>` and `<subdir>/<file>`, skip files that already exist, and clean only their own staging folder on exit or interrupt.

**Linux / macOS / Colab:**
```bash
pip install -U "huggingface_hub[cli,hf_transfer]"
bash ./scripts/download_models.sh --preset 12gb --comfyui-dir /path/to/ComfyUI --fast
```

**Windows (PowerShell 5.1+):**
```powershell
pip install -U "huggingface_hub[cli,hf_transfer]"
.\scripts\download_models.ps1 -Preset 12gb -ComfyUIDir "C:\ComfyUI" -Fast
```

Valid presets: `12gb`, `flagship-int8`, `flagship-bf16`, `all`.

---

## 3. Colab Specifics

1. **Notebook default auto-sync**: In `notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb`, Cell 3 defaults to `flagship-int8` and automatically updates the pre-loaded flagship workflow's Node 1 (`UNETLoader`) to `minimax_h3_ref2va_int8_convrot.safetensors`. If you switch Cell 3 to `flagship-bf16`, it syncs Node 1 back to `minimax_h3_ref2va_bf16.safetensors`.
2. **Manual CLI sync**: If you copy `workflows/minimax_h3_r2v_a100_g4_flagship.json` manually after downloading `flagship-int8`, use `scripts/build_workflow.py --preset flagship-int8` (or update Node 1's `unet_name` widget) so ComfyUI does not fail looking for `bf16`.
3. **VRAM auto-flag rule**:
   - `VRAM >= 75,000 MiB` → pass `--highvram`
   - `VRAM < 75,000 MiB` (e.g. A100 40GB) → omit `--highvram` so ComfyUI manages dynamic offload safely.
4. **Stop billing**: Download outputs from `/content/ComfyUI/output/*.mp4` and disconnect/delete the runtime immediately after rendering.

---

## 4. Troubleshooting Matrix

| Symptom / Error | Likely Cause | Fix |
| :--- | :--- | :--- |
| `MiniMaxH3ReferenceToVideo` or `MiniMaxH3SigmaShift` not found | Outdated ComfyUI build | Update ComfyUI core (`git pull` + `pip install -r requirements.txt`). Do **not** install third-party custom nodes. |
| `SaveVideo` / `CreateVideo` fails on MP4 muxing | Missing Python video encoding backends | Install `av` and `imageio-ffmpeg` in ComfyUI's Python environment (`pip install av imageio-ffmpeg`). |
| `Value not in list: unet_name: minimax_h3_ref2va_bf16.safetensors` | Downloaded `flagship-int8` weights but loaded raw BF16 flagship JSON | Switch Node 1 (`UNETLoader`) to `minimax_h3_ref2va_int8_convrot.safetensors`, or regenerate a copy with `build_workflow.py --preset flagship-int8`. |
| CUDA Out of Memory (OOM) on 12 GB GPU | Wrong UNET/VAE, `ref_image_size="max"`, `length > 97`, too many active slots at once, or VRAM fragmentation | Verify `pruned_int8_convrot` + `fp8_e4m3fn` + `video_vae_int8_convrot` + `ref_image_size="match"` + `1280×720` + `length <= 97`. Close GPU-heavy apps, start with 1–3 active slots, allow VRAM flush between runs, or launch ComfyUI with `--lowvram`. |
| Very slow / black / noisy output at 8 steps | Turbo LoRA disabled (`strength_model = 0.0`) while `steps = 8` | For 8-step runs, set Node 5 (`LoraLoader`) `strength_model = 1.0`, `strength_clip = 0.0`. For 24-step master runs, set `strength_model = 0.0`. |
| Severe color banding in dark scenes (flagship) | Using INT8 Video VAE instead of FP16 Video VAE | Confirm Node 3 (`VAELoader`) uses `minimax_h3_video_vae_fp16.safetensors` on high-VRAM flagship runs. |
| `LoadImage` error on unused slots | Unused slot nodes left connected to Node 10 with placeholder filenames | Disconnect unused slots from Node 10 and mute (`mode=2`) them in UI JSON, or generate a clean subset workflow using `scripts/build_workflow.py`. |
| Non-ASCII Windows paths fail over SSH / shell | Locale/codepage mangling in shell arguments | Pass UTF-8 Python scripts via stdin or avoid non-ASCII characters in temporary CLI paths. |
