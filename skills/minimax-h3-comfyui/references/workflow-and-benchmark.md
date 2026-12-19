# Workflow Topology, Patching & Reproducible Benchmark Protocol

Exact ComfyUI node map, non-destructive patching rules, and benchmark/verification standards for `minimax-h3-comfyui-workflows`.

---

## 1. Invariant Node ID Map (Shared by Both Official Workflows)

Both `workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json` and `workflows/minimax_h3_r2v_a100_g4_flagship.json` share identical Node IDs and wiring:

| Node ID | `type` / `class_type` | `widgets_values` Indices (UI JSON) | Key Role |
| :---: | :--- | :--- | :--- |
| `1` | `UNETLoader` | `[0: unet_name, 1: weight_dtype]` | 12GB: `pruned_int8_convrot` + `fp8_e4m3fn`; Flagship: `bf16` or `int8_convrot` + `default` |
| `2` | `CLIPLoader` | `[0: clip_name, 1: "minimax", 2: "default"]` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| `3` | `VAELoader` | `[0: vae_name]` | Video VAE (`int8_convrot` for 12GB, `fp16` for Flagship) |
| `4` | `VAELoader` | `[0: vae_name]` | Audio VAE (`minimax_h3_audio_vae_fp32.safetensors`) |
| `5` | `LoraLoader` | `[0: lora_name, 1: strength_model, 2: strength_clip]` | Turbo 8-step LoRA (`1.0` = 8-step draft; `0.0` = 24-step master; `strength_clip = 0.0`) |
| `6` | `MiniMaxH3SigmaShift` | `[0: shift_video, 1: shift_audio]` | 12GB: `12.0 / 3.0`; Flagship: `11.0 / 3.0` |
| `7, 8, 9, 31, 32, 33` | `LoadImage` | `[0: image_filename, 1: "image"]` | Reference slots `<Picture 1>`–`<Picture 6>` |
| `10` | `MiniMaxH3ReferenceToVideo` | `[0: prompt, 1: width, 2: height, 3: length, 4: ref_image_size]` | Prompt + connected `ref_images.ref_image_0..5` + AV latent creation |
| `11` | `ConditioningZeroOut` | `[]` | Zeroed negative conditioning for `CFG = 1.0` fast path |
| `12` | `KSampler` | `[0: seed, 1: control_after_generate, 2: steps, 3: cfg, 4: sampler_name, 5: scheduler, 6: denoise]` | `res_multistep` / `simple` / `denoise = 1.0` |
| `13` | `LTXVSeparateAVLatent` | `[]` | Splits joint AV latent into video (`out 0`) and audio (`out 1`) |
| `14` | `VAEDecode` | `[]` | Decodes video frames with Node 3 |
| `15` | `VAEDecodeAudio` | `[]` | Decodes stereo audio waveform with Node 4 |
| `16` | `CreateVideo` | `[0: fps, 1: bit_depth, 2: color_space, 3: chroma_subsampling, 4: codec]` | Combines 24 fps video + stereo audio (`fps = 24`) |
| `17` | `SaveVideo` | `[0: filename_prefix, 1: format, 2: codec]` | Exports MP4 (`format = "auto"`, `codec = "auto"`) |
| `20, 21` | `Note` | `[0: markdown_or_text]` | Canvas documentation notes (UI only; omitted from API JSON) |

---

## 2. Clean Subset-Slot Patching Pattern

When running with fewer than 6 reference images (e.g., 1–3 slots):

- **In UI workflow JSON** (`--ui-out` from `scripts/build_workflow.py`):
  - Active `LoadImage` nodes keep `mode = 0`, updated filename in `widgets_values[0]`, and `outputs[0].links = [link_id]`.
  - Unused `LoadImage` nodes are set to `mode = 2` (Muted) with `outputs[0].links = []`.
  - Node 10's corresponding `ref_images.ref_image_<i>` input has `link = null`.
  - Top-level `links` removes the disconnected link IDs.
- **In ComfyUI API prompt JSON** (`--api-out` from `scripts/build_workflow.py`):
  - Only active `LoadImage` nodes are included in the JSON object.
  - Node `"10"`'s `inputs` contains only the active `ref_images.ref_image_<i>` entries.
  - `Note` nodes (`20`, `21`) and UI-only fields (`control_after_generate`, `"image"` upload button widget) are omitted.

---

## 3. Reproducible Benchmark Protocol

Follow the same standard established in `benchmarks/rtx3060-1ref/README.md`:

1. **Non-destructive setup**:
   - Never mutate the official workflow JSON in `workflows/`.
   - Never run download scripts, upgrade packages, or overwrite existing models during a benchmark run.
   - Use a public or synthetic reference image (e.g., `scripts/build_workflow.py --synthetic-red-square` creates a 1280×720 white canvas with a centered 360×360 `#E52521` red square) and fix a known seed (`control_after_generate = "fixed"`).
2. **Preflight & residency check**:
   - Query `GET /system_stats` before queuing. Record ComfyUI version, PyTorch version, Python version, GPU name, total VRAM, and whether models are **cold** (`torch_vram_total == 0`) or **warm-resident**.
3. **Timing & whole-GPU VRAM sampling**:
   - Time end-to-end wall clock from `POST /prompt` submission to final MP4 write completion (`GET /history/<prompt_id>` completion).
   - Sample whole-GPU VRAM via `nvidia-smi` at a stated interval (e.g., `500 ms`): record pre-run idle used MiB and peak sampled MiB, and explicitly caveat that interval sampling can miss sub-interval spikes.
4. **Honest failure handling**:
   - On OOM or execution error, save the raw ComfyUI exception payload and stop. Never downgrade resolution, frame count, or step count and present the run as passing the target spec.
5. **Independent media verification (`scripts/verify_output.py`)**:
   - Run `ffprobe` for exact `width×height`, `fps`, `nb_frames`, `duration`, video codec/profile/`pix_fmt`, and audio codec/sample rate/channels.
   - Run `ffmpeg -af volumedetect` to confirm non-silent audio (`mean_volume` / `max_volume`).
   - Record SHA-256 of the reference PNG and output MP4, and verify embedded ComfyUI metadata when present.
   - Explicitly state how many reference slots were tested (e.g., *"1 slot tested; does not validate 6 concurrent slots or A100 performance"*).

---

## 4. Reference Baseline (Verified RTX 3060 12GB Single-Ref)

For sanity-checking local 12GB runs against the published benchmark in `benchmarks/rtx3060-1ref/README.md`:
- Hardware: NVIDIA GeForce RTX 3060 (12,288 MiB), 32 GB RAM, Windows, ComfyUI `0.46.3`.
- Settings: 1 ref (`<Picture 1>`), `1280×720`, `length=97`, 24 fps, 8 steps, `CFG=1.0`, Turbo LoRA `1.0`, `ref_image_size="match"`, fixed seed `20261219`.
- Observed result: **645.26 s (10m 45.26s)** cold run; idle **798 MiB** → peak **11,619 / 12,288 MiB** (500 ms `nvidia-smi`); actual MP4 **107 frames / 4.458 s** (H3 `17k+5` grid) with non-silent 32 kHz stereo AAC-LC audio; no OOM.
