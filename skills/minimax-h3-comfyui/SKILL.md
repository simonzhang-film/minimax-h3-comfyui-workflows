---
name: minimax-h3-comfyui
description: >-
  End-to-end companion skill for running MiniMax H3 Reference-to-Video & Audio (Ref2VA)
  6-slot multi-reference workflows in native ComfyUI (zero custom nodes). Use this skill
  whenever the user asks to choose between the RTX 3060 12GB consumer preset and the
  A100 40GB/80GB or Colab G4 96GB flagship preset, download Comfy-Org/MiniMax-H3 weights,
  write or validate 1–6 slot <Picture 1>–<Picture 6> prompts, build non-destructive UI or
  API workflow JSON copies, run or troubleshoot MiniMax H3 via the ComfyUI API (OOM,
  CFG>1 negative prompts, Turbo 8-step vs 24-step seeds, 17k+5 frame count alignment), or
  run reproducible VRAM/runtime benchmarks and ffprobe audio-video verification. Do not use
  for non-MiniMax H3 video models or custom-node ComfyUI stacks.
---

# MiniMax H3 Ref2VA · ComfyUI Companion Skill

Guide users through hardware/preset selection, safe model setup, 6-slot multi-reference prompting, non-destructive workflow patching, ComfyUI API execution, and reproducible `ffprobe` / VRAM verification for **MiniMax H3 Ref2VA** in **100% native ComfyUI** (zero custom nodes).

Reply in the user's language (English or Simplified Chinese). Keep generated video prompts in the language the user requests.

---

## Core Guardrails

Follow these rules because breaking them causes silent data loss, broken graphs, or misleading benchmarks:

1. **Zero custom nodes**: Both workflows rely exclusively on native ComfyUI core nodes (`MiniMaxH3ReferenceToVideo`, `MiniMaxH3SigmaShift`, `LTXVSeparateAVLatent`, `CreateVideo`, `SaveVideo`). Never advise installing third-party ComfyUI plugins to fix a missing node; the fix is updating ComfyUI (plus `av` and `imageio-ffmpeg` for MP4 export).
2. **Never overwrite source workflows or user models**: Always write modified UI or API workflows to a new file path. Never delete, move, or overwrite existing model weights in `ComfyUI/models/`.
3. **Never fabricate benchmark metrics or hide failures**: If a run fails or OOMs, preserve the exact raw error and stop — do not quietly lower resolution, frame count, or step count and report success. Always state whether weights were cold-loaded or warm-resident, how many reference slots were actually connected (e.g., 1 slot vs 6 slots), and the VRAM sampling interval.
4. **Never leak local secrets or private paths**: Keep generated workflows, benchmark tables, and prompts free of personal usernames, private project names, or host-specific paths when preparing shareable artifacts.

---

## Progressive Disclosure & Routing

Load only the reference file needed for the current subtask before acting:

| User Goal / Signal | Read Reference | Use Bundled Script |
| :--- | :--- | :--- |
| Choose hardware preset, download weights, Colab setup, or debug OOM/missing nodes | [references/hardware-and-models.md](./references/hardware-and-models.md) | Repo `scripts/download_models.sh` or `.ps1` |
| Write, review, or fix `<Picture 1>`–`<Picture 6>` prompts, dialogue, audio, CFG, or seeds | [references/prompting-and-slots.md](./references/prompting-and-slots.md) | [scripts/validate_prompt.py](./scripts/validate_prompt.py) |
| Build a 1–6 slot UI copy or ComfyUI API JSON, switch INT8/BF16 or 8/24 steps | [references/workflow-and-benchmark.md](./references/workflow-and-benchmark.md) | [scripts/build_workflow.py](./scripts/build_workflow.py) |
| Preflight ComfyUI, upload refs, submit API job, sample VRAM, or diagnose runtime errors | [references/workflow-and-benchmark.md](./references/workflow-and-benchmark.md) | [scripts/run_comfyui.py](./scripts/run_comfyui.py) |
| Verify MP4 resolution, `17k+5` frame count, stereo audio, SHA-256, or format README table | [references/workflow-and-benchmark.md](./references/workflow-and-benchmark.md) | [scripts/verify_output.py](./scripts/verify_output.py) |

All bundled scripts use **Python 3 standard library only** (zero `pip` dependencies).

---

## Workflow 1: Hardware Selection & Safe Model Setup

Read [references/hardware-and-models.md](./references/hardware-and-models.md) for the complete weight table and troubleshooting matrix.

### Preset Decision Quick View

| Hardware | Preset | Workflow JSON | Resolution / `length` / Mode |
| :--- | :--- | :--- | :--- |
| **12–16 GB local GPU** (e.g. RTX 3060 12GB) | `12gb` (~39.3 GB) | `workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json` | `1280×720`, `length=97` (or `65`), `match`, 8-step Turbo (`1.0`) |
| **A100 40GB / fast Colab G4** | `flagship-int8` (~53.9 GB) | `workflows/minimax_h3_r2v_a100_g4_flagship.json` *(Node 1 -> `int8_convrot`)* | `1344×768`, `length=243`, `max`, 8-step draft / 24-step master |
| **A100 80GB / Colab G4 96GB / H100** | `flagship-bf16` (~88.5 GB) | `workflows/minimax_h3_r2v_a100_g4_flagship.json` *(default BF16)* | `1344×768`, `length=243`, `max`, 8-step draft / 24-step master |

Key setup rules:
- Use the repository's isolated-staging downloaders (`scripts/download_models.sh` on Linux/macOS/Colab or `scripts/download_models.ps1` on Windows); they skip existing files and never wipe pre-existing directories.
- On Colab, pass `--highvram` **only** when GPU VRAM is `>= 75,000 MiB` (A100 80GB / G4 96GB). Do **not** pass `--highvram` on A100 40GB.
- When using `flagship-int8` outside the Colab Notebook (which auto-syncs Cell 3), update Node 1 (`UNETLoader`) from `minimax_h3_ref2va_bf16.safetensors` to `minimax_h3_ref2va_int8_convrot.safetensors`.

---

## Workflow 2: 6-Slot Multi-Reference Prompting & Validation

Read [references/prompting-and-slots.md](./references/prompting-and-slots.md) before drafting complex multi-reference prompts.

1. **Map active reference slots contiguously from `<Picture 1>` upward** (Node 7 → `<Picture 1>`, Node 8 → `<Picture 2>`, Node 9 → `<Picture 3>`, Node 31 → `<Picture 4>`, Node 32 → `<Picture 5>`, Node 33 → `<Picture 6>`). Never leave gaps (e.g., connecting slots 1 and 3 without slot 2).
2. **Assess reference coverage first**: Explicitly check what each user-supplied image actually provides (character identity, prop, environment, lighting) and what it does not cover. Add exclusion rules (*"provide identity only; ignore original background"*) whenever using character sheets or studio cutouts.
3. **Draft with the 6-module cinema structure**:
   1. Subject & `<Picture N>` bindings
   2. Shot blocking & timeline action (with exact quoted dialogue + voice tone/language if needed)
   3. Camera movement & optics (lens, path, DOF, 180° shutter cadence)
   4. Lighting, color & texture
   5. Native stereo audio & dialogue sync (keep diegetic soundscape distinct from non-diegetic music)
   6. Retention & exclusion rules
4. **Validate deterministically** before generating:
   ```bash
   python3 skills/minimax-h3-comfyui/scripts/validate_prompt.py \
     --prompt-file prompt.txt \
     --active-slots 3 \
     --preset 12gb \
     --length 97
   ```
   Or validate an existing workflow JSON directly:
   ```bash
   python3 skills/minimax-h3-comfyui/scripts/validate_prompt.py \
     --workflow path/to/workflow_copy.json
   ```

---

## Workflow 3: Non-Destructive Workflow Patching & API Execution

Read [references/workflow-and-benchmark.md](./references/workflow-and-benchmark.md) for the exact Node ID map and API payload format.

### Build a Safe Test Copy (UI JSON and/or API JSON)

Use `scripts/build_workflow.py` so unused `LoadImage` slots are muted (`mode=2`) and unlinked cleanly in UI JSON, and omitted cleanly in API JSON. The script refuses to overwrite its `--base-workflow` input.

```bash
# Example: build a 1-reference 12GB smoke-test copy + API prompt JSON
python3 skills/minimax-h3-comfyui/scripts/build_workflow.py \
  --preset 12gb \
  --base-workflow workflows/minimax_h3_r2v_rtx3060_12gb_multiref.json \
  --ref h3_bench_red_square_720p.png \
  --prompt-file prompt.txt \
  --length 97 \
  --seed 20261219 \
  --seed-control fixed \
  --prefix h3_3060_test_1ref \
  --ui-out /tmp/h3_1ref_ui.json \
  --api-out /tmp/h3_1ref_api.json
```

Need a public synthetic test image for a quick smoke test? Pass `--synthetic-red-square /tmp/red_square_720p.png` (pure stdlib PNG, no Pillow required).

### Preflight & Run Against ComfyUI API

1. **Always preflight first** to confirm ComfyUI version, required native H3 nodes, and cold vs warm VRAM state:
   ```bash
   python3 skills/minimax-h3-comfyui/scripts/run_comfyui.py \
     --server http://127.0.0.1:8188 \
     --preflight-only
   ```
2. **Submit and optionally sample local VRAM** (`--sample-vram-ms 500` records whole-GPU `nvidia-smi` telemetry without installing any dependencies):
   ```bash
   python3 skills/minimax-h3-comfyui/scripts/run_comfyui.py \
     --server http://127.0.0.1:8188 \
     --api-prompt /tmp/h3_1ref_api.json \
     --upload-ref /tmp/red_square_720p.png \
     --sample-vram-ms 500 \
     --download-output \
     --out-dir /tmp/h3_run_01
   ```
3. On error or OOM, inspect `run_summary.json` and ComfyUI's server log, then route to the troubleshooting table in [references/hardware-and-models.md](./references/hardware-and-models.md).

---

## Workflow 4: Reproducible Benchmarking & Media Verification

Verify every generated MP4 with `ffprobe` and `ffmpeg` (`volumedetect`) rather than trusting requested UI settings:

```bash
python3 skills/minimax-h3-comfyui/scripts/verify_output.py \
  --video /tmp/h3_run_01/h3_3060_test_1ref_00001_.mp4 \
  --expected-length 97 \
  --ref-image /tmp/red_square_720p.png \
  --run-summary /tmp/h3_run_01/run_summary.json \
  --markdown --lang bilingual
```

What this checks automatically:
- Exact video resolution, fps, codec, `pix_fmt`, exact `nb_frames`, and actual duration in seconds.
- **H3 `17k + 5` frame-grid alignment**: Explains why an input like `length=97` produces `107` frames (`4.458 s` @ 24 fps) on native H3 nodes rather than treating it as a bug or reporting `97` frames inaccurately.
- **Stereo audio check**: Confirms an audio stream exists, reports codec/sample rate/channels, and checks `mean_volume` / `max_volume` so silent audio tracks are caught.
- **Provenance check**: Computes SHA-256 of the reference PNG and output MP4 and verifies embedded ComfyUI prompt metadata.

---

## Critical Gotchas (Why They Matter)

- **`CFG = 1.0` + `ConditioningZeroOut`**: Both workflows keep `cfg = 1.0` to halve inference time. If you raise `cfg > 1.0` for negative prompting, **never** wire a plain `CLIPTextEncode` node into `KSampler.negative` — duplicate `MiniMaxH3ReferenceToVideo` with the negative prompt instead.
- **Seeds do not transfer 1:1 from 8-step Turbo to 24-step Master**: Switching Node 5 (`LoraLoader`) from `1.0` to `0.0` and Node 12 (`KSampler`) from `8` to `24` changes the denoising trajectory. Use Stage 1 (8-step) to validate `<Picture N>` bindings, blocking, and dialogue timing; expect to roll 1–2 seeds in Stage 2 (24-step).
- **Reproducing an exact clip**: Both shipped workflows default to `control_after_generate = randomize`. To reproduce a run under the **same model, LoRA strength, and step count**, read the actual seed from ComfyUI History or MP4 metadata, enter it in Node 12, and set `control_after_generate = fixed`.
- **Dialogue pacing**: Fit <= 6–8 English words (or ~14–18 Chinese characters) in a `97`-length (~4.0–4.5 s) clip; reserve multi-sentence dialogue for `243`-length (~10.1 s) flagship shots.
