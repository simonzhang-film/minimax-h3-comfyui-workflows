#!/usr/bin/env bash
# MiniMax H3 Ref2VA Model Downloader for ComfyUI (Linux / macOS / Google Colab)
# Source: https://huggingface.co/Comfy-Org/MiniMax-H3

set -euo pipefail

PRESET="12gb"
COMFYUI_DIR="${COMFYUI_DIR:-./ComfyUI}"
HF_REPO="${HF_REPO:-Comfy-Org/MiniMax-H3}"
FAST_TRANSFER=0

usage() {
  cat <<'EOF'
Usage: ./scripts/download_models.sh [OPTIONS]

Options:
  --preset <name>       Model preset to download (default: 12gb)
                          12gb          RTX 3060 12GB (Pruned INT8 UNET + INT8 Video VAE + Qwen3-VL NVFP4 + Audio VAE + Turbo LoRA, ~37 GB)
                          flagship-int8 A100 40GB/80GB & Colab G4 Balanced (Unpruned INT8 UNET + FP16 Video VAE + Qwen3-VL NVFP4 + Audio VAE + Turbo LoRA, ~53 GB)
                          flagship-bf16 A100 80GB & Colab G4 96GB Full Precision (BF16 UNET + FP16 Video VAE + Qwen3-VL NVFP4 + Audio VAE + Turbo LoRA, ~88 GB)
                          all           Download all weights for both workflows
  --comfyui-dir <path>  Path to your ComfyUI root directory (default: ./ComfyUI)
  --repo <hf_repo>      Hugging Face repo ID (default: Comfy-Org/MiniMax-H3)
  --fast                Enable HF_HUB_ENABLE_HF_TRANSFER=1 (requires hf_transfer package)
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)
      PRESET="$2"
      shift 2
      ;;
    --comfyui-dir)
      COMFYUI_DIR="$2"
      shift 2
      ;;
    --repo)
      HF_REPO="$2"
      shift 2
      ;;
    --fast)
      FAST_TRANSFER=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

case "$PRESET" in
  12gb|flagship-int8|flagship-bf16|all) ;;
  *)
    echo "[ERROR] Invalid preset: $PRESET (expected: 12gb | flagship-int8 | flagship-bf16 | all)" >&2
    exit 1
    ;;
esac

if [[ "$FAST_TRANSFER" -eq 1 ]]; then
  export HF_HUB_ENABLE_HF_TRANSFER=1
fi

# Detect available Hugging Face CLI (`hf` for huggingface_hub>=1.0, or `huggingface-cli`)
HF_CMD=()
if command -v hf >/dev/null 2>&1; then
  HF_CMD=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_CMD=(huggingface-cli download)
else
  echo "[ERROR] Neither 'hf' nor 'huggingface-cli' found in PATH." >&2
  echo "Install with: pip install -U 'huggingface_hub[cli,hf_transfer]'" >&2
  exit 1
fi

MODELS_DIR="${COMFYUI_DIR}/models"
mkdir -p \
  "${MODELS_DIR}/diffusion_models" \
  "${MODELS_DIR}/text_encoders" \
  "${MODELS_DIR}/vae" \
  "${MODELS_DIR}/loras"

CURRENT_STAGE=""
cleanup_current_stage() {
  if [[ -n "${CURRENT_STAGE}" ]]; then
    rm -rf -- "${CURRENT_STAGE}"
    CURRENT_STAGE=""
  fi
}
trap cleanup_current_stage EXIT
trap 'cleanup_current_stage; exit 130' INT
trap 'cleanup_current_stage; exit 143' TERM

download_weight() {
  local subdir="$1"
  local filename="$2"
  local target_dir="${MODELS_DIR}/${subdir}"
  local target_file="${target_dir}/${filename}"

  if [[ -f "${target_file}" ]]; then
    echo "[SKIP] Already exists: ${target_file}"
    return 0
  fi

  local stage source
  stage="$(mktemp -d "${target_dir}/.h3-download.XXXXXXXX")"
  CURRENT_STAGE="${stage}"

  echo "[DOWN] ${subdir}/${filename} <- ${HF_REPO}"
  # Comfy-Org repos usually place weights under split_files/<subdir>/<file>; fall back to <subdir>/<file> if needed.
  source="${stage}/split_files/${subdir}/${filename}"
  if ! "${HF_CMD[@]}" "${HF_REPO}" "split_files/${subdir}/${filename}" --local-dir "${stage}"; then
    echo "[INFO] Retrying without split_files/ prefix..."
    source="${stage}/${subdir}/${filename}"
    "${HF_CMD[@]}" "${HF_REPO}" "${subdir}/${filename}" --local-dir "${stage}"
  fi

  if [[ ! -f "${source}" ]]; then
    echo "[ERROR] Downloaded file missing: ${source}" >&2
    exit 1
  fi

  if [[ -f "${target_file}" ]]; then
    echo "[SKIP] Already exists: ${target_file}"
    cleanup_current_stage
    return 0
  fi

  mv -n -- "${source}" "${target_file}"
  if [[ ! -f "${target_file}" ]]; then
    echo "[ERROR] Download finished but target file missing: ${target_file}" >&2
    exit 1
  fi

  cleanup_current_stage
  echo "[OK]   Saved: ${target_file}"
}

echo "============================================================"
echo " MiniMax H3 Ref2VA Model Downloader"
echo " Preset      : ${PRESET}"
echo " ComfyUI Dir : ${COMFYUI_DIR}"
echo " HF Repo     : ${HF_REPO}"
echo "============================================================"

# Shared components across all presets
download_weight "text_encoders" "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
download_weight "vae" "minimax_h3_audio_vae_fp32.safetensors"
download_weight "loras" "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"

# Preset-specific UNET & Video VAE
case "$PRESET" in
  12gb)
    download_weight "diffusion_models" "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    download_weight "vae" "minimax_h3_video_vae_int8_convrot.safetensors"
    ;;
  flagship-int8)
    download_weight "diffusion_models" "minimax_h3_ref2va_int8_convrot.safetensors"
    download_weight "vae" "minimax_h3_video_vae_fp16.safetensors"
    ;;
  flagship-bf16)
    download_weight "diffusion_models" "minimax_h3_ref2va_bf16.safetensors"
    download_weight "vae" "minimax_h3_video_vae_fp16.safetensors"
    ;;
  all)
    download_weight "diffusion_models" "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    download_weight "diffusion_models" "minimax_h3_ref2va_int8_convrot.safetensors"
    download_weight "diffusion_models" "minimax_h3_ref2va_bf16.safetensors"
    download_weight "vae" "minimax_h3_video_vae_int8_convrot.safetensors"
    download_weight "vae" "minimax_h3_video_vae_fp16.safetensors"
    ;;
esac

echo ""
echo "[DONE] All requested MiniMax H3 weights are ready in ${MODELS_DIR}"
ls -lh "${MODELS_DIR}"/*/*.safetensors 2>/dev/null || true
