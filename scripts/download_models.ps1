<#
.SYNOPSIS
    MiniMax H3 Ref2VA Model Downloader for ComfyUI (Windows PowerShell)
    Source: https://huggingface.co/Comfy-Org/MiniMax-H3

.EXAMPLE
    .\scripts\download_models.ps1 -Preset 12gb -ComfyUIDir "D:\ComfyUI" -Fast
#>

[CmdletBinding()]
param(
    [ValidateSet("12gb", "flagship-int8", "flagship-bf16", "all")]
    [string]$Preset = "12gb",

    [string]$ComfyUIDir = ".\ComfyUI",

    [string]$Repo = "Comfy-Org/MiniMax-H3",

    [switch]$Fast
)

$ErrorActionPreference = "Stop"

if ($Fast) {
    $env:HF_HUB_ENABLE_HF_TRANSFER = "1"
}

$HfBin = $null
if (Get-Command "hf" -ErrorAction SilentlyContinue) {
    $HfBin = "hf"
} elseif (Get-Command "huggingface-cli" -ErrorAction SilentlyContinue) {
    $HfBin = "huggingface-cli"
} else {
    Write-Error "Neither 'hf' nor 'huggingface-cli' was found. Install with: pip install -U 'huggingface_hub[cli,hf_transfer]'"
    exit 1
}

$ModelsDir = Join-Path $ComfyUIDir "models"
foreach ($sub in @("diffusion_models", "text_encoders", "vae", "loras")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $ModelsDir $sub) | Out-Null
}

function Download-Weight {
    param(
        [string]$Subdir,
        [string]$Filename
    )

    $TargetDir = Join-Path $ModelsDir $Subdir
    $TargetFile = Join-Path $TargetDir $Filename

    if (Test-Path $TargetFile) {
        Write-Host "[SKIP] Already exists: $TargetFile" -ForegroundColor DarkGray
        return
    }

    Write-Host "[DOWN] $Subdir/$Filename <- $Repo" -ForegroundColor Cyan
    & $HfBin download $Repo "split_files/$Subdir/$Filename" --local-dir $TargetDir
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[INFO] Retrying without split_files/ prefix..." -ForegroundColor Yellow
        & $HfBin download $Repo "$Subdir/$Filename" --local-dir $TargetDir
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to download $Subdir/$Filename from $Repo"
        }
    }

    # Flatten nested directories into ComfyUI\models\<Subdir>\
    $Found = Get-ChildItem -Path $TargetDir -Recurse -File -Filter $Filename | Where-Object { $_.FullName -ne (Resolve-Path $TargetDir).Path + "\" + $Filename }
    foreach ($f in $Found) {
        Move-Item -Path $f.FullName -Destination $TargetFile -Force
    }

    foreach ($cleanup in @("split_files", $Subdir)) {
        $CleanupPath = Join-Path $TargetDir $cleanup
        if (Test-Path $CleanupPath) {
            Remove-Item -Path $CleanupPath -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    if (-not (Test-Path $TargetFile)) {
        throw "Download finished but file not found: $TargetFile"
    }
    Write-Host "[OK]   Saved: $TargetFile" -ForegroundColor Green
}

Write-Host "============================================================"
Write-Host " MiniMax H3 Ref2VA Model Downloader (Windows)"
Write-Host " Preset      : $Preset"
Write-Host " ComfyUI Dir : $ComfyUIDir"
Write-Host " HF Repo     : $Repo"
Write-Host "============================================================"

# Shared components across all presets
Download-Weight -Subdir "text_encoders" -Filename "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
Download-Weight -Subdir "vae" -Filename "minimax_h3_audio_vae_fp32.safetensors"
Download-Weight -Subdir "loras" -Filename "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"

switch ($Preset) {
    "12gb" {
        Download-Weight -Subdir "diffusion_models" -Filename "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
        Download-Weight -Subdir "vae" -Filename "minimax_h3_video_vae_int8_convrot.safetensors"
    }
    "flagship-int8" {
        Download-Weight -Subdir "diffusion_models" -Filename "minimax_h3_ref2va_int8_convrot.safetensors"
        Download-Weight -Subdir "vae" -Filename "minimax_h3_video_vae_fp16.safetensors"
    }
    "flagship-bf16" {
        Download-Weight -Subdir "diffusion_models" -Filename "minimax_h3_ref2va_bf16.safetensors"
        Download-Weight -Subdir "vae" -Filename "minimax_h3_video_vae_fp16.safetensors"
    }
    "all" {
        Download-Weight -Subdir "diffusion_models" -Filename "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
        Download-Weight -Subdir "diffusion_models" -Filename "minimax_h3_ref2va_int8_convrot.safetensors"
        Download-Weight -Subdir "diffusion_models" -Filename "minimax_h3_ref2va_bf16.safetensors"
        Download-Weight -Subdir "vae" -Filename "minimax_h3_video_vae_int8_convrot.safetensors"
        Download-Weight -Subdir "vae" -Filename "minimax_h3_video_vae_fp16.safetensors"
    }
}

Write-Host ""
Write-Host "[DONE] All requested MiniMax H3 weights are ready in $ModelsDir" -ForegroundColor Green
