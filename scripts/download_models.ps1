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

$BaseLocation = (Get-Location -PSProvider FileSystem).ProviderPath
$ModelsDir = [System.IO.Path]::GetFullPath([System.IO.Path]::Combine($BaseLocation, $ComfyUIDir, "models"))
foreach ($sub in @("diffusion_models", "text_encoders", "vae", "loras")) {
    [System.IO.Directory]::CreateDirectory([System.IO.Path]::Combine($ModelsDir, $sub)) | Out-Null
}

function Download-Weight {
    param(
        [string]$Subdir,
        [string]$Filename
    )

    $TargetDir = [System.IO.Path]::Combine($ModelsDir, $Subdir)
    $TargetFile = [System.IO.Path]::Combine($TargetDir, $Filename)

    if (Test-Path -LiteralPath $TargetFile -PathType Leaf) {
        Write-Host "[SKIP] Already exists: $TargetFile" -ForegroundColor DarkGray
        return
    }

    $Stage = [System.IO.Path]::Combine($TargetDir, ".h3-download." + [guid]::NewGuid().ToString("N").Substring(0, 8))
    if (Test-Path -LiteralPath $Stage) {
        throw "Staging directory already exists: $Stage"
    }
    [System.IO.Directory]::CreateDirectory($Stage) | Out-Null

    try {
        Write-Host "[DOWN] $Subdir/$Filename <- $Repo" -ForegroundColor Cyan

        # Temporarily relax ErrorActionPreference around native CLI calls so stderr output in
        # Windows PowerShell 5.1 does not abort before we can inspect $LASTEXITCODE and retry.
        $Relative = "split_files/$Subdir/$Filename"
        $Source = [System.IO.Path]::Combine($Stage, "split_files", $Subdir, $Filename)
        $PrevErrorAction = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $global:LASTEXITCODE = 0
            & $HfBin download $Repo $Relative --local-dir $Stage
            $ExitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $PrevErrorAction
        }

        if ($ExitCode -ne 0) {
            Write-Host "[INFO] Retrying without split_files/ prefix..." -ForegroundColor Yellow
            $Relative = "$Subdir/$Filename"
            $Source = [System.IO.Path]::Combine($Stage, $Subdir, $Filename)
            $PrevErrorAction = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                $global:LASTEXITCODE = 0
                & $HfBin download $Repo $Relative --local-dir $Stage
                $ExitCode = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = $PrevErrorAction
            }
            if ($ExitCode -ne 0) {
                throw "Failed to download $Subdir/$Filename from $Repo (exit code: $ExitCode)"
            }
        }

        if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) {
            throw "Downloaded file missing: $Source"
        }

        if (Test-Path -LiteralPath $TargetFile -PathType Leaf) {
            Write-Host "[SKIP] Already exists: $TargetFile" -ForegroundColor DarkGray
            return
        }

        [System.IO.File]::Move($Source, $TargetFile)
        Write-Host "[OK]   Saved: $TargetFile" -ForegroundColor Green
    } finally {
        if (Test-Path -LiteralPath $Stage) {
            Remove-Item -LiteralPath $Stage -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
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
