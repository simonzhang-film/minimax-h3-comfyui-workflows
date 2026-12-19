#!/usr/bin/env python3
"""
MiniMax H3 Ref2VA 成片核验与 README 基准表生成脚本（纯 Python 3 标准库 + ffprobe/ffmpeg）。

职责：
1. 调用 ffprobe 核验实际分辨率、帧率、精确帧数、时长、编码格式与像素格式；
2. 核验是否包含立体声音轨并调用 ffmpeg volumedetect 检测是否静音；
3. 自动识别并解释 H3 17k+5 帧数对齐差异（如输入 length=97 -> 实际输出 107 帧）；
4. 计算成片与参考图 SHA-256，校验 MP4 内嵌元数据中的参考图来源；
5. 可选合并 run_summary.json，输出可直接粘贴到 README 的中/英/双语实测表。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional


def sha256_file(path: Path) -> str:
    """流式计算文件 SHA-256 十六进制摘要。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_fps(rate_str: Optional[str]) -> Optional[float]:
    """将 ffprobe 形如 '24/1' 或 '24000/1001' 的帧率字符串解析为浮点数。"""
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    try:
        return round(float(Fraction(rate_str)), 3)
    except Exception:
        return None


def predict_h3_aligned_frames(length: int) -> int:
    """按 MiniMax H3 17k+5 帧数网格计算对齐帧数。"""
    if length <= 5:
        return 5
    return math.ceil((length - 5) / 17) * 17 + 5


def probe_media(video_path: Path) -> Dict[str, Any]:
    """运行 ffprobe 提取音视频流指标及内嵌标签元数据。"""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("ffprobe not found in PATH. Install ffmpeg/ffprobe to verify MP4 outputs.")

    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    raw = json.loads(proc.stdout)

    video_stream = next((s for s in raw.get("streams", []) if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in raw.get("streams", []) if s.get("codec_type") == "audio"), None)
    fmt = raw.get("format", {})

    v_info: Dict[str, Any] = {}
    if video_stream:
        nb_frames_raw = video_stream.get("nb_frames")
        nb_frames = int(nb_frames_raw) if (nb_frames_raw and str(nb_frames_raw).isdigit()) else None
        dur_raw = video_stream.get("duration") or fmt.get("duration")
        duration_s = round(float(dur_raw), 3) if dur_raw else None
        fps = parse_fps(video_stream.get("avg_frame_rate")) or parse_fps(video_stream.get("r_frame_rate"))
        v_info = {
            "width": video_stream.get("width"),
            "height": video_stream.get("height"),
            "fps": fps,
            "nb_frames": nb_frames,
            "duration_s": duration_s,
            "codec": video_stream.get("codec_name"),
            "profile": video_stream.get("profile"),
            "pix_fmt": video_stream.get("pix_fmt"),
            "bit_rate_kbps": round(int(video_stream["bit_rate"]) / 1000.0, 1)
            if video_stream.get("bit_rate") and str(video_stream["bit_rate"]).isdigit()
            else None,
        }

    a_info: Dict[str, Any] = {"present": audio_stream is not None}
    if audio_stream:
        a_info.update(
            {
                "codec": audio_stream.get("codec_name"),
                "profile": audio_stream.get("profile"),
                "sample_rate_hz": int(audio_stream["sample_rate"]) if audio_stream.get("sample_rate") else None,
                "channels": audio_stream.get("channels"),
                "channel_layout": audio_stream.get("channel_layout"),
                "duration_s": round(float(audio_stream["duration"]), 3) if audio_stream.get("duration") else None,
                "bit_rate_kbps": round(int(audio_stream["bit_rate"]) / 1000.0, 1)
                if audio_stream.get("bit_rate") and str(audio_stream["bit_rate"]).isdigit()
                else None,
            }
        )

    return {
        "video": v_info,
        "audio": a_info,
        "format_tags": fmt.get("tags", {}),
        "file_size_bytes": video_path.stat().st_size,
    }


def detect_audio_volume(video_path: Path) -> Optional[Dict[str, Any]]:
    """调用 ffmpeg volumedetect 检测音轨音量，判断是否非静音。"""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-i",
        str(video_path),
        "-af",
        "volumedetect",
        "-vn",
        "-sn",
        "-dn",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stderr = proc.stderr
    mean_m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", stderr)
    max_m = re.search(r"max_volume:\s*([-\d.]+)\s*dB", stderr)
    if not mean_m and not max_m:
        return None
    mean_db = float(mean_m.group(1)) if mean_m else None
    max_db = float(max_m.group(1)) if max_m else None
    non_silent = (max_db is not None and max_db > -60.0)
    return {
        "mean_volume_db": mean_db,
        "max_volume_db": max_db,
        "non_silent": non_silent,
    }


def inspect_embedded_metadata(tags: Dict[str, Any], ref_image: Optional[Path], ref_sha256: Optional[str]) -> Dict[str, Any]:
    """检查 MP4 内嵌的 ComfyUI 元数据（如 prompt/comment）是否包含参考图及参数记录。"""
    blob = "\n".join(str(v) for v in tags.values())
    meta: Dict[str, Any] = {
        "has_embedded_comfy_metadata": ("MiniMaxH3ReferenceToVideo" in blob or "KSampler" in blob),
        "ref_filename_found": None,
        "ref_sha256_matched": None,
    }
    if ref_image is not None:
        meta["ref_filename_found"] = ref_image.name in blob
    if ref_sha256 is not None:
        meta["ref_sha256_matched"] = ref_sha256.lower() in blob.lower()
    return meta


def format_duration_mmss(seconds: float) -> str:
    """将秒数格式化为可读的分秒文本。"""
    mins = int(seconds // 60)
    rem = seconds - (mins * 60)
    return f"{mins}m {rem:05.2f}s" if mins > 0 else f"{rem:.2f}s"


def render_markdown(report: Dict[str, Any], lang: str) -> str:
    """生成可直接贴入 README 的结构化实测结果表。"""
    v = report["video"]
    a = report["audio"]
    run = report.get("run_summary") or {}
    env = run.get("environment") or {}
    pset = run.get("prompt_settings") or {}
    vram = run.get("vram_sampling") or {}
    fc = report["frame_grid_check"]

    codec_label = f"{(v.get('codec') or '').upper()}"
    if v.get("profile"):
        codec_label += f" {v['profile']}"
    if v.get("pix_fmt"):
        codec_label += f" / `{v['pix_fmt']}`"

    fps_val = v.get("fps")
    fps_str = f"{int(fps_val)}" if (isinstance(fps_val, float) and fps_val.is_integer()) else f"{fps_val}"
    output_line = (
        f"**{v.get('width')}×{v.get('height')} · {fps_str} fps · "
        f"{v.get('nb_frames')} frames · {v.get('duration_s')} s** · {codec_label}"
    )

    if a.get("present"):
        ch_label = "stereo" if a.get("channels") == 2 else f"{a.get('channels')}ch"
        sr_khz = f"{a['sample_rate_hz'] / 1000:g} kHz" if a.get("sample_rate_hz") else "unknown Hz"
        vol = a.get("volume_detect") or {}
        if vol.get("non_silent") is True:
            silence_str = f"Non-silent (mean {vol.get('mean_volume_db')} dB, max {vol.get('max_volume_db')} dB)"
        elif vol.get("non_silent") is False:
            silence_str = f"Silent (max {vol.get('max_volume_db')} dB)"
        else:
            silence_str = "Present"
        audio_line = f"{silence_str} · {ch_label} {(a.get('codec') or '').upper()} · {sr_khz}"
    else:
        audio_line = "No audio stream detected"

    rows: List[tuple[str, str]] = []
    if env.get("device_name"):
        rows.append(("GPU", f"{env['device_name']}"))
    if env.get("comfyui_version"):
        rows.append(
            (
                "Environment / 环境",
                f"ComfyUI `{env.get('comfyui_version')}` · PyTorch `{env.get('pytorch_version')}` · Python `{env.get('python_version')}`",
            )
        )
    if pset.get("active_ref_count"):
        slots = pset.get("active_ref_slots", [])
        rows.append(
            (
                "Reference & Seed / 参考图与种子",
                f"{pset['active_ref_count']} slot(s) ({', '.join(f'`<Picture {s}>`' for s in slots)}) · seed `{pset.get('seed')}`",
            )
        )
    if run.get("elapsed_seconds") is not None:
        residency = env.get("model_residency", "unknown")
        rows.append(
            (
                "End-to-End Time / 总耗时",
                f"**{run['elapsed_seconds']:.2f} s ({format_duration_mmss(run['elapsed_seconds'])})** ({residency})",
            )
        )
    if vram.get("peak_used_mib") is not None:
        idle_str = f"{vram['idle_used_mib']:,}" if isinstance(vram.get("idle_used_mib"), int) else str(vram.get("idle_used_mib"))
        peak_str = f"{vram['peak_used_mib']:,}" if isinstance(vram.get("peak_used_mib"), int) else str(vram.get("peak_used_mib"))
        total_str = f"{vram['total_mib']:,}" if isinstance(vram.get("total_mib"), int) else str(vram.get("total_mib"))
        rows.append(
            (
                "Whole-GPU VRAM / 整卡显存",
                f"Idle: **{idle_str} MiB** · Peak: **{peak_str} / {total_str} MiB** "
                f"(`nvidia-smi`, {vram.get('interval_ms')} ms interval, {vram.get('sample_count'):,} samples)",
            )
        )

    rows.append(("Actual Output / 成片规格", output_line))
    rows.append(("Audio Track / 音轨", audio_line))
    rows.append(("Output SHA-256", f"`{report['video_sha256']}`"))
    if report.get("ref_sha256"):
        rows.append(("Reference SHA-256", f"`{report['ref_sha256']}`"))

    if lang == "zh":
        header = "| 项目 | 实测结果 |\n|---|---|"
    elif lang == "en":
        header = "| Metric | Verified Result |\n|---|---|"
    else:
        header = "| 项目 / Metric | 本次记录 / Verified Result |\n|---|---|"

    lines = [header] + [f"| {k} | {val} |" for k, val in rows]
    if fc.get("note"):
        lines.append("")
        lines.append(f"> {fc['note']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify MiniMax H3 MP4 output via ffprobe/ffmpeg and generate a README-ready benchmark table."
    )
    parser.add_argument("--video", type=Path, required=True, help="Path to output MP4 file")
    parser.add_argument("--expected-length", type=int, help="Input Node 10 length parameter to compare against 17k+5 actual frames")
    parser.add_argument("--ref-image", type=Path, help="Optional reference PNG to hash and cross-check against MP4 metadata")
    parser.add_argument("--run-summary", type=Path, help="Optional run_summary.json produced by run_comfyui.py")
    parser.add_argument("--markdown", action="store_true", help="Print a README-ready Markdown table")
    parser.add_argument("--lang", choices=["en", "zh", "bilingual"], default="bilingual", help="Markdown table language")
    parser.add_argument("--json", action="store_true", help="Print full JSON verification report")
    args = parser.parse_args()

    if not args.video.is_file():
        print(f"[ERROR] Video file not found: {args.video}", file=sys.stderr)
        return 2

    try:
        media = probe_media(args.video)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if media["audio"].get("present"):
        media["audio"]["volume_detect"] = detect_audio_volume(args.video)

    video_sha = sha256_file(args.video)
    ref_sha: Optional[str] = None
    if args.ref_image:
        if not args.ref_image.is_file():
            print(f"[ERROR] Reference image not found: {args.ref_image}", file=sys.stderr)
            return 2
        ref_sha = sha256_file(args.ref_image)

    run_summary: Optional[Dict[str, Any]] = None
    if args.run_summary:
        if not args.run_summary.is_file():
            print(f"[ERROR] Run summary file not found: {args.run_summary}", file=sys.stderr)
            return 2
        run_summary = json.loads(args.run_summary.read_text(encoding="utf-8"))

    expected_len = args.expected_length
    if expected_len is None and run_summary:
        expected_len = run_summary.get("prompt_settings", {}).get("length")

    actual_frames = media["video"].get("nb_frames")
    grid_note: Optional[str] = None
    matches_17k5 = actual_frames is not None and actual_frames >= 5 and ((actual_frames - 5) % 17 == 0)
    if expected_len is not None and actual_frames is not None:
        predicted = predict_h3_aligned_frames(expected_len)
        if actual_frames != expected_len and matches_17k5:
            grid_note = (
                f"Frame count note / 帧数说明: Input length={expected_len} rounded up to the H3 17k+5 grid; "
                f"ffprobe confirmed {actual_frames} frames ({media['video'].get('duration_s')} s @ {media['video'].get('fps')} fps)."
            )
        elif actual_frames != expected_len:
            grid_note = (
                f"Frame count differs from input length={expected_len}: ffprobe reported {actual_frames} frames "
                f"(17k+5 prediction was {predicted})."
            )

    report = {
        "ok": bool(media["video"].get("width") and media["video"].get("height") and actual_frames),
        "video_path": str(args.video),
        "video_sha256": video_sha,
        "ref_sha256": ref_sha,
        "file_size_bytes": media["file_size_bytes"],
        "video": media["video"],
        "audio": media["audio"],
        "embedded_metadata": inspect_embedded_metadata(media["format_tags"], args.ref_image, ref_sha),
        "frame_grid_check": {
            "expected_length": expected_len,
            "actual_frames": actual_frames,
            "is_on_17k5_grid": matches_17k5,
            "note": grid_note,
        },
        "run_summary": run_summary,
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.markdown:
        print(render_markdown(report, args.lang))
    else:
        v = report["video"]
        a = report["audio"]
        print(f"=== MiniMax H3 Output Verification: {'PASS' if report['ok'] else 'FAIL'} ===")
        print(
            f"Video : {v.get('width')}x{v.get('height')} | {v.get('fps')} fps | "
            f"{v.get('nb_frames')} frames | {v.get('duration_s')} s | {v.get('codec')} ({v.get('pix_fmt')})"
        )
        if a.get("present"):
            vol = a.get("volume_detect") or {}
            print(
                f"Audio : {a.get('codec')} | {a.get('sample_rate_hz')} Hz | {a.get('channels')}ch | "
                f"non_silent={vol.get('non_silent')} (mean={vol.get('mean_volume_db')} dB, max={vol.get('max_volume_db')} dB)"
            )
        else:
            print("Audio : MISSING")
        print(f"SHA256: {video_sha}")
        if ref_sha:
            em = report["embedded_metadata"]
            print(
                f"Ref   : sha256={ref_sha} | filename_in_meta={em['ref_filename_found']} | sha256_in_meta={em['ref_sha256_matched']}"
            )
        if grid_note:
            print(f"[NOTE] {grid_note}")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
