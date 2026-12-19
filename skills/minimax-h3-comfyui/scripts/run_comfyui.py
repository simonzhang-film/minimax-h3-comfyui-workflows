#!/usr/bin/env python3
"""
MiniMax H3 Ref2VA ComfyUI API 驱动与显存采样脚本（纯 Python 3 标准库）。

职责：
1. 预检 ComfyUI 连通性、版本、14 个原生 H3 核心节点是否存在，以及冷加载/已驻留显存状态；
2. 可选通过 /upload/image 上传参考图，不覆盖或删除任何模型目录；
3. 提交 API prompt JSON 并轮询 /history/<prompt_id>，完整保留原始报错与 OOM 信息（绝不降规格重试）；
4. 可选以指定间隔（如 500 ms）调用本机 nvidia-smi 采集整卡显存并输出 vram_samples.csv 与 run_summary.json。
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REQUIRED_NATIVE_NODES: List[str] = [
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "LoraLoader",
    "MiniMaxH3SigmaShift",
    "LoadImage",
    "MiniMaxH3ReferenceToVideo",
    "ConditioningZeroOut",
    "KSampler",
    "LTXVSeparateAVLatent",
    "VAEDecode",
    "VAEDecodeAudio",
    "CreateVideo",
    "SaveVideo",
]


def http_json(url: str, method: str = "GET", payload: Optional[Dict[str, Any]] = None, timeout: float = 15.0) -> Any:
    """发起 JSON HTTP 请求并返回解析后的响应体。"""
    headers = {"Accept": "application/json"}
    data: Optional[bytes] = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload_image(server: str, image_path: Path, overwrite: bool = False, timeout: float = 60.0) -> Dict[str, Any]:
    """以纯标准库 multipart/form-data 上传参考图至 ComfyUI input/。"""
    boundary = f"----H3SkillBoundary{uuid.uuid4().hex}"
    mime_type = mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"
    file_bytes = image_path.read_bytes()

    parts: List[bytes] = []
    for field_name, field_val in [("type", "input"), ("overwrite", "true" if overwrite else "false")]:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'
            f"{field_val}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{image_path.name}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n".encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    req = urllib.request.Request(
        f"{server.rstrip('/')}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def preflight_check(server: str) -> Dict[str, Any]:
    """查询 /system_stats 并逐项核对 14 个原生 MiniMax H3 核心节点。"""
    base = server.rstrip("/")
    stats = http_json(f"{base}/system_stats", timeout=10.0)
    missing_nodes: List[str] = []
    for node_name in REQUIRED_NATIVE_NODES:
        try:
            info = http_json(f"{base}/object_info/{urllib.parse.quote(node_name)}", timeout=10.0)
            if not isinstance(info, dict) or node_name not in info:
                missing_nodes.append(node_name)
        except Exception:
            missing_nodes.append(node_name)

    sys_info = stats.get("system", {})
    devices = stats.get("devices", [])
    primary_dev = devices[0] if devices else {}
    torch_vram_total = primary_dev.get("torch_vram_total")
    if torch_vram_total == 0:
        residency = "cold"
    elif isinstance(torch_vram_total, (int, float)) and torch_vram_total > 0:
        residency = "warm_resident"
    else:
        residency = "unknown"

    return {
        "reachable": True,
        "comfyui_version": sys_info.get("comfyui_version"),
        "pytorch_version": sys_info.get("pytorch_version"),
        "python_version": sys_info.get("python_version"),
        "os": sys_info.get("os"),
        "ram_total_bytes": sys_info.get("ram_total"),
        "device_name": primary_dev.get("name"),
        "vram_total_bytes": primary_dev.get("vram_total"),
        "vram_free_bytes": primary_dev.get("vram_free"),
        "torch_vram_total_bytes": torch_vram_total,
        "model_residency": residency,
        "missing_nodes": missing_nodes,
        "all_native_nodes_present": len(missing_nodes) == 0,
    }


def query_nvidia_smi(gpu_index: int = 0) -> Optional[Tuple[str, int, int, int, int]]:
    """采样单次 nvidia-smi 整卡显存（MiB）与 GPU 利用率。"""
    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=timestamp,memory.used,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=True)
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            return None
        return (parts[0], int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
    except Exception:
        return None


class VramSampler:
    """后台线程按固定间隔采样本机 nvidia-smi 显存并写入 CSV。"""

    def __init__(self, csv_path: Path, interval_ms: int, gpu_index: int = 0) -> None:
        self.csv_path = csv_path
        self.interval_s = max(0.1, interval_ms / 1000.0)
        self.gpu_index = gpu_index
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.samples: List[Tuple[str, int, int, int, int]] = []
        self.idle_used_mib: Optional[int] = None
        self.idle_free_mib: Optional[int] = None
        self.total_mib: Optional[int] = None
        self.available = shutil.which("nvidia-smi") is not None

    def capture_idle(self) -> None:
        if not self.available:
            return
        row = query_nvidia_smi(self.gpu_index)
        if row:
            self.idle_used_mib = row[1]
            self.idle_free_mib = row[2]
            self.total_mib = row[3]

    def _run(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "memory_used_mib", "memory_free_mib", "memory_total_mib", "gpu_util_pct"])
            while not self.stop_event.is_set():
                t0 = time.monotonic()
                row = query_nvidia_smi(self.gpu_index)
                if row:
                    self.samples.append(row)
                    writer.writerow(row)
                    fh.flush()
                    if self.total_mib is None:
                        self.total_mib = row[3]
                elapsed = time.monotonic() - t0
                remaining = self.interval_s - elapsed
                if remaining > 0:
                    self.stop_event.wait(remaining)

    def start(self) -> None:
        if not self.available:
            return
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5.0)

    def peak_used_mib(self) -> Optional[int]:
        if not self.samples:
            return None
        return max(r[1] for r in self.samples)


def extract_output_files(history_entry: Dict[str, Any]) -> List[Dict[str, str]]:
    """从 ComfyUI history 记录中提取输出视频文件清单（兼容 videos / gifs / images 字段）。"""
    files: List[Dict[str, str]] = []
    outputs = history_entry.get("outputs", {})
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for bucket in ("videos", "gifs", "images"):
            items = node_out.get(bucket, [])
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and item.get("filename"):
                    files.append(
                        {
                            "filename": str(item["filename"]),
                            "subfolder": str(item.get("subfolder", "")),
                            "type": str(item.get("type", "output")),
                        }
                    )
    return files


def download_output_file(server: str, item: Dict[str, str], out_dir: Path) -> Path:
    """通过 ComfyUI /view 接口下载生成文件到本地目录。"""
    params = urllib.parse.urlencode(
        {
            "filename": item["filename"],
            "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output"),
        }
    )
    url = f"{server.rstrip('/')}/view?{params}"
    dest = out_dir / Path(item["filename"]).name
    out_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120.0) as resp:
        dest.write_bytes(resp.read())
    return dest


def inspect_api_prompt_metadata(api_prompt: Dict[str, Any]) -> Dict[str, Any]:
    """从提交的 API prompt 提取槽位数、种子与关键生成参数供汇总表使用。"""
    n10 = api_prompt.get("10", {}).get("inputs", {})
    n12 = api_prompt.get("12", {}).get("inputs", {})
    n5 = api_prompt.get("5", {}).get("inputs", {})
    n6 = api_prompt.get("6", {}).get("inputs", {})
    n1 = api_prompt.get("1", {}).get("inputs", {})
    active_slots = [
        i + 1
        for i in range(6)
        if f"ref_images.ref_image_{i}" in n10
    ]
    return {
        "active_ref_slots": active_slots,
        "active_ref_count": len(active_slots),
        "unet_name": n1.get("unet_name"),
        "width": n10.get("width"),
        "height": n10.get("height"),
        "length": n10.get("length"),
        "ref_image_size": n10.get("ref_image_size"),
        "lora_strength_model": n5.get("strength_model"),
        "shift_video": n6.get("shift_video"),
        "shift_audio": n6.get("shift_audio"),
        "seed": n12.get("seed"),
        "steps": n12.get("steps"),
        "cfg": n12.get("cfg"),
        "sampler_name": n12.get("sampler_name"),
        "scheduler": n12.get("scheduler"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Preflight and run MiniMax H3 Ref2VA jobs against ComfyUI HTTP API."
    )
    parser.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI server URL (default: http://127.0.0.1:8188)")
    parser.add_argument("--preflight-only", action="store_true", help="Only run /system_stats and native H3 node check")
    parser.add_argument("--api-prompt", type=Path, help="Path to ComfyUI API prompt JSON")
    parser.add_argument("--upload-ref", action="append", default=[], help="Local reference image to upload to ComfyUI input/")
    parser.add_argument("--overwrite-upload", action="store_true", help="Allow overwriting existing file in ComfyUI input/")
    parser.add_argument("--sample-vram-ms", type=int, default=0, help="Local nvidia-smi polling interval in ms (e.g. 500; 0 disables)")
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU index for local nvidia-smi (default: 0)")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="History poll interval in seconds (default: 2.0)")
    parser.add_argument("--timeout", type=float, default=1800.0, help="Maximum wait time in seconds (default: 1800)")
    parser.add_argument("--out-dir", type=Path, default=Path("./h3_run_output"), help="Directory for run_summary.json, logs, and downloads")
    parser.add_argument("--download-output", action="store_true", help="Download generated output file(s) via /view")
    args = parser.parse_args()

    try:
        preflight = preflight_check(args.server)
    except Exception as exc:
        print(f"[ERROR] Failed to reach ComfyUI at {args.server}: {exc}", file=sys.stderr)
        return 1

    if args.preflight_only:
        print(json.dumps(preflight, ensure_ascii=False, indent=2))
        return 0 if preflight["all_native_nodes_present"] else 1

    if not preflight["all_native_nodes_present"]:
        print(
            f"[ERROR] Missing required native ComfyUI nodes: {preflight['missing_nodes']}. "
            "Update ComfyUI core (zero custom nodes required).",
            file=sys.stderr,
        )
        return 1

    if not args.api_prompt or not args.api_prompt.is_file():
        print("[ERROR] Provide a valid --api-prompt JSON file (or use --preflight-only).", file=sys.stderr)
        return 2

    api_prompt = json.loads(args.api_prompt.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    uploaded_refs: List[Dict[str, Any]] = []
    for ref_str in args.upload_ref:
        ref_path = Path(ref_str)
        if not ref_path.is_file():
            print(f"[ERROR] Reference image not found: {ref_path}", file=sys.stderr)
            return 2
        res = upload_image(args.server, ref_path, overwrite=args.overwrite_upload)
        uploaded_refs.append(res)
        print(f"[OK] Uploaded reference image: {ref_path.name} -> {res.get('name', ref_path.name)}")

    sampler: Optional[VramSampler] = None
    vram_csv = args.out_dir / "vram_samples.csv"
    if args.sample_vram_ms > 0:
        sampler = VramSampler(vram_csv, interval_ms=args.sample_vram_ms, gpu_index=args.gpu_index)
        if sampler.available:
            sampler.capture_idle()
            sampler.start()
        else:
            print("[WARN] nvidia-smi not found on this host; skipping local VRAM sampling.", file=sys.stderr)

    client_id = uuid.uuid4().hex
    started_utc = datetime.now(timezone.utc).isoformat()
    t_start = time.monotonic()

    status_str = "unknown"
    oom_detected = False
    raw_error: Optional[Any] = None
    prompt_id: Optional[str] = None
    output_files: List[Dict[str, str]] = []
    downloaded_paths: List[str] = []

    try:
        submit_resp = http_json(
            f"{args.server.rstrip('/')}/prompt",
            method="POST",
            payload={"prompt": api_prompt, "client_id": client_id},
            timeout=30.0,
        )
        prompt_id = submit_resp.get("prompt_id")
        if not prompt_id:
            status_str = "submit_rejected"
            raw_error = submit_resp
        else:
            print(f"[INFO] Submitted prompt_id={prompt_id} (residency={preflight['model_residency']})")
            while True:
                if (time.monotonic() - t_start) > args.timeout:
                    status_str = "timeout"
                    raw_error = f"Timed out after {args.timeout}s waiting for prompt_id={prompt_id}"
                    break
                hist = http_json(f"{args.server.rstrip('/')}/history/{prompt_id}", timeout=15.0)
                if prompt_id in hist:
                    entry = hist[prompt_id]
                    st = entry.get("status", {})
                    status_str = st.get("status_str", "completed")
                    for msg in st.get("messages", []):
                        if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
                            raw_error = msg[1]
                            err_text = json.dumps(raw_error, ensure_ascii=False).lower()
                            if "out of memory" in err_text or "cuda error" in err_text or "oom" in err_text:
                                oom_detected = True
                    output_files = extract_output_files(entry)
                    break
                time.sleep(args.poll_interval)
    except urllib.error.HTTPError as exc:
        status_str = f"http_{exc.code}"
        try:
            raw_error = exc.read().decode("utf-8", errors="replace")
        except Exception:
            raw_error = str(exc)
    except Exception as exc:
        status_str = "client_error"
        raw_error = str(exc)
    finally:
        elapsed_s = round(time.monotonic() - t_start, 2)
        finished_utc = datetime.now(timezone.utc).isoformat()
        if sampler is not None:
            sampler.stop()

    if args.download_output and status_str == "success" and output_files:
        for item in output_files:
            try:
                saved = download_output_file(args.server, item, args.out_dir)
                downloaded_paths.append(str(saved))
                print(f"[OK] Downloaded output: {saved}")
            except Exception as exc:
                print(f"[WARN] Failed to download {item['filename']}: {exc}", file=sys.stderr)

    summary = {
        "status": status_str,
        "oom_detected": oom_detected,
        "prompt_id": prompt_id,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_seconds": elapsed_s,
        "environment": preflight,
        "prompt_settings": inspect_api_prompt_metadata(api_prompt),
        "uploaded_refs": uploaded_refs,
        "vram_sampling": {
            "enabled": bool(sampler and sampler.available),
            "interval_ms": args.sample_vram_ms if args.sample_vram_ms > 0 else None,
            "sample_count": len(sampler.samples) if sampler else 0,
            "idle_used_mib": sampler.idle_used_mib if sampler else None,
            "idle_free_mib": sampler.idle_free_mib if sampler else None,
            "peak_used_mib": sampler.peak_used_mib() if sampler else None,
            "total_mib": sampler.total_mib if sampler else None,
            "csv_path": str(vram_csv) if (sampler and sampler.available and sampler.samples) else None,
        },
        "output_files": output_files,
        "downloaded_paths": downloaded_paths,
        "raw_error": raw_error,
    }

    summary_path = args.out_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[INFO] Saved run summary: {summary_path}")

    if status_str != "success":
        print(f"[ERROR] Run finished with status={status_str} (oom={oom_detected}). Raw error preserved in {summary_path}", file=sys.stderr)
        return 1

    print(f"[OK] Completed in {elapsed_s:.2f} s | outputs={[f['filename'] for f in output_files]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
