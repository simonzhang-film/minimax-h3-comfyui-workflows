#!/usr/bin/env python3
"""
MiniMax H3 Ref2VA 无损工作流副本生成器（纯 Python 3 标准库）。

支持：
1. 基于官方 UI 工作流 JSON 生成新的 UI 工作流副本（绝不覆盖源文件），自动静音并断开未使用的 LoadImage 槽位；
2. 生成可直接提交给 ComfyUI /prompt 接口的 API JSON（即使脱离完整仓库独立安装 Skill 也可直接生成）；
3. 可选生成零依赖 1280x720 红方块合成测试 PNG（360x360 #E52521 居中白底）用于冒烟与基准复现。
"""

from __future__ import annotations

import argparse
import copy
import json
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 6 槽位在两条官方工作流中完全一致的节点 ID、输入槽位名、Node 10 输入索引与连线 ID
REF_SLOTS: List[Tuple[int, str, int, int]] = [
    (7, "ref_images.ref_image_0", 3, 8),
    (8, "ref_images.ref_image_1", 4, 9),
    (9, "ref_images.ref_image_2", 5, 10),
    (31, "ref_images.ref_image_3", 6, 24),
    (32, "ref_images.ref_image_4", 7, 25),
    (33, "ref_images.ref_image_5", 8, 26),
]

PRESET_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "12gb": {
        "workflow_file": "minimax_h3_r2v_rtx3060_12gb_multiref.json",
        "unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "weight_dtype": "fp8_e4m3fn",
        "video_vae": "minimax_h3_video_vae_int8_convrot.safetensors",
        "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "lora_name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "shift_video": 12.0,
        "shift_audio": 3.0,
        "width": 1280,
        "height": 720,
        "length": 97,
        "ref_image_size": "match",
        "default_mode": "draft",
        "prefix": "minimax_h3_r2v_12gb",
    },
    "flagship-int8": {
        "workflow_file": "minimax_h3_r2v_a100_g4_flagship.json",
        "unet_name": "minimax_h3_ref2va_int8_convrot.safetensors",
        "weight_dtype": "default",
        "video_vae": "minimax_h3_video_vae_fp16.safetensors",
        "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "lora_name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "shift_video": 11.0,
        "shift_audio": 3.0,
        "width": 1344,
        "height": 768,
        "length": 243,
        "ref_image_size": "max",
        "default_mode": "master",
        "prefix": "minimax_h3_r2v_flagship",
    },
    "flagship-bf16": {
        "workflow_file": "minimax_h3_r2v_a100_g4_flagship.json",
        "unet_name": "minimax_h3_ref2va_bf16.safetensors",
        "weight_dtype": "default",
        "video_vae": "minimax_h3_video_vae_fp16.safetensors",
        "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "lora_name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "shift_video": 11.0,
        "shift_audio": 3.0,
        "width": 1344,
        "height": 768,
        "length": 243,
        "ref_image_size": "max",
        "default_mode": "master",
        "prefix": "minimax_h3_r2v_flagship",
    },
}


def find_repo_workflow(preset: str) -> Optional[Path]:
    """尝试从当前脚本所在仓库定位官方基础工作流 JSON。"""
    fname = PRESET_DEFAULTS[preset]["workflow_file"]
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir.parents[2] / "workflows" / fname,
        Path.cwd() / "workflows" / fname,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def write_synthetic_red_square_png(path: Path, width: int = 1280, height: int = 720, box: int = 360) -> None:
    """使用纯 Python 标准库生成白底居中红方块（#E52521）RGB PNG。"""
    def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    x0 = (width - box) // 2
    x1 = x0 + box
    y0 = (height - box) // 2
    y1 = y0 + box

    white_row = b"\x00" + (b"\xff\xff\xff" * width)
    red_row = (
        b"\x00"
        + (b"\xff\xff\xff" * x0)
        + (b"\xe5\x25\x21" * box)
        + (b"\xff\xff\xff" * (width - x1))
    )

    raw_rows = bytearray()
    for y in range(height):
        raw_rows.extend(red_row if y0 <= y < y1 else white_row)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(raw_rows), level=9)

    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", compressed)
        + png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


def build_api_prompt(cfg: Dict[str, Any], refs: List[str]) -> Dict[str, Any]:
    """根据完整配置构建纯净的 ComfyUI /prompt API JSON。"""
    api: Dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": cfg["unet_name"],
                "weight_dtype": cfg["weight_dtype"],
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": cfg["clip_name"],
                "type": "minimax",
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": cfg["video_vae"],
            },
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": cfg["audio_vae"],
            },
        },
        "5": {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0],
                "clip": ["2", 0],
                "lora_name": cfg["lora_name"],
                "strength_model": cfg["lora_strength"],
                "strength_clip": 0.0,
            },
        },
        "6": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {
                "model": ["5", 0],
                "shift_video": cfg["shift_video"],
                "shift_audio": cfg["shift_audio"],
            },
        },
    }

    r2v_inputs: Dict[str, Any] = {
        "clip": ["5", 1],
        "vae": ["3", 0],
        "audio_vae": ["4", 0],
        "prompt": cfg["prompt"],
        "width": cfg["width"],
        "height": cfg["height"],
        "length": cfg["length"],
        "ref_image_size": cfg["ref_image_size"],
    }

    for idx, ref_name in enumerate(refs):
        node_id, socket_name, _, _ = REF_SLOTS[idx]
        api[str(node_id)] = {
            "class_type": "LoadImage",
            "inputs": {
                "image": ref_name,
            },
        }
        r2v_inputs[socket_name] = [str(node_id), 0]

    api["10"] = {
        "class_type": "MiniMaxH3ReferenceToVideo",
        "inputs": r2v_inputs,
    }
    api["11"] = {
        "class_type": "ConditioningZeroOut",
        "inputs": {
            "conditioning": ["10", 0],
        },
    }
    api["12"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["6", 0],
            "positive": ["10", 0],
            "negative": ["11", 0],
            "latent_image": ["10", 1],
            "seed": cfg["seed"],
            "steps": cfg["steps"],
            "cfg": cfg["cfg"],
            "sampler_name": "res_multistep",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    }
    api["13"] = {
        "class_type": "LTXVSeparateAVLatent",
        "inputs": {
            "av_latent": ["12", 0],
        },
    }
    api["14"] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": ["13", 0],
            "vae": ["3", 0],
        },
    }
    api["15"] = {
        "class_type": "VAEDecodeAudio",
        "inputs": {
            "samples": ["13", 1],
            "vae": ["4", 0],
        },
    }
    api["16"] = {
        "class_type": "CreateVideo",
        "inputs": {
            "images": ["14", 0],
            "audio": ["15", 0],
            "fps": 24.0,
            "bit_depth": "auto",
            "color_space": "sRGB",
            "chroma_subsampling": "auto",
            "codec": "none",
        },
    }
    api["17"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["16", 0],
            "filename_prefix": cfg["prefix"],
            "format": "auto",
            "codec": "auto",
        },
    }
    return api


def patch_ui_workflow(base_data: Dict[str, Any], cfg: Dict[str, Any], refs: List[str]) -> Dict[str, Any]:
    """在基础 ComfyUI UI 工作流副本上无损应用参数，并干净静音/断开多余槽位。"""
    wf = copy.deepcopy(base_data)
    nodes_by_id: Dict[int, Dict[str, Any]] = {int(n["id"]): n for n in wf.get("nodes", [])}

    # 更新模型与核心采样节点参数
    if 1 in nodes_by_id:
        nodes_by_id[1]["widgets_values"] = [cfg["unet_name"], cfg["weight_dtype"]]
    if 2 in nodes_by_id:
        nodes_by_id[2]["widgets_values"] = [cfg["clip_name"], "minimax", "default"]
    if 3 in nodes_by_id:
        nodes_by_id[3]["widgets_values"] = [cfg["video_vae"]]
    if 4 in nodes_by_id:
        nodes_by_id[4]["widgets_values"] = [cfg["audio_vae"]]
    if 5 in nodes_by_id:
        nodes_by_id[5]["widgets_values"] = [cfg["lora_name"], cfg["lora_strength"], 0.0]
    if 6 in nodes_by_id:
        nodes_by_id[6]["widgets_values"] = [cfg["shift_video"], cfg["shift_audio"]]
    if 10 in nodes_by_id:
        nodes_by_id[10]["widgets_values"] = [
            cfg["prompt"],
            cfg["width"],
            cfg["height"],
            cfg["length"],
            cfg["ref_image_size"],
        ]
    if 12 in nodes_by_id:
        nodes_by_id[12]["widgets_values"] = [
            cfg["seed"],
            cfg["seed_control"],
            cfg["steps"],
            cfg["cfg"],
            "res_multistep",
            "simple",
            1.0,
        ]
    if 17 in nodes_by_id:
        nodes_by_id[17]["widgets_values"] = [cfg["prefix"], "auto", "auto"]

    # 重建 6 槽位连接状态：先移除所有旧的参考图连线，再只恢复激活槽位
    ref_link_ids = {slot[3] for slot in REF_SLOTS}
    existing_links = [lk for lk in wf.get("links", []) if not (isinstance(lk, list) and lk and lk[0] in ref_link_ids)]

    node10_inputs = {inp.get("name"): inp for inp in nodes_by_id.get(10, {}).get("inputs", [])}

    for idx, (load_nid, socket_name, node10_slot_idx, link_id) in enumerate(REF_SLOTS):
        load_node = nodes_by_id.get(load_nid)
        inp_obj = node10_inputs.get(socket_name)
        if idx < len(refs):
            if load_node is not None:
                load_node["mode"] = 0
                load_node["widgets_values"] = [refs[idx], "image"]
                for out in load_node.get("outputs", []):
                    if out.get("name") == "IMAGE":
                        out["links"] = [link_id]
            if inp_obj is not None:
                inp_obj["link"] = link_id
            existing_links.append([link_id, load_nid, 0, 10, node10_slot_idx, "IMAGE"])
        else:
            if load_node is not None:
                load_node["mode"] = 2  # ComfyUI 静音模式
                for out in load_node.get("outputs", []):
                    if out.get("name") == "IMAGE":
                        out["links"] = []
            if inp_obj is not None:
                inp_obj["link"] = None

    existing_links.sort(key=lambda x: x[0] if isinstance(x, list) and x else 0)
    wf["links"] = existing_links
    return wf


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build non-destructive MiniMax H3 Ref2VA UI workflow copies and/or ComfyUI API prompt JSONs."
    )
    parser.add_argument(
        "--preset",
        choices=["12gb", "flagship-int8", "flagship-bf16"],
        default="12gb",
        help="Target hardware preset (default: 12gb)",
    )
    parser.add_argument(
        "--mode",
        choices=["draft", "master"],
        help="Sampling preset: draft (8 steps, Turbo LoRA 1.0) or master (24 steps, Turbo LoRA 0.0)",
    )
    parser.add_argument("--base-workflow", type=Path, help="Optional source UI workflow JSON to clone for --ui-out")
    parser.add_argument(
        "--ref",
        action="append",
        default=[],
        help="Reference image filename in ComfyUI/input/ (repeatable 1..6 times, mapped to <Picture 1>..<Picture N>)",
    )
    parser.add_argument("--prompt", type=str, help="Inline prompt text")
    parser.add_argument("--prompt-file", type=Path, help="UTF-8 file containing the prompt")
    parser.add_argument("--width", type=int, help="Override output width")
    parser.add_argument("--height", type=int, help="Override output height")
    parser.add_argument("--length", type=int, help="Override Node 10 length parameter")
    parser.add_argument("--ref-image-size", choices=["match", "max"], help="Override Node 10 ref_image_size")
    parser.add_argument("--seed", type=int, default=20261219, help="KSampler seed (default: 20261219)")
    parser.add_argument(
        "--seed-control",
        choices=["fixed", "randomize"],
        default="fixed",
        help="UI KSampler control_after_generate (default: fixed for reproducible test copies)",
    )
    parser.add_argument("--steps", type=int, help="Override KSampler steps")
    parser.add_argument("--lora-strength", type=float, help="Override Node 5 Turbo LoRA strength_model")
    parser.add_argument("--cfg", type=float, default=1.0, help="KSampler CFG scale (default: 1.0)")
    parser.add_argument("--shift-video", type=float, help="Override MiniMaxH3SigmaShift shift_video")
    parser.add_argument("--shift-audio", type=float, help="Override MiniMaxH3SigmaShift shift_audio")
    parser.add_argument("--unet", type=str, help="Override Node 1 UNETLoader filename")
    parser.add_argument("--prefix", type=str, help="Override SaveVideo filename_prefix")
    parser.add_argument("--ui-out", type=Path, help="Output path for patched ComfyUI UI workflow JSON")
    parser.add_argument("--api-out", type=Path, help="Output path for ComfyUI /prompt API JSON")
    parser.add_argument(
        "--synthetic-red-square",
        type=Path,
        help="Optionally write a 1280x720 white PNG with centered 360x360 #E52521 red square",
    )
    args = parser.parse_args()

    if not args.ui_out and not args.api_out and not args.synthetic_red_square:
        print("[ERROR] Specify at least one output: --ui-out, --api-out, or --synthetic-red-square.", file=sys.stderr)
        return 2

    if args.synthetic_red_square:
        write_synthetic_red_square_png(args.synthetic_red_square)
        print(f"[OK] Wrote synthetic 1280x720 red-square PNG: {args.synthetic_red_square}")

    if not args.ui_out and not args.api_out:
        return 0

    refs = list(args.ref)
    if not refs and args.synthetic_red_square:
        refs = [args.synthetic_red_square.name]
    if len(refs) == 0 or len(refs) > 6:
        print("[ERROR] Provide between 1 and 6 --ref filenames (mapped sequentially to <Picture 1>..<Picture N>).", file=sys.stderr)
        return 2

    defaults = PRESET_DEFAULTS[args.preset]
    mode = args.mode or defaults["default_mode"]
    default_steps = 8 if mode == "draft" else 24
    default_lora = 1.0 if mode == "draft" else 0.0

    # 读取基础 UI 工作流（若生成 --ui-out，或需要继承默认提示词）
    base_wf_path = args.base_workflow or find_repo_workflow(args.preset)
    base_wf_data: Optional[Dict[str, Any]] = None
    if base_wf_path and base_wf_path.is_file():
        base_wf_data = json.loads(base_wf_path.read_text(encoding="utf-8"))

    if args.ui_out and base_wf_data is None:
        print(
            "[ERROR] --ui-out requires --base-workflow (could not auto-locate official workflow JSON in workflows/).",
            file=sys.stderr,
        )
        return 2

    # 严格禁止原地覆盖源工作流文件
    if args.ui_out and base_wf_path is not None:
        if args.ui_out.resolve() == base_wf_path.resolve():
            print(
                f"[ERROR] Refusing to overwrite base workflow in place: {base_wf_path}. "
                "Choose a distinct --ui-out path.",
                file=sys.stderr,
            )
            return 2

    # 确定提示词文本
    prompt_text: Optional[str] = None
    if args.prompt_file:
        if not args.prompt_file.is_file():
            print(f"[ERROR] Prompt file not found: {args.prompt_file}", file=sys.stderr)
            return 2
        prompt_text = args.prompt_file.read_text(encoding="utf-8").strip()
    elif args.prompt is not None:
        prompt_text = args.prompt.strip()
    elif base_wf_data is not None:
        for node in base_wf_data.get("nodes", []):
            if node.get("id") == 10 and node.get("widgets_values"):
                prompt_text = str(node["widgets_values"][0])
                break

    if not prompt_text:
        print("[ERROR] Provide --prompt or --prompt-file when building a standalone API JSON.", file=sys.stderr)
        return 2

    cfg = {
        "unet_name": args.unet or defaults["unet_name"],
        "weight_dtype": defaults["weight_dtype"],
        "clip_name": defaults["clip_name"],
        "video_vae": defaults["video_vae"],
        "audio_vae": defaults["audio_vae"],
        "lora_name": defaults["lora_name"],
        "lora_strength": args.lora_strength if args.lora_strength is not None else default_lora,
        "shift_video": args.shift_video if args.shift_video is not None else defaults["shift_video"],
        "shift_audio": args.shift_audio if args.shift_audio is not None else defaults["shift_audio"],
        "prompt": prompt_text,
        "width": args.width if args.width is not None else defaults["width"],
        "height": args.height if args.height is not None else defaults["height"],
        "length": args.length if args.length is not None else defaults["length"],
        "ref_image_size": args.ref_image_size or defaults["ref_image_size"],
        "seed": args.seed,
        "seed_control": args.seed_control,
        "steps": args.steps if args.steps is not None else default_steps,
        "cfg": args.cfg,
        "prefix": args.prefix or defaults["prefix"],
    }

    if args.ui_out and base_wf_data is not None:
        patched_ui = patch_ui_workflow(base_wf_data, cfg, refs)
        args.ui_out.parent.mkdir(parents=True, exist_ok=True)
        args.ui_out.write_text(json.dumps(patched_ui, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Wrote patched UI workflow copy: {args.ui_out}")

    if args.api_out:
        api_prompt = build_api_prompt(cfg, refs)
        args.api_out.parent.mkdir(parents=True, exist_ok=True)
        args.api_out.write_text(json.dumps(api_prompt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Wrote ComfyUI API prompt JSON: {args.api_out}")

    print(
        f"[SUMMARY] preset={args.preset} | mode={mode} | active_refs={len(refs)} "
        f"| {cfg['width']}x{cfg['height']} length={cfg['length']} ref_image_size={cfg['ref_image_size']} "
        f"| steps={cfg['steps']} lora={cfg['lora_strength']} cfg={cfg['cfg']} seed={cfg['seed']} ({cfg['seed_control']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
