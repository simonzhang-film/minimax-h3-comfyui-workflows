#!/usr/bin/env python3
"""
MiniMax H3 Ref2VA 提示词与工作流参数校验脚本（纯 Python 3 标准库）。

用于检查：
1. <Picture 1>~<Picture 6> 标签与已连接参考图槽位是否严格一致且连续；
2. 对白词数/字数是否超出目标时长预算；
3. 音频/BGM 提示是否存在自相矛盾；
4. 12GB 显存安全约束、Turbo LoRA 与步数匹配、CFG>1 负面条件陷阱；
5. 输入 length 对应的 H3 17k+5 帧数网格对齐预测。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# 两条官方工作流共享的 6 槽位 LoadImage 节点映射
REF_SLOT_NODES: List[Tuple[int, int, str]] = [
    (1, 7, "ref_images.ref_image_0"),
    (2, 8, "ref_images.ref_image_1"),
    (3, 9, "ref_images.ref_image_2"),
    (4, 31, "ref_images.ref_image_3"),
    (5, 32, "ref_images.ref_image_4"),
    (6, 33, "ref_images.ref_image_5"),
]

# 模板占位文件名，用于提醒用户尚未替换为真实参考图
TEMPLATE_PLACEHOLDERS: Set[str] = {
    "ref_01_character_a.png",
    "ref_02_prop_or_character_b.png",
    "ref_03_scene_environment.png",
    "ref_04_scene_atmosphere.png",
    "ref_05_lighting_texture.png",
    "ref_06_micro_detail.png",
}


def predict_h3_aligned_frames(length: int) -> int:
    """按 MiniMax H3 节点当前 17k+5 帧数网格向上对齐。"""
    if length <= 5:
        return 5
    return math.ceil((length - 5) / 17) * 17 + 5


def extract_picture_tags(prompt: str) -> List[int]:
    """提取提示词中出现的所有 <Picture N> 编号（保留顺序并去重）。"""
    found: List[int] = []
    for match in re.finditer(r"<\s*Picture\s+(\d+)\s*>", prompt, flags=re.IGNORECASE):
        idx = int(match.group(1))
        if idx not in found:
            found.append(idx)
    return found


def extract_dialogue_spans(prompt: str) -> List[str]:
    """提取双引号、中文引号或直角引号中的台词片段。"""
    patterns = [
        r'"([^"\n]{2,})"',
        r"“([^”\n]{2,})”",
        r"「([^」\n]{2,})」",
    ]
    spans: List[str] = []
    for pat in patterns:
        for m in re.finditer(pat, prompt):
            text = m.group(1).strip()
            # 过滤明显属于参数说明的字面值
            if text.lower() in {"match", "max", "fixed", "randomize", "auto", "none", "default"}:
                continue
            spans.append(text)
    return spans


def estimate_spoken_word_units(spans: List[str]) -> float:
    """估算口语词量（英文按词数，中文按每 2.2 字折合 1 个英文词）。"""
    total = 0.0
    for s in spans:
        cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", s))
        non_cjk = re.sub(r"[\u4e00-\u9fff]", " ", s)
        latin_words = len(re.findall(r"[A-Za-z0-9']+", non_cjk))
        total += latin_words + (cjk_chars / 2.2)
    return total


def parse_workflow_json(path: Path) -> Dict[str, Any]:
    """从 ComfyUI UI 工作流 JSON 或 API prompt JSON 中提取待校验信息。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    info: Dict[str, Any] = {
        "format": "unknown",
        "prompt": "",
        "active_slots": [],
        "slot_files": {},
        "width": None,
        "height": None,
        "length": None,
        "ref_image_size": None,
        "unet_name": None,
        "lora_strength": None,
        "steps": None,
        "cfg": None,
        "negative_source_type": None,
    }

    if isinstance(data, dict) and isinstance(data.get("nodes"), list):
        info["format"] = "ui"
        nodes_by_id: Dict[int, Dict[str, Any]] = {
            int(n["id"]): n for n in data["nodes"] if "id" in n
        }
        links_by_id: Dict[int, List[Any]] = {
            int(lk[0]): lk for lk in data.get("links", []) if isinstance(lk, list) and len(lk) >= 5
        }

        node1 = nodes_by_id.get(1)
        if node1 and node1.get("widgets_values"):
            info["unet_name"] = node1["widgets_values"][0]

        node5 = nodes_by_id.get(5)
        if node5 and len(node5.get("widgets_values", [])) >= 2:
            info["lora_strength"] = float(node5["widgets_values"][1])

        node10 = nodes_by_id.get(10)
        if node10:
            wv = node10.get("widgets_values", [])
            if len(wv) >= 5:
                info["prompt"] = str(wv[0])
                info["width"] = int(wv[1])
                info["height"] = int(wv[2])
                info["length"] = int(wv[3])
                info["ref_image_size"] = str(wv[4])

            # 根据 Node 10 输入连线与 LoadImage 的 mode 判定实际激活槽位
            inputs_by_name = {
                inp.get("name"): inp.get("link") for inp in node10.get("inputs", [])
            }
            for slot_idx, load_nid, socket_name in REF_SLOT_NODES:
                link_id = inputs_by_name.get(socket_name)
                if link_id is None:
                    continue
                src_node = nodes_by_id.get(load_nid)
                if link_id in links_by_id:
                    src_node = nodes_by_id.get(int(links_by_id[link_id][1]), src_node)
                if src_node and src_node.get("mode", 0) == 0:
                    info["active_slots"].append(slot_idx)
                    if src_node.get("widgets_values"):
                        info["slot_files"][slot_idx] = str(src_node["widgets_values"][0])

        node12 = nodes_by_id.get(12)
        if node12:
            wv = node12.get("widgets_values", [])
            if len(wv) >= 4:
                info["steps"] = int(wv[2])
                info["cfg"] = float(wv[3])
            for inp in node12.get("inputs", []):
                if inp.get("name") == "negative" and inp.get("link") in links_by_id:
                    neg_src_id = int(links_by_id[inp["link"]][1])
                    neg_node = nodes_by_id.get(neg_src_id)
                    if neg_node:
                        info["negative_source_type"] = neg_node.get("type")

    elif isinstance(data, dict) and all(isinstance(v, dict) and "class_type" in v for v in data.values()):
        info["format"] = "api"
        n1 = data.get("1", {}).get("inputs", {})
        if "unet_name" in n1:
            info["unet_name"] = n1["unet_name"]

        n5 = data.get("5", {}).get("inputs", {})
        if "strength_model" in n5:
            info["lora_strength"] = float(n5["strength_model"])

        n10 = data.get("10", {}).get("inputs", {})
        if n10:
            info["prompt"] = str(n10.get("prompt", ""))
            if "width" in n10:
                info["width"] = int(n10["width"])
            if "height" in n10:
                info["height"] = int(n10["height"])
            if "length" in n10:
                info["length"] = int(n10["length"])
            if "ref_image_size" in n10:
                info["ref_image_size"] = str(n10["ref_image_size"])
            for slot_idx, _, socket_name in REF_SLOT_NODES:
                conn = n10.get(socket_name)
                if isinstance(conn, list) and len(conn) >= 1:
                    src_id = str(conn[0])
                    info["active_slots"].append(slot_idx)
                    src_inputs = data.get(src_id, {}).get("inputs", {})
                    if "image" in src_inputs:
                        info["slot_files"][slot_idx] = str(src_inputs["image"])

        n12 = data.get("12", {}).get("inputs", {})
        if n12:
            if "steps" in n12:
                info["steps"] = int(n12["steps"])
            if "cfg" in n12:
                info["cfg"] = float(n12["cfg"])
            neg_conn = n12.get("negative")
            if isinstance(neg_conn, list) and len(neg_conn) >= 1:
                neg_node = data.get(str(neg_conn[0]), {})
                info["negative_source_type"] = neg_node.get("class_type")
    else:
        raise ValueError(f"Unsupported workflow JSON format: {path}")

    return info


def validate(
    prompt: str,
    active_slots: List[int],
    slot_files: Dict[int, str],
    width: Optional[int],
    height: Optional[int],
    length: Optional[int],
    ref_image_size: Optional[str],
    preset: Optional[str],
    unet_name: Optional[str],
    lora_strength: Optional[float],
    steps: Optional[int],
    cfg: Optional[float],
    negative_source_type: Optional[str],
) -> Dict[str, Any]:
    """执行确定性规则检查，返回包含 errors、warnings 和 summary 的字典。"""
    errors: List[str] = []
    warnings: List[str] = []
    notes: List[str] = []

    if not prompt.strip():
        errors.append("Prompt is empty.")

    # 1. 检查槽位连续性与范围
    sorted_slots = sorted(set(active_slots))
    for s in sorted_slots:
        if s < 1 or s > 6:
            errors.append(f"Invalid active slot index {s}; MiniMax H3 supports slots 1..6 only.")
    if sorted_slots and sorted_slots != list(range(1, len(sorted_slots) + 1)):
        errors.append(
            f"Active reference slots {sorted_slots} are not contiguous from Slot 1. "
            "Pack active slots sequentially starting at <Picture 1> (Node 7 / ref_image_0) to avoid tag drift."
        )

    # 2. 检查 <Picture N> 标签对齐
    tags = extract_picture_tags(prompt)
    for tag in tags:
        if tag < 1 or tag > 6:
            errors.append(f"Prompt references <Picture {tag}>, which is outside the valid 1..6 slot range.")
        elif sorted_slots and tag not in sorted_slots:
            errors.append(
                f"Prompt references <Picture {tag}>, but Slot {tag} is not connected/active "
                f"(active slots: {sorted_slots})."
            )
    if sorted_slots:
        for s in sorted_slots:
            if s not in tags:
                warnings.append(
                    f"Active Slot {s} is connected but <Picture {s}> is never referenced in the prompt."
                )

    # 3. 检查是否仍保留默认模板占位图名
    for slot_idx, fname in sorted(slot_files.items()):
        if fname in TEMPLATE_PLACEHOLDERS:
            warnings.append(
                f"Slot {slot_idx} still uses template placeholder filename '{fname}'. Replace with a real image in ComfyUI/input/."
            )

    # 4. 检查背景/保留排除规则提醒
    exclusion_pattern = re.compile(
        r"(ignore.*background|original background|identity.*only|appearance only|"
        r"retention|仅保留|忽略.*背景|原背景|不复制)",
        flags=re.IGNORECASE,
    )
    if len(tags) >= 2 and not exclusion_pattern.search(prompt):
        warnings.append(
            "Multi-reference prompt has no explicit background/retention exclusion rule "
            "(e.g., '<Picture 1> provides identity only; ignore its original background')."
        )

    # 5. 检查音频/BGM 冲突
    no_bgm_re = re.compile(
        r"(\bno\s+bgm\b|\bno\s+background\s+music\b|\bno\s+music\b|\bwithout\s+music\b|"
        r"不要\s*bgm|无背景音乐|不要配乐|禁止配乐)",
        flags=re.IGNORECASE,
    )
    has_music_re = re.compile(
        r"(\bcinematic\s+score\b|\borchestral\s+music\b|\bbackground\s+music\b|"
        r"\bepic\s+soundtrack\b|\bsynth\s+score\b|背景配乐|交响乐配乐|配乐渐强)",
        flags=re.IGNORECASE,
    )
    if no_bgm_re.search(prompt) and has_music_re.search(prompt):
        warnings.append(
            "Contradictory audio instructions detected: prompt both forbids music/BGM and requests a musical score. "
            "Separate diegetic soundscape from non-diegetic music cleanly."
        )

    # 6. 检查帧数对齐与对白节奏
    aligned_frames: Optional[int] = None
    est_duration_s: Optional[float] = None
    if length is not None:
        if length <= 0:
            errors.append(f"Invalid length={length}; must be positive.")
        else:
            aligned_frames = predict_h3_aligned_frames(length)
            est_duration_s = round(aligned_frames / 24.0, 3)
            if aligned_frames != length:
                notes.append(
                    f"H3 17k+5 frame grid: input length={length} typically rounds up to "
                    f"{aligned_frames} frames ({est_duration_s:.3f} s @ 24 fps). Verify final count with ffprobe."
                )
            else:
                notes.append(
                    f"Input length={length} aligns cleanly with the H3 17k+5 grid ({est_duration_s:.3f} s @ 24 fps)."
                )

    dialogue_spans = extract_dialogue_spans(prompt)
    if dialogue_spans and est_duration_s is not None:
        word_units = estimate_spoken_word_units(dialogue_spans)
        # 按每秒最多约 2.3 个词量作为自然口型上限
        max_recommended = max(3.0, est_duration_s * 2.3)
        if word_units > max_recommended:
            warnings.append(
                f"Quoted dialogue looks dense for ~{est_duration_s:.1f}s clip "
                f"(~{word_units:.1f} word-equivalents vs recommended <= {max_recommended:.0f}). "
                "Shorten lines or use a longer length (e.g., 243 on Flagship)."
            )

    # 7. 检查 Turbo LoRA 与步数匹配
    if steps is not None and lora_strength is not None:
        if steps <= 10 and lora_strength < 0.5:
            warnings.append(
                f"steps={steps} with Turbo LoRA strength_model={lora_strength}: "
                "8-step fast runs require Turbo LoRA strength_model=1.0."
            )
        elif steps >= 18 and lora_strength >= 0.5:
            warnings.append(
                f"steps={steps} with Turbo LoRA strength_model={lora_strength}: "
                "24-step master runs should disable Turbo LoRA (strength_model=0.0)."
            )

    # 8. 检查 CFG 与负面条件陷阱
    if cfg is not None and cfg > 1.0:
        if negative_source_type == "CLIPTextEncode":
            errors.append(
                "KSampler uses cfg > 1.0 with a plain CLIPTextEncode negative node. "
                "Never wire CLIPTextEncode to MiniMax H3 KSampler.negative; duplicate MiniMaxH3ReferenceToVideo instead."
            )
        elif negative_source_type == "ConditioningZeroOut":
            warnings.append(
                f"cfg={cfg} while KSampler.negative is still wired to ConditioningZeroOut. "
                "Keep cfg=1.0 for the fast path, or wire a duplicated MiniMaxH3ReferenceToVideo node for true negative prompting."
            )

    # 9. 检查 12GB 显存安全约束
    is_12gb = preset == "12gb" or (unet_name is not None and "pruned_int8" in unet_name)
    if is_12gb:
        if ref_image_size == "max":
            warnings.append(
                "12GB preset with ref_image_size='max' has high OOM risk; use ref_image_size='match' on 12 GB GPUs."
            )
        if length is not None and length > 97:
            warnings.append(
                f"12GB preset with length={length} (> 97) significantly increases VRAM pressure; keep length <= 97 on 12 GB GPUs."
            )
        if width is not None and height is not None and (width * height) > (1280 * 720):
            warnings.append(
                f"12GB preset with {width}x{height} exceeds 1280x720; high OOM risk on 12 GB GPUs."
            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "notes": notes,
        "summary": {
            "active_slots": sorted_slots,
            "referenced_picture_tags": tags,
            "dialogue_spans": len(dialogue_spans),
            "width": width,
            "height": height,
            "length": length,
            "predicted_17k5_frames": aligned_frames,
            "predicted_duration_s": est_duration_s,
            "ref_image_size": ref_image_size,
            "steps": steps,
            "lora_strength": lora_strength,
            "cfg": cfg,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate MiniMax H3 Ref2VA prompts and ComfyUI workflow settings."
    )
    parser.add_argument("--workflow", type=Path, help="Path to a ComfyUI UI or API workflow JSON to inspect")
    parser.add_argument("--prompt", type=str, help="Prompt string (overrides workflow prompt if both provided)")
    parser.add_argument("--prompt-file", type=Path, help="UTF-8 text file containing the prompt")
    parser.add_argument("--active-slots", type=int, help="Number of contiguous active reference slots (1..6)")
    parser.add_argument("--preset", choices=["12gb", "flagship-int8", "flagship-bf16"], help="Target hardware preset")
    parser.add_argument("--width", type=int, help="Video width")
    parser.add_argument("--height", type=int, help="Video height")
    parser.add_argument("--length", type=int, help="Input length parameter on Node 10")
    parser.add_argument("--ref-image-size", choices=["match", "max"], help="Node 10 ref_image_size setting")
    parser.add_argument("--steps", type=int, help="KSampler steps")
    parser.add_argument("--lora-strength", type=float, help="Node 5 Turbo LoRA strength_model")
    parser.add_argument("--cfg", type=float, help="KSampler CFG scale")
    parser.add_argument("--strict", action="store_true", help="Treat warnings as failures (exit code 1)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = parser.parse_args()

    wf_info: Dict[str, Any] = {
        "prompt": "",
        "active_slots": [],
        "slot_files": {},
        "width": None,
        "height": None,
        "length": None,
        "ref_image_size": None,
        "unet_name": None,
        "lora_strength": None,
        "steps": None,
        "cfg": None,
        "negative_source_type": None,
    }

    if args.workflow:
        if not args.workflow.is_file():
            print(f"[ERROR] Workflow file not found: {args.workflow}", file=sys.stderr)
            return 2
        wf_info = parse_workflow_json(args.workflow)

    prompt = wf_info["prompt"]
    if args.prompt_file:
        if not args.prompt_file.is_file():
            print(f"[ERROR] Prompt file not found: {args.prompt_file}", file=sys.stderr)
            return 2
        prompt = args.prompt_file.read_text(encoding="utf-8")
    elif args.prompt is not None:
        prompt = args.prompt

    if not args.workflow and not args.prompt_file and args.prompt is None:
        print("[ERROR] Provide at least one of --workflow, --prompt-file, or --prompt.", file=sys.stderr)
        return 2

    active_slots = wf_info["active_slots"]
    if args.active_slots is not None:
        active_slots = list(range(1, args.active_slots + 1))

    result = validate(
        prompt=prompt,
        active_slots=active_slots,
        slot_files=wf_info["slot_files"],
        width=args.width if args.width is not None else wf_info["width"],
        height=args.height if args.height is not None else wf_info["height"],
        length=args.length if args.length is not None else wf_info["length"],
        ref_image_size=args.ref_image_size or wf_info["ref_image_size"],
        preset=args.preset,
        unet_name=wf_info["unet_name"],
        lora_strength=args.lora_strength if args.lora_strength is not None else wf_info["lora_strength"],
        steps=args.steps if args.steps is not None else wf_info["steps"],
        cfg=args.cfg if args.cfg is not None else wf_info["cfg"],
        negative_source_type=wf_info["negative_source_type"],
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        status_str = "PASS" if result["ok"] and (not args.strict or not result["warnings"]) else "FAIL"
        print(f"=== MiniMax H3 Prompt & Workflow Validation: {status_str} ===")
        s = result["summary"]
        print(
            f"Active slots: {s['active_slots'] or 'unspecified'} | "
            f"Tags in prompt: {s['referenced_picture_tags']}"
        )
        if s["length"] is not None:
            print(
                f"Length: {s['length']} -> predicted 17k+5 frames: {s['predicted_17k5_frames']} "
                f"({s['predicted_duration_s']} s @ 24 fps)"
            )
        for err in result["errors"]:
            print(f"[ERROR] {err}")
        for warn in result["warnings"]:
            print(f"[WARN]  {warn}")
        for note in result["notes"]:
            print(f"[NOTE]  {note}")

    if not result["ok"]:
        return 1
    if args.strict and result["warnings"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
