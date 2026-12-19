# Google Colab 高显存部署指南（G4 96GB / A100 80GB / A100 40GB）

> **推荐一键启动**：直接在 Google Colab 中打开配套 Notebook [`notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb`](../notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb)：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simonzhang-film/minimax-h3-comfyui-workflows/blob/main/notebooks/MiniMax_H3_ComfyUI_Colab_Flagship.ipynb)

本指南面向 **MiniMax H3 Ref2VA 旗舰版工作流**（原生 `1344×768`、`243 帧 / 10.12 秒 @ 24fps`、`ref_image_size="max"`、FP16 视频 VAE），帮助你在 Google Colab 大显存实例上低损耗、零踩坑跑通全流程。

---

## 一、显卡选择与显存常驻策略

| 对比维度 | Colab G4 (RTX PRO 6000, 96 GB) | A100 80GB | A100 40GB |
| :--- | :--- | :--- | :--- |
| **显存容量** | **96 GB** | 80 GB | 40 GB |
| **ComfyUI 启动参数** | **开启 `--highvram`**（全模型常驻，零换页） | **开启 `--highvram`** | **不加 `--highvram`**（默认动态显存管理防 OOM） |
| **243f / 1344×768 / `max` 参考** | 极其充裕，无换页卡顿 | 充裕 | 可运行（依赖 CPU-GPU 换页） |
| **满血 BF16 底模（~66.3 GB）** | 支持 | 支持 | 建议改用未裁剪 `int8_convrot`（~31.7 GB） |
| **参考计费（CU/小时）** | ~6.4 – 10.0 CU/hr | ~7.5 CU/hr | ~5.2 – 5.4 CU/hr |

### `flagship-int8` 与 `flagship-bf16` 如何选择？

- **高性价比 / 快速启动（`flagship-int8`，总下载 ~53 GB，Colab Notebook 默认方案）**：
  - 使用完整未裁剪 `minimax_h3_ref2va_int8_convrot.safetensors`（~31.7 GB）+ FP16 视频 VAE + Qwen3-VL NVFP4 + 音频 VAE + Turbo LoRA。
  - 下载耗时比 BF16 减少近一半，兼容 A100 40GB / 80GB 与 G4 96GB。**使用 Colab Notebook 时，Cell 3 会在下载后自动把预置旗舰工作流的 Node 1 (`UNETLoader`) 同步为 `minimax_h3_ref2va_int8_convrot.safetensors`**，开箱即可直接运行（若采用下文第三节手动命令行部署，按 Step 3 同步 Node 1 即可）。
- **极限无损精度（`flagship-bf16`，总下载 ~88 GB，原始 JSON 工作流默认配置）**：
  - 使用满血 `minimax_h3_ref2va_bf16.safetensors`（~66.3 GB），适合 G4 96GB / A100 80GB 且 `/content` 可用磁盘 `>= 150 GB` 的精修场景；在 Notebook 的 Cell 3 下拉切换为 `flagship-bf16` 即可自动下载并同步为 BF16。

---

## 二、两阶段省 Compute Units 工作法（先快测提示词 → 再精修成片）

`1344×768` + `243 帧` + `24 步` 算力消耗较高，建议利用旗舰工作流内置的双档开关先低成本验证提示词与参考图组合，再渲染 24 步成片：

1. **第 1 阶段：8 步 Turbo 快测（验证提示词与多图绑定）**
   - **Node 5 (`LoraLoader`)**：`strength_model = 1.0`，`strength_clip = 0.0`
   - **Node 12 (`KSampler`)**：`steps = 8`，`cfg = 1.0`
   - 快速试跑 2–3 条草稿，验证 `<Picture 1>`~`<Picture 6>` 绑定是否准确、角色一致度、镜头节奏与台词长度是否合适。
2. **第 2 阶段：24 步旗舰精修（出终版母版）**
   - 确认提示词与参考图组合无误后，将 **Node 5 (`LoraLoader`)** 改回 `strength_model = 0.0`、`strength_clip = 0.0`（关闭 Turbo LoRA）。
   - 将 **Node 12 (`KSampler`)** 设为 `steps = 24`，保持 `cfg = 1.0`。
   - 渲染最终 10.1 秒电影级成片。

> **关于随机种子（`seed`）的两点关键注意：**
> - **跨模式复用 `seed` 不保证 1:1 同画面**：关闭 8 步 Turbo 蒸馏 LoRA 并将步数改为 `24` 会明显改变去噪轨迹，**复用第 1 阶段的 `seed` 通常会产生不同的构图、动作或口型节奏**；切入第 2 阶段后仍建议按需要试 1–2 个 seed 选优。
> - **同配置下如何真正锁定 / 复现 Seed**：Node 12 默认 `control_after_generate = randomize`（每次点击运行后输入框会自动跳成下一个新随机数）。若要在**完全相同的模型、LoRA 强度和步数**下复现某次生成或微调 Prompt 做 A/B 对比，请从 ComfyUI 队列历史（History）或已输出 MP4 的元数据中取回当次实际 seed，填入 Node 12 并将 `control_after_generate` 改为 `fixed`。

---

## 三、命令行手动部署流程（无自定义节点依赖）

### Step 1：安装最新版原生 ComfyUI

```bash
cd /content
git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git
cd /content/ComfyUI
pip install -q -r requirements.txt
pip install -q "huggingface_hub[cli,hf_transfer]" av imageio-ffmpeg
```

### Step 2：拉取本仓库并一键下载模型

```bash
cd /content
git clone --depth 1 https://github.com/simonzhang-film/minimax-h3-comfyui-workflows.git

# 推荐平衡方案：未裁剪 INT8 底模 + FP16 视频 VAE（~53 GB）
bash /content/minimax-h3-comfyui-workflows/scripts/download_models.sh \
  --preset flagship-int8 \
  --comfyui-dir /content/ComfyUI \
  --fast

# 如需满血 BF16 底模（~88 GB，仅建议 G4 96GB / A100 80GB）：
# bash /content/minimax-h3-comfyui-workflows/scripts/download_models.sh \
#   --preset flagship-bf16 \
#   --comfyui-dir /content/ComfyUI \
#   --fast
```

### Step 3：将两条工作流预置到 ComfyUI 工作流列表

```bash
mkdir -p /content/ComfyUI/user/default/workflows
cp /content/minimax-h3-comfyui-workflows/workflows/*.json /content/ComfyUI/user/default/workflows/

# 如果 Step 2 下载的是 --preset flagship-int8，顺手将副本中旗舰工作流的 Node 1 同步为 int8（若下载了 flagship-bf16 请跳过此行）：
python3 -c 'import json; p="/content/ComfyUI/user/default/workflows/minimax_h3_r2v_a100_g4_flagship.json"; d=json.load(open(p)); [n["widgets_values"].__setitem__(0,"minimax_h3_ref2va_int8_convrot.safetensors") for n in d["nodes"] if n.get("id")==1 and n.get("type")=="UNETLoader"]; json.dump(d,open(p,"w"),ensure_ascii=False,indent=2)'
```

### Step 4：按显存自适应启动 ComfyUI

```python
import subprocess, time, urllib.request

vram_mb = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
).decode().strip().splitlines()[0])

cmd = ["python", "/content/ComfyUI/main.py", "--listen", "127.0.0.1", "--port", "8188"]
if vram_mb >= 75000:
    cmd.append("--highvram")
    print(f"[INFO] 检测到 {vram_mb} MB 显存，自动启用 --highvram 全模型常驻")
else:
    print(f"[INFO] 检测到 {vram_mb} MB 显存，使用默认动态显存管理防 OOM")

log = open("/content/comfyui.log", "w")
subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)

for _ in range(30):
    try:
        urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2)
        print("[OK] ComfyUI 服务已就绪: http://127.0.0.1:8188")
        break
    except Exception:
        time.sleep(2)
```

### Step 5：拉回成片并立即释放实例（止损关键）

生成完毕后，及时打包下载 `/content/ComfyUI/output/` 下的 MP4 文件，并在 Colab 右上角 **断开连接并删除运行时**，避免高配显卡空转扣费。
