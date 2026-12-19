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

- **高性价比 / 快速启动（`flagship-int8`，总下载 ~53 GB，推荐）**：
  - 使用完整未裁剪 `minimax_h3_ref2va_int8_convrot.safetensors`（~31.7 GB）+ FP16 视频 VAE + Qwen3-VL NVFP4 + 音频 VAE + Turbo LoRA。
  - 下载耗时比 BF16 减少近一半，显著节省 Colab 部署阶段的 CU 消耗。在旗舰版工作流中将 Node 1 (`UNETLoader`) 选为 `minimax_h3_ref2va_int8_convrot.safetensors` 即可。
- **极限无损精度（`flagship-bf16`，总下载 ~88 GB，工作流默认配置）**：
  - 使用满血 `minimax_h3_ref2va_bf16.safetensors`（~66.3 GB），适合 G4 96GB / A100 80GB 且 `/content` 可用磁盘 `>= 150 GB` 的精修场景。

---

## 二、两阶段省 Compute Units 生产工作法（强烈推荐）

`1344×768` + `243 帧` + `24 步` 算力消耗较高，强烈建议利用旗舰工作流内置的双档开关分两阶段出片：

1. **第 1 阶段：8 步快速抽卡（选种子）**
   - **Node 5 (`LoraLoader`)**：`strength_model = 1.0`，`strength_clip = 0.0`
   - **Node 12 (`KSampler`)**：`steps = 8`，`cfg = 1.0`
   - 快速测试 2–3 个随机种子，验证角色一致性、服化道细节、运镜走向和口型节奏。
2. **第 2 阶段：24 步旗舰精修（出终版）**
   - 在 **Node 12** 中锁定最佳 `seed`（将 `control_after_generate` 设为 `fixed`）。
   - **Node 5 (`LoraLoader`)**：将 `strength_model` 改回 `0.0`（关闭 Turbo LoRA）。
   - **Node 12 (`KSampler`)**：将 `steps` 设为 `24`，保持 `cfg = 1.0`。
   - 渲染最终 10.1 秒电影级成片。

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
