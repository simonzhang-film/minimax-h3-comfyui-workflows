# 6-Slot Multi-Reference Prompting, Parameters & Seed Rules

Detailed prompting and parameter contract for **MiniMax H3 Ref2VA** in ComfyUI.

---

## 1. Slot-to-Tag Mapping Contract

Both official workflows expose 6 native `LoadImage` nodes mapped strictly to inline `<Picture N>` tags in **Node 10 (`MiniMaxH3ReferenceToVideo`)**:

| Slot | Prompt Tag | ComfyUI Node ID | Node 10 Input Socket | Link ID | Recommended Role |
| :---: | :---: | :---: | :--- | :---: | :--- |
| 1 | `<Picture 1>` | **Node 7** | `ref_images.ref_image_0` | `8` | Primary character / hero subject |
| 2 | `<Picture 2>` | **Node 8** | `ref_images.ref_image_1` | `9` | Secondary character / hero prop / ECU detail |
| 3 | `<Picture 3>` | **Node 9** | `ref_images.ref_image_2` | `10` | Primary scene environment / spatial layout |
| 4 | `<Picture 4>` | **Node 31** | `ref_images.ref_image_3` | `24` | Secondary angle / mood / lighting board |
| 5 | `<Picture 5>` | **Node 32** | `ref_images.ref_image_4` | `25` | Material / weather / texture anchor |
| 6 | `<Picture 6>` | **Node 33** | `ref_images.ref_image_5` | `26` | Micro detail / costume accent / emotional focus |

### Slot Discipline
- **Pack slots contiguously from Slot 1 upward**: If using 2 images, connect Nodes 7 and 8 (`<Picture 1>`, `<Picture 2>`) and disconnect/mute Nodes 9, 31, 32, 33. Avoid leaving holes like Slot 1 + Slot 3 with Slot 2 disconnected.
- **Exact tag match**: Every `<Picture N>` mentioned in the prompt must correspond to a connected slot, and every connected slot should have an explicit role in the prompt.
- **Never rename** Node 10's `ref_images.ref_image_0`–`5` socket names.

---

## 2. Pre-Prompt Reference Coverage Check

Before writing the final prompt, verify what each user-supplied reference image actually satisfies:
- Does it provide **character identity/face**, **costume**, **prop geometry**, **environment layout**, or **lighting/color palette**?
- Does it carry **unwanted studio backgrounds, text, watermarks, or extra props**? If yes, add explicit exclusion rules in Module 6.
- If strong facial likeness is required but no face reference is supplied, warn the user rather than promising locked identity from text alone.

---

## 3. Recommended 6-Module Cinema Prompt Template

Write concrete, film-director-style visual and audio descriptions instead of abstract quality buzzwords:

```text
[1. Subject & Reference Bindings]
<Picture 1> is ... (character identity, age, clothing, posture).
<Picture 2> is ... (second character or hero prop).
The scene takes place inside the environment of <Picture 3>, matching the lighting mood of <Picture 4>.

[2. Shot Blocking & Timeline Action]
[Shot 1] Framing & start state. Describe concrete sequential beats from beginning -> mid-shot -> end beat.
If dialogue occurs, embed exact quoted speech with voice timbre and language:
<Picture 1> pauses and speaks calmly in warm English: "Right on time."

[3. Camera Movement & Optics]
Focal length (e.g., 50mm anamorphic or 85mm cinema lens), camera path (slow dolly, locked tripod, handheld micro-drift, steadicam arc), depth of field, and shutter cadence (180-degree shutter / 1/48s motion blur).

[4. Lighting, Color & Texture]
Key/rim color temperatures (e.g., 3000K warm tungsten vs. cool cyan window bounce), atmospheric cues (rain streaks, drifting fog, dust motes), and surface/film texture.

[5. Native Stereo Audio & Dialogue Sync]
Specify environmental ambience, foley tied directly to visible actions (footsteps, cloth rustle, metallic click), and speech timbre. Keep diegetic soundscape distinct from non-diegetic music; never write contradictory cues like "no BGM" alongside "cinematic orchestral score".

[6. Retention & Exclusion Rules]
<Picture 1> and <Picture 2> provide identity and appearance only; ignore their original studio/white backgrounds and any extraneous text or labels.
<Picture 3> provides environment layout and spatial context only.
```

---

## 4. Critical Parameter Rules

### `ref_image_size`: `"match"` vs `"max"`
- **`"match"`** (12GB default): Resizes reference encodings to output resolution (`1280×720`). Essential for staying within 12 GB VRAM.
- **`"max"`** (Flagship default): Preserves up to **2048px** short-edge detail across denoising steps — significantly improves hands, fabrics, small props, and facial detail at `1344×768`.

### Frame Count (`length`) & H3 `17k + 5` Grid
MiniMax H3 outputs at **24 fps**, and current native ComfyUI `MiniMaxH3ReferenceToVideo` nodes round requested `length` upward to the **`17k + 5` temporal frame grid** (`22, 39, 56, 73, 90, 107, 124, 141, 158, 175, 192, 209, 226, 243, ...`).

| Input `length` | Nominal Duration | `17k + 5` Aligned Frames (Observed Grid) | Actual Duration @ 24 fps | Recommended Dialogue Budget | Target Hardware |
| :---: | :---: | :---: | :---: | :--- | :--- |
| `65` | ~2.7 s | `73` (`17×4 + 5`) | `3.042 s` | None or 1–3 word exclamation | 12 GB quick cut / seed check |
| `97` | ~4.0 s | `107` (`17×6 + 5`) *(verified)* | `4.458 s` | <= 6–8 English words (~14–18 Chinese chars) | 12 GB standard narrative shot |
| `161` | ~6.7 s | `175` (`17×10 + 5`) | `7.292 s` | 1 short sentence (~10–14 English words) | 24–40 GB GPU |
| `243` | ~10.1 s | `243` (`17×14 + 5`) | `10.125 s` | 1–2 natural sentences (~18–25 English words) | A100 80GB / Colab G4 96GB |

> **Always verify actual output frame count and duration with `ffprobe`** (`scripts/verify_output.py`), because `length` is an input parameter and may be rounded up to `17k + 5` by the node.

### `CFG = 1.0` & `ConditioningZeroOut`
- Default `cfg = 1.0` paired with **Node 11 (`ConditioningZeroOut`)** skips the unconditional forward pass and cuts sampling time in half.
- If a user raises `cfg > 1.0` to apply an explicit negative prompt:
  - **Do NOT** connect a plain `CLIPTextEncode` node to `KSampler.negative` (incompatible conditioning structure for MiniMax H3 Ref2VA).
  - Instead, duplicate `MiniMaxH3ReferenceToVideo` with the negative prompt and connect its `positive` output to `KSampler.negative`.

### Two-Stage Flagship Workflow & Seed Caveats
1. **Stage 1 — 8-Step Fast Draft**: Node 5 (`LoraLoader`) `strength_model = 1.0`, Node 12 (`KSampler`) `steps = 8`, `cfg = 1.0`. Validate `<Picture 1>`–`<Picture 6>` bindings, character likeness, pacing, and dialogue length cheaply.
2. **Stage 2 — 24-Step Master Render**: Node 5 `strength_model = 0.0`, Node 12 `steps = 24`, `cfg = 1.0`.
3. **Seed non-transferability**: Disabling the distilled Turbo LoRA and moving from `8` to `24` steps alters the denoising trajectory. Reusing a Stage 1 seed does **not** guarantee identical framing, motion, or lip-sync in Stage 2.
4. **Exact reproduction within the same mode**: Shipped workflows default to `control_after_generate = randomize`. To reproduce a specific clip under the **same model, LoRA strength, and step count**, pull the executed seed from ComfyUI History or MP4 metadata, enter it in Node 12, and set `control_after_generate = fixed`.
