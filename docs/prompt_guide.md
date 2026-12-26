# 6-Slot Multi-Reference Prompting Guide for MiniMax H3 Ref2VA

Both workflows in this repository expose **6 native `LoadImage` reference slots** wired to `MiniMaxH3ReferenceToVideo`. This guide explains how slot tags work, how to structure prompts for maximum character/scene consistency, and how to tune key parameters (`ref_image_size`, frame count, stereo audio, and CFG).

---

## 1. Reference Slot-to-Tag Mapping

Each `LoadImage` node maps strictly by index to an inline `<Picture N>` tag inside the prompt of **Node 10 (`MiniMaxH3ReferenceToVideo`)**:

| Node ID | Node 10 Input Socket | Prompt Tag | Recommended Role |
| :---: | :--- | :---: | :--- |
| **Node 7** | `ref_images.ref_image_0` | `<Picture 1>` | Primary character / main hero subject |
| **Node 8** | `ref_images.ref_image_1` | `<Picture 2>` | Secondary character / key prop / ECU detail |
| **Node 9** | `ref_images.ref_image_2` | `<Picture 3>` | Primary scene environment / spatial layout |
| **Node 31** | `ref_images.ref_image_3` | `<Picture 4>` | Secondary camera angle / mood / lighting board |
| **Node 32** | `ref_images.ref_image_4` | `<Picture 5>` | Surface material / weather / texture anchor |
| **Node 33** | `ref_images.ref_image_5` | `<Picture 6>` | Micro detail / costume accent / emotional focus |

> **Using fewer than 6 images?** You do **not** need to fill all 6 slots. Pack active images **contiguously starting from Node 7 (`<Picture 1>`)** so `<Picture N>` tags stay aligned, replace the template placeholder filenames (`ref_01_character_a.png`–`ref_06_micro_detail.png`), **Mute (`Ctrl+M`)** or disconnect all unused `LoadImage` nodes (e.g., Nodes 31–33), and only reference the active `<Picture N>` tags in your prompt.
> **Never rename** the `ref_images.ref_image_0`–`5` sockets on Node 10.

---

## 2. Recommended 6-Module Cinematic Prompt Structure

MiniMax H3 responds best to concrete, film-director-style descriptions rather than vague buzzwords. Structure your prompt into six clear blocks:

```text
[1. Subject & Reference Bindings]
<Picture 1> is ... (character identity, age, clothing, posture).
<Picture 2> is ... (second character or hero prop).
The scene takes place inside the environment of <Picture 3>, matching the lighting mood of <Picture 4>.

[2. Shot Blocking & Timeline Action]
[Shot 1] Framing & start state. Describe concrete sequential beats from beginning -> mid-shot -> end beat.
If dialogue occurs, embed exact quoted speech with voice tone and language:
<Picture 1> pauses and speaks calmly in warm English: "Right on time."

[3. Camera Movement & Optics]
Lens focal length (e.g. 50mm anamorphic / 85mm cinema lens), camera path (slow dolly, handheld micro-drift, steadicam arc), depth of field, and shutter cadence (180-degree shutter / 1/48s motion blur).

[4. Lighting, Color & Texture]
Key/rim color temperatures (e.g. 3000K warm tungsten vs. cool cyan window bounce), atmosphere (rain streaks, drifting fog, dust motes), film texture.

[5. Native Stereo Audio & Dialogue Sync]
Specify environmental ambience, foley actions tied to visible motion (footsteps, cloth rustle, metallic click), and speech timbre. Distinguish diegetic soundscape from non-diegetic music (avoid contradictory instructions like "no BGM" + "cinematic score").

[6. Retention & Exclusion Rules]
<Picture 1> and <Picture 2> provide identity and appearance only; ignore their original studio/white backgrounds.
<Picture 3> provides environment layout and spatial context only.
```

---

## 3. Critical Technical Parameters

### `ref_image_size`: `"match"` vs `"max"`

- **`"match"` (12GB RTX 3060 default)**: Resizes reference encodings to match the output resolution (`1280×720`). Keeps VRAM comfortably under 12 GB with fast attention computation.
- **`"max"` (A100 / Colab G4 Flagship default)**: Preserves up to **2048px** short-edge reference detail across denoising steps — dramatically improves hands, clothing textures, small props, and facial fidelity at `1344×768`.

### Recommended Frame Counts (`24 fps`) & `17k+5` Grid Alignment

Native ComfyUI `MiniMaxH3ReferenceToVideo` nodes round requested input `length` values upward to the **`17k+5`** temporal frame grid. Always verify final output frame counts and durations with `ffprobe`:

| Input `length` | `17k+5` Output Frames / Duration (`24 fps`) | Nominal Duration | Best Use Case | Recommended Workflow |
| :---: | :---: | :---: | :--- | :--- |
| `65` | `73f` (`3.04s`) | ~2.7s | Fast cuts, reaction close-ups, quick seed checks | RTX 3060 12GB |
| `97` | `107f` (`4.46s`, *verified on ComfyUI `0.46.3`*) | ~4.0s | Standard narrative shots, short dialogue lines | RTX 3060 12GB |
| `161` | `175f` (`7.29s`) | ~6.7s | Medium action beats on 24GB–40GB GPUs | Mid/High VRAM |
| `243` | `243f` (`10.125s`, *exact grid match*) | ~10.1s | Long continuous cinema takes, multi-beat blocking | A100 80GB / Colab G4 96GB |

### `CFG = 1.0` & `ConditioningZeroOut`

- Both workflows default to `cfg = 1.0` paired with `ConditioningZeroOut` (Node 11), which skips the second unconditioned forward pass and **cuts sampling time in half**.
- **Important**: If you raise `cfg > 1.0` to use a real negative prompt, **do NOT connect a plain `CLIPTextEncode` node** directly to `KSampler.negative`. Instead, duplicate `MiniMaxH3ReferenceToVideo` with your negative prompt and wire its `positive` output to `KSampler.negative`.

---

## 4. Common Pitfalls to Avoid

1. **Unused or mismatched `<Picture N>` tags**: Every connected `LoadImage` should have a clear role in the prompt; don't reference `<Picture 4>` if Node 31 is muted/disconnected.
2. **Over-packing dialogue into short clips**: Keep spoken lines under ~6–8 words for `97f` (4.0s) clips; reserve multi-clause lines for `243f` (10.1s) shots.
3. **Leaving studio backgrounds unexcluded**: When feeding turnaround sheets or character sheets as `<Picture 1>`, always add *"provide character identity and appearance only; ignore original background"*.
4. **Consecutive 12GB runs without cooldown**: On 12 GB GPUs, allow ComfyUI to flush VRAM between queued shots (or enable `--lowvram` / short cooldowns in batch scripts) to prevent allocator fragmentation.
