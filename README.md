# LTX-2.5 (Full 16-bit BF16) on Google Colab G4 (RTX PRO 6000)

Generate short cinematic videos with **synchronized audio** from **2–3 reference/keyframe images** and a **6-part structured prompt** using [`Lightricks/LTX-2.5-Diffusers`](https://huggingface.co/Lightricks/LTX-2.5-Diffusers) at full `torch.bfloat16` precision on Google Colab's **G4 (NVIDIA RTX PRO 6000, 96 GB VRAM)** runtime.

---

## 1. Quick Start in Google Colab

1. **Upload the Notebook:** Open [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → select `LTX_2_5_BF16_MultiImage_Colab_G4.ipynb`.
2. **Select the G4 Runtime:** Go to **Runtime → Change runtime type → Hardware accelerator** and select **G4** (RTX PRO 6000, 96 GB VRAM).
3. **Accept the Gated Model License:**
   - Visit [`Lightricks/LTX-2.5-Diffusers`](https://huggingface.co/Lightricks/LTX-2.5-Diffusers) on Hugging Face while signed in.
   - Accept the **LTX-2.x Community License Agreement**.
4. **Add Your Hugging Face Token:**
   - Create a **Read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
   - In Colab, click the **Key (Secrets)** icon in the left sidebar → **Add new secret** → Name: `HF_TOKEN`, Value: your token → toggle **Notebook access** ON.
   - *(Alternatively, leave the secret unset and Cell 3 will prompt an interactive login.)*
5. **Run Cells 1–8 in Order:**
   - Cell 4 loads the full 16-bit (`torch.bfloat16`) pipeline (`distilled` by default, or `full` SFT weights from `transformer_full/`) plus the 2× latent upsampler.
   - Cell 5 lets you upload 2 or 3 images directly (or point to Google Drive paths / URLs) and previews the storyboard with latent frame indices.
   - Cell 6 provides a structured 6-part cinematic prompt builder.
   - Cells 7–8 run the two-stage generation and export an `.mp4` with synchronized audio plus a `.json` metadata file.

---

## 2. Resolution & Frame Count Quick Reference

LTX-2.5 requires Stage 1 dimensions divisible by **32** (so 2× Stage 2 is divisible by **64**) and `NUM_FRAMES` to follow **`8k + 1`**.

| Preset | Stage 1 Resolution | Stage 2 (2× Upscaled) | Aspect |
| :--- | :--- | :--- | :--- |
| Fast Cinema | `768 × 448` | `1536 × 896` | ~16:9 |
| Near-1080p Cinema *(default)* | `960 × 544` | `1920 × 1088` | ~16:9 |
| Vertical / Shorts | `544 × 960` | `1088 × 1920` | ~9:16 |

| `NUM_FRAMES` (`8k + 1`) | Duration @ 24 fps | Latent Frames (`8×` compression) |
| :--- | :--- | :--- |
| `97` | `4.00 s` | `13` (`0` to `12`) |
| `121` *(default)* | `5.00 s` | `16` (`0` to `15`) |
| `161` | `6.67 s` | `21` (`0` to `20`) |
| `193` | `8.00 s` | `25` (`0` to `24`) |
| `241` | `10.00 s` | `31` (`0` to `30`) |

### Multi-Image Latent Indexing (`LTX2VideoCondition`)
`LTX2VideoCondition.index` targets **latent** frame indices, not pixel frame numbers:
- **2 images (Start → End):** mapped to `index=0` and `index=-1` (final latent frame).
- **3 images (Start → Middle → End):** mapped to `index=0`, `index=latent_num_frames // 2`, and `index=-1`.

---

## 3. 6-Part Cinematic Prompt Checklist (Cell 6)

Write present-tense visual and audio prose aligned chronologically with your 2–3 images (~120–250 words total):

1. **Establish the shot:** Film genre, shot scale (e.g., *medium-wide*, *close-up*), lens/format (*35mm anamorphic*, *shallow depth of field*).
2. **Set the scene:** Lighting conditions, color palette, surface textures, and atmosphere/mood.
3. **Describe the action:** Core motion as a natural sequence flowing from Image 1 through Image 2/3.
4. **Define your character(s):** Age, hairstyle, clothing, distinguishing details, and emotions shown through physical cues (posture, breath, gaze, jaw tension).
5. **Identify camera movement(s):** When the camera shifts, how it moves (*slow dolly-in*, *handheld track*, *arc right*), and **what the subject/scene looks like when the move finishes**.
6. **Describe the audio:** Ambient bed, foley/SFX, music, and dialogue placed in `"quotation marks"` with language and accent specified (e.g., *Speaking in calm English with a soft British accent, she says, "It is finally done."*).


---

## 4. Blender 14s → LTX-2.5 `IC-LoRA-Layout-To-Render` (2 × 7s Workflow)

For exact forward pedaling and continuous 14-second drone trajectories without artifacts, build the 3D blockout locally in Blender (0 Colab credits) and render it in two chained 7-second halves:

1. **Generate the 14s Blender Layout locally on macOS (337 frames @ 24 fps, `960×544`):**
   ```bash
   /Applications/Blender.app/Contents/MacOS/Blender -b -P blender/build_bodensee_14s.py
   ```
   This outputs:
   - `blender_output/clip1_layout_7s.mp4` (frames `1..169`, `169 = 8×21 + 1`)
   - `blender_output/clip2_layout_7s.mp4` (frames `169..337`, `169` frames with shared handoff frame `169`)
   - `blender_output/full_layout_14s.mp4` & `blender_output/bodensee_14s_scene.blend`

2. **Render & Stitch in Google Colab (`LTX_2_5_Blender_LayoutToRender_2x7s.ipynb`):**
   - Uses `Lightricks/LTX-2.5` (distilled BF16) + `Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render`.
   - Runs at full 16-bit BF16 on **G4 (96 GB)** / **H100 (80 GB)**, or automatically switches to **`--quantization fp8`** on cheaper **A100 (40 GB)** / **L4 (24 GB)** GPUs.
   - Renders Clip 1 from `clip1_layout_7s.mp4` + `keyframes/frame_1_rear_chase.png`, extracts the final frame of Clip 1 to drive Clip 2 (`clip2_layout_7s.mp4`), and stitches both into `bodensee_final_14s.mp4`.
