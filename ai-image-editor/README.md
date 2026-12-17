# Local AI Image Editor

Edit a photo by describing the change in plain English, for example *"swap out my jeans for khaki
shorts"*, *"give me a black leather jacket"* or *"replace the background with a beach at sunset"*.
Everything runs on your own NVIDIA GPU, using free open-weight models through Hugging Face
`diffusers`.

It is built for **realistic edits of real photos, especially of people**:

- The result keeps your photo's **full resolution**. Only the part that changed is replaced; your
  face, hands, background and everything else the instruction did not mention stay pixel-for-pixel
  identical to the original.
- When the change is local (clothes, hair, an object), the editor first takes a quick look to find
  what changes, then **zooms in and edits that area again at the model's full resolution**, so new
  fabric, skin and edges are sharp instead of stretched up from a small picture.
- The new part gets the same **colour balance and film grain** as the rest of the photo, so it does
  not look pasted on or plastic.

Other points:

- No account, no API key, no cloud. Your images and instructions never leave your PC. The only
  network use is downloading the models from Hugging Face (and checking them for updates).
- The app adds no content filter, safety checker, watermark or prompt rewriting. (The models were
  still trained by their makers, so some subjects may just come out poorly.)
- Built for an **RTX 5070 Ti (16 GB)**. It works on other NVIDIA cards with 12 GB or more of VRAM.

## Requirements

| | |
|---|---|
| GPU | NVIDIA with 16 GB VRAM (12 GB works with FLUX.2 klein). RTX 50-series is supported. |
| Driver | Recent NVIDIA driver: 570 or newer, 580+ preferred |
| Python | 3.12 from [python.org](https://www.python.org/downloads/). Tick **"Add python.exe to PATH"** when installing |
| RAM | 32 GB recommended |
| Disk | ~5 GB for the software, plus 16–59 GB per model (downloaded on first use) |

## Install and run

**Windows**

1. Get this `ai-image-editor` folder onto your PC (clone the repo, or download it as a ZIP from GitHub).
2. Double-click **`setup.bat`**. It creates a private Python environment in `.venv` and installs
   a CUDA build of PyTorch that supports RTX 50-series cards, plus the other libraries (about 5 GB).
3. Double-click **`start.bat`**. Your browser opens at <http://127.0.0.1:7860>.

**Linux / WSL2:** `./setup.sh`, then `./start.sh`.

The first edit downloads the model. The default model is about 59 GB, and the page shows download
progress. Later starts only load it from disk.

## Using it

1. Drop, paste (Ctrl+V) or click to choose a photo.
2. Write what you want changed and press **Edit photo** (or Ctrl+Enter).
3. Use **Hold to compare** to see the before photo, **Keep editing this** to make the result your new
   starting photo, and **Download** to save it. Every result is also saved to `outputs/`, with the
   instruction, seed and settings stored in the PNG metadata.

**Fast or Best quality** (Qwen-Image-Edit-2511):

- **Best quality** (default) runs the full model for 30 steps with a photorealism negative prompt.
  This gives the most realistic skin, fabric and lighting. Expect a few minutes per edit on a
  5070 Ti (a rough estimate; it depends on the photo and settings).
- **Fast** runs a 4-step distilled version (the
  [Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning)) in a fraction of
  the time. Use it to try out wording. Its results look smoother and less photographic, so switch to
  Best for the version you keep.

**Paint area to change** (optional): paint over what should change, for example the jeans. Nothing
outside the painted area can change, and the painted part is edited at higher resolution. Use this
when the editor changes too much, or something you did not want changed.

Other options:

- **Keep the rest of the photo untouched** (on by default): blends only the changed area into your
  full-resolution original. Turn it off for whole-picture changes the editor might not detect (it
  already keeps the whole result when more than half the picture changes, such as "make it night").
- **Apply each line as a separate edit:** write several instructions, one per line, and they run in
  order, each on the previous result. Without it, all the text is sent as one instruction (models
  handle "do A and B" well, and one pass loses less detail).
- **Extra images:** add up to 2–3 reference images and refer to them by number: *"put the jacket from
  image 2 on the man in image 1"*.
- **Settings:** model; the photorealism hint added to instructions; zooming in on the changed area;
  precision (4-bit / 8-bit / full); model resolution; steps; guidance; seed; and a negative prompt
  (Qwen models). Leave steps and guidance blank to use the recommended values.

### Tips for realistic edits of people

- Start from a sharp, well-lit photo. The model matches the photo's lighting, so a dark or blurry
  photo gives a dark or blurry edit.
- Say exactly what changes and what it becomes: *"Replace my jeans with knee-length khaki chino
  shorts. Keep my legs, shoes, pose and the background the same."*
- Describe the material and fit ("faded denim", "loose linen", "fitted black cotton"). It helps the
  model render believable folds and texture.
- If a result is close but not right, press Edit again for a new seed, or use **Use last** seed and
  adjust the wording.
- If something else changed too (a hand, the shoes), paint over only the area that should change and
  run it again.
- Whatever the model leaves alone, your face included, is copied from the original photo, so it
  cannot drift. To change the face itself, mention it in the instruction.

## Models

You can switch models in **Settings**. Only one model is in memory at a time.

| Model | Notes | License | Download |
|---|---|---|---|
| **Qwen-Image-Edit-2511** (default, recommended for people) | The best open editor for keeping faces, bodies and clothing consistent. The 20B model runs in 4-bit. On 16 GB the text encoder and transformer take turns on the GPU. | Apache-2.0 | ~59 GB |
| **Qwen-Image-2.1** | Newest Qwen image model: one 7B model for editing and generation, with multi-image editing. Fits entirely on the GPU in 4-bit. | Qwen Research (non-commercial) | ~31 GB |
| **FLUX.2 [klein] 4B** | Fastest: a 4-step model running in full precision. Less precise on complex instructions. | Apache-2.0 | ~16 GB |
| **FLUX.2 [klein] 9B** | Larger 4-step FLUX model, run in 4-bit. | FLUX non-commercial | ~35 GB |

**FLUX.2 [klein] 9B is gated.** Open <https://huggingface.co/black-forest-labs/FLUX.2-klein-9B>
while logged in to Hugging Face, accept the license, create a *read* token at
<https://huggingface.co/settings/tokens>, then run this once from the `ai-image-editor` folder:

```
.venv\Scripts\hf auth login        (Windows)
.venv/bin/hf auth login            (Linux)
```

## Command-line options

Pass these to `start.bat` / `start.sh` (or `python server.py`):

| Option | What it does |
|---|---|
| `--host 0.0.0.0` | Make the editor reachable from other devices on your network, such as your phone. There is no login, so only do this on a network you trust. |
| `--port 7860` | Change the port. |
| `--preload` | Load the default model at startup instead of on the first edit. `--preload flux2-klein-4b` loads another one. |
| `--reserve-gb 3.5` | VRAM kept free for the computation itself when deciding what fits on the GPU. Raise it if you get out-of-memory errors. |
| `--offload auto` | `gpu` keeps everything on the GPU, `model` swaps whole parts to RAM between steps, and `group` streams layers from RAM (slow, fits anything). |
| `--outputs PATH` | Where results are saved. |
| `--demo` | Try the interface without a GPU. Instead of AI edits it applies simple filters and draws a placeholder box, so the results look nothing like the real thing. |
| `--no-browser` | Don't open a browser tab at startup. |

## Where things are stored

- **Models** go in the Hugging Face cache: `%USERPROFILE%\.cache\huggingface\hub` on Windows,
  `~/.cache/huggingface/hub` on Linux. To keep them on another drive, set the `HF_HOME` environment
  variable (for example `D:\hf`) before running setup and start. To remove a model, delete its
  `models--…` folder.
- **Results** go in `outputs/` next to `server.py`.

## Troubleshooting

- **"PyTorch cannot see a CUDA GPU":** update the NVIDIA driver, reboot, and run setup again. To
  force a PyTorch reinstall, run `.venv\Scripts\python install_torch.py --force` (Windows) or
  `.venv/bin/python install_torch.py --force` (Linux).
- **Out of GPU memory:** choose a lower model resolution or the 4-bit precision setting, close games
  or other apps that use the GPU, or start with `--reserve-gb 5`.
- **The edit changed something it should not have:** paint over the area that should change.
- **"The model didn't change anything visible":** reword the instruction to be more specific, or try
  another seed.
- **Status says "speed-up LoRA failed":** the Lightning LoRA could not be downloaded or applied, so
  Fast runs 20 full-model steps instead of 4. Best is unaffected. The console window shows the reason.
- **Hugging Face prints a warning about symlinks on Windows:** this is harmless. Turning on
  Windows Developer Mode makes it go away.
- **Anything else:** the console window that `start.bat` opened shows the full error.

## How it works

`server.py` is a small FastAPI server that serves the page in `static/` and runs one edit at a time
on the GPU. `engine.py` downloads only the files each pipeline needs, quantizes the large parts to
4-bit with bitsandbytes while loading, loads the speed-up LoRA (switched on only for Fast), and
then decides where things go. If the whole model fits in VRAM it stays there; otherwise the text
encoder and the diffusion transformer take turns on the GPU. `models.py` lists the models and their
settings, so you can add another diffusers editing pipeline there.

Editing models redraw the whole picture at about 1 megapixel, which on its own would lose detail and
subtly change everything. `compose.py` fixes that:

1. It lines up the model's output with the original, undoing small shifts, and finds the pixels
   that really changed.
2. It corrects any colour drift using the untouched area.
3. It grows and feathers that area, scales the edit up to full resolution, adds grain to match the
   photo, and blends only that area into the original.

For a local change, `server.py` then crops around that area and runs the edit again on the crop
(the zoom-in pass), so the model spends its full resolution there.

Model licenses still apply to what you make: Apache-2.0 for Qwen-Image-Edit-2511 and klein 4B, and
non-commercial for Qwen-Image-2.1 and klein 9B.
