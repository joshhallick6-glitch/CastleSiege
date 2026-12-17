"""Local web app for instruction-based image editing on your own GPU.

    python server.py            # then open http://127.0.0.1:7860
    python server.py --help     # options
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import queue
import random
import re
import threading
import time
import traceback
import uuid
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, PngImagePlugin

from compose import composite, crop_box_for, grow_mask
from models import DEFAULT_MODEL, MODELS, QUANT_MODES, model_defaults

HERE = Path(__file__).resolve().parent
log = logging.getLogger("editor")

MAX_UPLOAD_BYTES = 60 * 1024 * 1024
MAX_INPUT_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS * 2
THUMB_SIZE = 320

# Added to instructions when the realism helper is on. Worded so it never fights the instruction.
REALISM_HINT = (
    "Make the result look like a real, unedited photograph that matches the original's lighting, "
    "colours, sharpness and grain, and leave everything the instruction does not mention unchanged."
)

# Zooming in: after a quick pass shows the change is local (jeans, a shirt, hair), the area is edited
# again on its own so the model spends its full resolution there instead of on the whole photo.
ZOOM_MAX_AREA = 0.55  # only when the crop is at most this share of the photo...
ZOOM_MIN_GAIN = 1.3  # ...and gives at least this much more detail than editing the whole photo
ZOOM_GROW = 0.03  # widen the quick pass's change area by this share of the photo before zooming in


@dataclass
class Job:
    id: str
    kind: str  # "edit" | "unload"
    model: str = DEFAULT_MODEL
    quant: str = "auto"
    images: list[Image.Image] = field(default_factory=list)
    instructions: list[str] = field(default_factory=list)
    mask: Image.Image | None = None  # "L", size of images[0]; white = may change
    preset: str = "best"
    keep_untouched: bool = True
    realism: bool = True
    zoom: bool = True
    negative_prompt: str = ""
    steps: int | None = None
    guidance: float | None = None
    seed: int = 0
    megapixels: float = 1.0
    state: str = "queued"  # queued, loading, running, done, error, cancelled
    message: str = "Waiting…"
    fraction: float | None = None
    step: int = 0
    total_steps: int = 0
    part: int = 0  # index of the instruction being applied in step-by-step mode
    results: list[dict] = field(default_factory=list)
    error: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event)

    def public(self) -> dict:
        return {
            "id": self.id,
            "state": self.state,
            "message": self.message,
            "fraction": self.fraction,
            "step": self.step,
            "total_steps": self.total_steps,
            "part": self.part,
            "parts": len(self.instructions),
            "results": self.results,
            "error": self.error,
            "seed": self.seed,
            "elapsed": round((self.finished or time.time()) - (self.started or time.time()), 1),
        }


class Worker:
    """Runs jobs one at a time on the GPU."""

    def __init__(self, engine, outputs: Path):
        self.engine = engine
        self.outputs = outputs
        self.jobs: dict[str, Job] = {}
        self.queue: queue.Queue[Job] = queue.Queue()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True, name="gpu-worker")
        self.thread.start()

    def submit(self, job: Job) -> Job:
        with self.lock:
            # Forget finished jobs older than an hour.
            cutoff = time.time() - 3600
            for k in [k for k, j in self.jobs.items() if j.finished and j.finished < cutoff]:
                del self.jobs[k]
            self.jobs[job.id] = job
        self.queue.put(job)
        return job

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self.jobs.get(job_id)

    def _run(self) -> None:
        while True:
            job = self.queue.get()
            if job.cancel.is_set():
                job.state, job.message, job.finished = "cancelled", "Cancelled", time.time()
                continue
            job.started = time.time()
            try:
                if job.kind == "unload":
                    self.engine.unload()
                    job.state, job.message = "done", "Model unloaded"
                elif job.kind == "load":
                    job.state = "loading"
                    self.engine.ensure_loaded(job.model, job.quant, self._reporter(job))
                    job.state, job.message = "done", "Model loaded"
                else:
                    self._edit(job)
            except Exception as e:  # noqa: BLE001 - every failure is reported to the UI
                from engine import Cancelled, UserError

                if isinstance(e, Cancelled) or job.cancel.is_set():
                    job.state, job.message = "cancelled", "Cancelled"
                else:
                    if not isinstance(e, UserError):
                        traceback.print_exc()
                    job.state = "error"
                    job.error = str(e) or e.__class__.__name__
                    job.message = "Failed"
            finally:
                job.finished = time.time()
                job.images, job.mask = [], None  # free memory

    @staticmethod
    def _reporter(job: Job):
        def report(message: str, fraction: float | None) -> None:
            job.message, job.fraction = message, fraction
            if fraction is None:  # download ticks would flood the console
                log.info("%s", message)

        return report

    def _edit(self, job: Job) -> None:
        from engine import Cancelled

        job.state = "loading"
        report = self._reporter(job)
        report("Preparing model…", None)
        self.engine.ensure_loaded(job.model, job.quant, report)
        if job.cancel.is_set():
            raise Cancelled()

        job.state = "running"
        current = job.images[0]
        n = len(job.instructions)
        for i, instruction in enumerate(job.instructions):
            job.part = i
            prefix = f"Instruction {i + 1}/{n}: " if n > 1 else ""
            prompt = instruction.strip()
            if job.realism:
                prompt = prompt.rstrip(".!") + ". " + REALISM_HINT
            t0 = time.time()
            result, zoom = self._apply(job, current, prompt, prefix)
            job.results.append(self._save(job, result, instruction, i, time.time() - t0, zoom))
            current = result.image
        job.state, job.message, job.fraction = "done", "Done", 1.0

    def _apply(self, job: Job, current: Image.Image, prompt: str, prefix: str):
        """Apply one instruction. Returns the composite and how much it zoomed in (None if it didn't)."""
        final = {"preset": job.preset, "steps": job.steps, "guidance": job.guidance}
        if job.mask is not None:
            # Painted area: edit a crop around it, so the model spends its ~1 megapixel there.
            box = crop_box_for(job.mask)
            return self._pass(job, current, prompt, box=box, allowed=job.mask, label=prefix, **final), None
        if not (job.keep_untouched and job.zoom) or self._zoom_gain(job, current, None) < ZOOM_MIN_GAIN:
            return self._pass(job, current, prompt, box=None, allowed=None, label=prefix, **final), None

        # Quick pass over the whole photo to find out what the instruction changes.
        quick = "fast"
        same = quick == job.preset
        first = self._pass(job, current, prompt, box=None, allowed=None, preset=quick,
                           steps=job.steps if same else None, guidance=job.guidance if same else None,
                           label=prefix + ("" if same else "quick look, "))
        if first.mode == "composited" and first.area is not None:
            area = grow_mask(first.area, ZOOM_GROW)
            box = crop_box_for(area, pad=0.2, min_side=0.3)
            if box:
                share = (box[2] - box[0]) * (box[3] - box[1]) / (current.width * current.height)
                gain = self._zoom_gain(job, current, box)
                if share <= ZOOM_MAX_AREA and gain >= ZOOM_MIN_GAIN:
                    result = self._pass(job, current, prompt, box=box, allowed=area,
                                        label=prefix + f"close-up ({gain:.1f}× detail), ", **final)
                    if result.mode != "unchanged":
                        return result, gain
        if same:
            return first, None
        # The change covers most of the photo: render the whole photo with the chosen quality.
        return self._pass(job, current, prompt, box=None, allowed=None, label=prefix, **final), None

    @staticmethod
    def _zoom_gain(job: Job, current: Image.Image, box) -> float:
        """How many times more detail editing `box` gets than editing the whole photo."""
        from engine import target_size

        W, H = current.size
        full = target_size((W, H), job.megapixels)
        whole = W / full[0]  # photo pixels per model pixel when editing the whole photo
        if box is None:
            return whole
        bw, bh = box[2] - box[0], box[3] - box[1]
        crop = target_size((bw, bh), job.megapixels)
        return whole / max(1.0, bw / crop[0])

    def _pass(self, job: Job, current: Image.Image, prompt: str, *, box, allowed, preset: str,
              steps: int | None, guidance: float | None, label: str):
        from engine import target_size

        region = current.crop(box) if box else current
        size = target_size(region.size, job.megapixels)
        job.step, job.total_steps, job.fraction = 0, 0, 0.0
        job.message = f"{label}starting…"

        def on_step(step: int, total: int) -> None:
            job.step, job.total_steps = step, total
            job.fraction = step / total if total else None
            job.message = f"{label}step {step} / {total}"

        edited = self.engine.edit(
            [region.resize(size, Image.LANCZOS), *job.images[1:]],
            prompt,
            preset=preset,
            negative_prompt=job.negative_prompt,
            steps=steps,
            guidance=guidance,
            seed=job.seed,
            size=size,
            on_step=on_step,
            cancel=job.cancel,
        )
        job.message = "Blending the edit into your photo…"
        return composite(current, edited, box=box, allowed=allowed, keep_untouched=job.keep_untouched)

    def _save(self, job: Job, result, instruction: str, index: int, seconds: float, zoom: float | None) -> dict:
        image = result.image
        self.outputs.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}_{job.id[:6]}_{index + 1}.png"
        meta = PngImagePlugin.PngInfo()
        status = self.engine.status()
        info = {
            "instruction": instruction,
            "model": job.model,
            "preset": job.preset,
            "precision": status.get("quant") or job.quant,
            "seed": str(job.seed),
            "steps": str(job.steps or "auto"),
            "changed": f"{result.changed:.4f}",
            "zoom": f"{zoom:.2f}" if zoom else "none",
            "mode": result.mode,
        }
        for k, v in info.items():
            meta.add_text(f"editor:{k}", v)
        image.save(self.outputs / name, pnginfo=meta, compress_level=4)
        self._thumb(image, name)
        return {
            "url": f"/outputs/{name}",
            "thumb": f"/outputs/thumbs/{name}.jpg",
            "name": name,
            "instruction": instruction,
            "width": image.width,
            "height": image.height,
            "seed": job.seed,
            "seconds": round(seconds, 1),
            "changed": round(result.changed, 4),
            "mode": result.mode,
            "zoom": round(zoom, 1) if zoom else None,
        }

    def _thumb(self, image: Image.Image, name: str) -> Path:
        thumbs = self.outputs / "thumbs"
        thumbs.mkdir(parents=True, exist_ok=True)
        t = image.convert("RGB")
        t.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
        path = thumbs / f"{name}.jpg"
        t.save(path, quality=85)
        return path


def _num(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def read_upload(data: bytes, label: str) -> Image.Image:
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{label} is larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        if img.width * img.height > MAX_INPUT_PIXELS:
            raise HTTPException(400, f"{label} is too large ({img.width}x{img.height})")
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, img)
        return img.convert("RGB")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not read {label}. Use a JPG, PNG or WebP file.") from e


def split_instructions(text: str, step_by_step: bool) -> list[str]:
    text = text.strip()
    if not step_by_step:
        return [text]
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if line:
            lines.append(line)
    return lines


def create_app(worker: Worker, outputs: Path) -> FastAPI:
    app = FastAPI(title="Local AI Image Editor", docs_url=None, redoc_url=None)
    outputs.mkdir(parents=True, exist_ok=True)
    app.mount("/outputs", StaticFiles(directory=outputs), name="outputs")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    @app.get("/")
    def index():
        return FileResponse(HERE / "static" / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/info")
    def info():
        engine = worker.engine
        return {
            "demo": engine.demo,
            "gpu": engine.gpu_info(),
            "loaded": engine.status(),
            "default_model": DEFAULT_MODEL,
            "quant_modes": QUANT_MODES,
            "models": [
                {
                    "key": m.key,
                    "label": m.label,
                    "repo": m.repo,
                    "description": m.description,
                    "license": m.license,
                    "download": m.download,
                    "supports_negative": m.supports_negative,
                    "max_refs": m.max_refs,
                    "gated": m.gated,
                    "speedup_lora": m.lora is not None,
                    "has_best": m.best is not None,
                    "defaults": model_defaults(m),
                }
                for m in MODELS.values()
            ],
        }

    @app.post("/api/jobs")
    async def create_job(
        image: UploadFile = File(...),
        refs: list[UploadFile] = File(default=[]),
        mask: UploadFile | None = File(None),
        instructions: str = Form(...),
        step_by_step: bool = Form(False),
        preset: str = Form("best"),
        keep_untouched: bool = Form(True),
        realism: bool = Form(True),
        zoom: bool = Form(True),
        model: str = Form(DEFAULT_MODEL),
        quant: str = Form("auto"),
        negative_prompt: str = Form(""),
        steps: str = Form(""),
        guidance: str = Form(""),
        seed: str = Form(""),
        megapixels: float = Form(1.0),
    ):
        if model not in MODELS:
            raise HTTPException(400, f"Unknown model {model}")
        if quant not in QUANT_MODES:
            raise HTTPException(400, f"Unknown precision mode {quant}")
        if preset not in ("fast", "best"):
            raise HTTPException(400, f"Unknown preset {preset}")
        parts = split_instructions(instructions, step_by_step)
        if not parts or not parts[0]:
            raise HTTPException(400, "Write an instruction first")
        if len(parts) > 20:
            raise HTTPException(400, "At most 20 instructions in step-by-step mode")
        spec = MODELS[model]
        if spec.best is None:
            preset = "fast"  # this model has a single setting
        if len(refs) > spec.max_refs:
            raise HTTPException(400, f"{spec.label} takes at most {spec.max_refs} reference images")

        images = [read_upload(await image.read(), "the image")]
        for i, ref in enumerate(refs):
            images.append(read_upload(await ref.read(), f"reference image {i + 1}"))
        mask_image = None
        if mask is not None:
            data = await mask.read()
            if data:
                try:
                    m = Image.open(io.BytesIO(data)).convert("L").resize(images[0].size, Image.BILINEAR)
                except Exception:
                    raise HTTPException(400, "Could not read the painted area") from None
                if m.getbbox() is not None:
                    mask_image = m

        def opt_int(v: str, lo: int, hi: int, name: str) -> int | None:
            if not v.strip():
                return None
            try:
                x = int(v)
            except ValueError:
                raise HTTPException(400, f"{name} must be a whole number") from None
            if not lo <= x <= hi:
                raise HTTPException(400, f"{name} must be between {lo} and {hi}")
            return x

        guidance_value = None
        if guidance.strip():
            try:
                guidance_value = float(guidance)
            except ValueError:
                raise HTTPException(400, "Guidance must be a number") from None
            if not 0 <= guidance_value <= 20:
                raise HTTPException(400, "Guidance must be between 0 and 20")

        seed_value = opt_int(seed, -1, 2**32 - 1, "Seed")
        if seed_value is None or seed_value < 0:
            seed_value = random.randint(0, 2**32 - 1)

        job = Job(
            id=uuid.uuid4().hex,
            kind="edit",
            model=model,
            quant=quant,
            images=images,
            mask=mask_image,
            preset=preset,
            keep_untouched=keep_untouched,
            realism=realism,
            zoom=zoom,
            instructions=parts,
            negative_prompt=negative_prompt,
            steps=opt_int(steps, 1, 150, "Steps"),
            guidance=guidance_value,
            seed=seed_value,
            megapixels=min(max(megapixels, 0.25), 2.0),
        )
        worker.submit(job)
        return job.public()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = worker.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job")
        return job.public()

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        job = worker.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job")
        job.cancel.set()
        if job.state in ("queued", "loading", "running"):
            job.message = "Cancelling…"
        return job.public()

    @app.post("/api/unload")
    def unload():
        job = worker.submit(Job(id=uuid.uuid4().hex, kind="unload"))
        return job.public()

    @app.get("/api/history")
    def history(limit: int = 40):
        files = sorted(outputs.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)[: max(1, min(limit, 200))]
        items = []
        for p in files:
            try:
                with Image.open(p) as im:
                    text = getattr(im, "text", {}) or {}
                    if not (outputs / "thumbs" / f"{p.name}.jpg").exists():
                        worker._thumb(im, p.name)
                    items.append({
                        "url": f"/outputs/{p.name}",
                        "thumb": f"/outputs/thumbs/{p.name}.jpg",
                        "name": p.name,
                        "instruction": text.get("editor:instruction", ""),
                        "seed": text.get("editor:seed"),
                        "width": im.width,
                        "height": im.height,
                        "mode": text.get("editor:mode"),
                        "changed": _num(text.get("editor:changed")),
                        "zoom": round(z, 1) if (z := _num(text.get("editor:zoom"))) else None,
                    })
            except Exception:
                continue
        return items

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Local AI image editor")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to open it to your local network")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--outputs", default=str(HERE / "outputs"), help="where edited images are saved")
    parser.add_argument("--offload", choices=["auto", "gpu", "model", "group"], default="auto",
                        help="auto: keep everything on the GPU when it fits, otherwise swap parts to RAM")
    parser.add_argument("--reserve-gb", type=float, default=3.5,
                        help="VRAM left free for activations when deciding what fits on the GPU")
    parser.add_argument("--preload", nargs="?", const=DEFAULT_MODEL, choices=list(MODELS),
                        help="load a model at startup instead of on the first edit")
    parser.add_argument("--demo", action="store_true", help="try the UI without a GPU (applies simple filters)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    if args.demo:
        from demo import DemoEngine

        engine = DemoEngine()
    else:
        from engine import Engine

        engine = Engine(offload=args.offload, reserve_gb=args.reserve_gb)
        log.info("GPU: %s", engine.gpu_info())

    outputs = Path(args.outputs)
    worker = Worker(engine, outputs)
    app = create_app(worker, outputs)

    if args.preload:
        worker.submit(Job(id="preload", kind="load", model=args.preload))

    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    print(f"\n  Image editor running at {url}\n  Edited images are saved in {outputs}\n")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
