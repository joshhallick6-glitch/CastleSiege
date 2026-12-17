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

from models import DEFAULT_MODEL, MODELS, QUANT_MODES, model_defaults

HERE = Path(__file__).resolve().parent
log = logging.getLogger("editor")

MAX_UPLOAD_BYTES = 60 * 1024 * 1024
MAX_INPUT_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS * 2


@dataclass
class Job:
    id: str
    kind: str  # "edit" | "unload"
    model: str = DEFAULT_MODEL
    quant: str = "auto"
    images: list[Image.Image] = field(default_factory=list)
    instructions: list[str] = field(default_factory=list)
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
                job.images = []  # free memory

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
        refs = job.images[1:]
        n = len(job.instructions)
        for i, instruction in enumerate(job.instructions):
            job.part = i
            job.step, job.total_steps, job.fraction = 0, 0, 0.0
            job.message = f"Editing ({i + 1}/{n})…" if n > 1 else "Editing…"

            def on_step(step: int, total: int) -> None:
                job.step, job.total_steps = step, total
                job.fraction = step / total if total else None
                prefix = f"Instruction {i + 1}/{n}: " if n > 1 else ""
                job.message = f"{prefix}step {step} / {total}"

            t0 = time.time()
            image = self.engine.edit(
                [current, *refs],
                instruction,
                negative_prompt=job.negative_prompt,
                steps=job.steps,
                guidance=job.guidance,
                seed=job.seed,
                megapixels=job.megapixels,
                on_step=on_step,
                cancel=job.cancel,
            )
            job.results.append(self._save(job, image, instruction, i, time.time() - t0))
            current = image.convert("RGB")
        job.state, job.message, job.fraction = "done", "Done", 1.0

    def _save(self, job: Job, image: Image.Image, instruction: str, index: int, seconds: float) -> dict:
        self.outputs.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}_{job.id[:6]}_{index + 1}.png"
        meta = PngImagePlugin.PngInfo()
        status = self.engine.status()
        info = {
            "instruction": instruction,
            "model": job.model,
            "quant": status.get("quant") or job.quant,
            "seed": str(job.seed),
            "steps": str(job.steps or (status.get("defaults") or {}).get("steps") or "auto"),
        }
        for k, v in info.items():
            meta.add_text(f"editor:{k}", v)
        image.save(self.outputs / name, pnginfo=meta)
        return {
            "url": f"/outputs/{name}",
            "name": name,
            "instruction": instruction,
            "width": image.width,
            "height": image.height,
            "seed": job.seed,
            "seconds": round(seconds, 1),
        }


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
                    "defaults": model_defaults(m),
                }
                for m in MODELS.values()
            ],
        }

    @app.post("/api/jobs")
    async def create_job(
        image: UploadFile = File(...),
        refs: list[UploadFile] = File(default=[]),
        instructions: str = Form(...),
        step_by_step: bool = Form(False),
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
            raise HTTPException(400, f"Unknown quality mode {quant}")
        parts = split_instructions(instructions, step_by_step)
        if not parts or not parts[0]:
            raise HTTPException(400, "Write an instruction first")
        if len(parts) > 20:
            raise HTTPException(400, "At most 20 instructions in step-by-step mode")
        spec = MODELS[model]
        if len(refs) > spec.max_refs:
            raise HTTPException(400, f"{spec.label} takes at most {spec.max_refs} reference images")

        images = [read_upload(await image.read(), "the image")]
        for i, ref in enumerate(refs):
            images.append(read_upload(await ref.read(), f"reference image {i + 1}"))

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
                    items.append({
                        "url": f"/outputs/{p.name}",
                        "name": p.name,
                        "instruction": text.get("editor:instruction", ""),
                        "seed": text.get("editor:seed"),
                        "width": im.width,
                        "height": im.height,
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
