"""A stand-in engine for trying the UI without a GPU (`--demo`). It applies simple filters."""

from __future__ import annotations

import threading
import time
from typing import Callable

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from engine import Cancelled, Report, target_size
from models import MODELS, model_defaults, resolve_quant


class DemoEngine:
    demo = True

    def __init__(self) -> None:
        self.key: str | None = None
        self.quant: str | None = None

    def gpu_info(self) -> dict:
        return {"name": "Demo mode (no GPU used)", "total_gb": 0, "free_gb": 0, "torch": None, "cuda": None}

    def status(self) -> dict:
        if self.key is None:
            return {"model": None}
        spec = MODELS[self.key]
        return {"model": self.key, "quant": self.quant, "placement": "demo", "lora": spec.lora is not None,
                "defaults": model_defaults(spec, True)}

    def unload(self) -> None:
        self.key = self.quant = None

    def ensure_loaded(self, key: str, quant: str, report: Report) -> None:
        spec = MODELS[key]
        quant = resolve_quant(spec, quant)
        if self.key == key and self.quant == quant:
            return
        for i in range(10):
            report(f"Downloading {spec.label}: {i * 0.5:.1f} / 5.0 GB (demo)", i / 10)
            time.sleep(0.15)
        report("Loading diffusion transformer… (demo)", None)
        time.sleep(0.5)
        self.key, self.quant = key, quant

    def edit(self, images: list[Image.Image], prompt: str, *, negative_prompt: str, steps: int | None,
             guidance: float | None, seed: int, megapixels: float,
             on_step: Callable[[int, int], None], cancel: threading.Event) -> Image.Image:
        spec = MODELS[self.key]
        total = steps or model_defaults(spec, True)["steps"] or 8
        for i in range(total):
            if cancel.is_set():
                raise Cancelled()
            time.sleep(0.2)
            on_step(i + 1, total)

        img = images[0].convert("RGB").resize(target_size(images[0].size, megapixels), Image.LANCZOS)
        p = prompt.lower()
        if any(w in p for w in ("black and white", "grayscale", "greyscale", "monochrome")):
            img = ImageOps.grayscale(img).convert("RGB")
        if "blur" in p:
            img = img.filter(ImageFilter.GaussianBlur(6))
        if "invert" in p:
            img = ImageOps.invert(img)
        if "mirror" in p or "flip" in p:
            img = ImageOps.mirror(img)
        if any(w in p for w in ("night", "dark")):
            img = ImageEnhance.Brightness(img).enhance(0.45)
        if any(w in p for w in ("vivid", "saturat", "colorful", "colourful")):
            img = ImageEnhance.Color(img).enhance(1.8)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, img.width, 28], fill=(0, 0, 0))
        draw.text((8, 8), f"DEMO seed {seed}: {prompt[:90]}", fill=(255, 255, 255))
        return img
