"""Downloads, loads and runs the editing models on the local NVIDIA GPU."""

from __future__ import annotations

import fnmatch
import gc
import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Callable

from PIL import Image

from models import MODELS, ModelSpec, get_preset, model_defaults, resolve_quant

log = logging.getLogger("editor.engine")

GiB = 1024**3

# Steers the full-quality (guided) mode away from the usual tells of generated photos.
PHOTO_NEGATIVE = (
    "cartoon, anime, illustration, painting, CGI, 3d render, plastic skin, waxy skin, airbrushed, "
    "oversmoothed, blurry, low quality, jpeg artifacts, deformed, bad anatomy, extra fingers, extra limbs"
)

# Files never needed by the diffusers pipelines (other formats, docs).
IGNORE_PATTERNS = ["*.bin", "*.pt", "*.pth", "*.ckpt", "*.msgpack", "*.onnx", "*.gguf", "*.h5", "*.md", "*.png", "*.jpg"]

Report = Callable[[str, float | None], None]  # (message, fraction 0..1 or None)


class Cancelled(Exception):
    pass


class UserError(Exception):
    """An error whose message is shown to the user as is."""


def target_size(size: tuple[int, int], megapixels: float, multiple: int = 32) -> tuple[int, int]:
    """Output size with the input's aspect ratio and about `megapixels` pixels."""
    w, h = size
    area = megapixels * 1024 * 1024
    ratio = w / h
    tw = math.sqrt(area * ratio)
    th = tw / ratio
    tw = max(multiple, int(round(tw / multiple)) * multiple)
    th = max(multiple, int(round(th / multiple)) * multiple)
    return tw, th


def _matches(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def _tree_bytes(path: Path) -> int:
    """Bytes of the regular files under path. Symlinks are skipped so each file counts once
    (Linux caches symlink snapshots to blobs; Windows without symlinks moves files instead)."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            if not os.path.islink(os.path.join(root, name)):
                total += st.st_size
    return total


def download_repo(repo: str, report: Report, label: str) -> str:
    """Download only the pipeline folders of a diffusers repo; returns the local snapshot path."""
    from huggingface_hub import HfApi, constants, hf_hub_download, snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    def friendly(e: Exception) -> Exception:
        if isinstance(e, GatedRepoError):
            return UserError(
                f"{repo} is gated. Open https://huggingface.co/{repo} while logged in, accept the "
                "license, then run `hf auth login` (see README) and try again."
            )
        if isinstance(e, RepositoryNotFoundError):
            return UserError(
                f"Hugging Face says {repo} does not exist or needs a login. If it is gated, accept its "
                "license on the website and run `hf auth login`."
            )
        return e

    report(f"Checking {label} files…", None)
    try:
        index_path = hf_hub_download(repo, "model_index.json")
    except (GatedRepoError, RepositoryNotFoundError) as e:
        raise friendly(e) from e
    except Exception as e:  # offline: use the cache if the model is already there
        log.warning("Could not reach Hugging Face (%s); trying the local cache.", e)
        try:
            return snapshot_download(repo, local_files_only=True)
        except Exception:
            raise UserError(f"Could not download {repo} and it is not in the local cache: {e}") from e

    index = json.loads(Path(index_path).read_text(encoding="utf-8"))
    components = [
        k for k, v in index.items() if not k.startswith("_") and isinstance(v, (list, tuple)) and len(v) == 2 and v[0]
    ]
    allow = ["model_index.json"] + [f"{c}/*" for c in components]

    total = 0
    try:
        info = HfApi().model_info(repo, files_metadata=True)
        total = sum(
            (s.size or 0)
            for s in info.siblings or []
            if _matches(s.rfilename, allow) and not _matches(s.rfilename, IGNORE_PATTERNS)
        )
    except Exception as e:
        log.info("Could not read file sizes for %s: %s", repo, e)

    repo_cache = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    start_bytes = _tree_bytes(repo_cache)
    stop = threading.Event()

    def monitor() -> None:
        # The repo's cache folder grows as files arrive; good enough for a progress bar.
        while not stop.wait(1.5):
            done = _tree_bytes(repo_cache)
            if total and done - start_bytes > 50 * 1024**2:
                frac = min(done / total, 1.0)
                report(f"Downloading {label}: {done / GiB:.1f} / {total / GiB:.1f} GB (first run only)", frac)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        path = snapshot_download(repo, allow_patterns=allow, ignore_patterns=IGNORE_PATTERNS)
    except (GatedRepoError, RepositoryNotFoundError) as e:
        raise friendly(e) from e
    finally:
        stop.set()
        thread.join(timeout=2)
    return path


class Engine:
    """Holds at most one loaded pipeline. Only the worker thread calls its methods."""

    demo = False

    def __init__(self, offload: str = "auto", reserve_gb: float = 3.5):
        import torch

        if not torch.cuda.is_available():
            raise SystemExit(
                "PyTorch cannot see a CUDA GPU. Run setup again (it installs the CUDA build of PyTorch), "
                "update your NVIDIA driver, or start with --demo to try the UI without a GPU."
            )
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.torch = torch
        self.offload = offload
        self.reserve = int(reserve_gb * GiB)
        self.pipe = None
        self.spec: ModelSpec | None = None
        self.quant: str | None = None
        self.placement: str | None = None
        self.lora_active: bool | None = None
        self._schedulers: dict = {}

    # ---- info -------------------------------------------------------------------------------

    def gpu_info(self) -> dict:
        torch = self.torch
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        return {
            "name": props.name,
            "total_gb": round(total / GiB, 1),
            "free_gb": round(free / GiB, 1),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }

    def status(self) -> dict:
        if self.spec is None:
            return {"model": None}
        return {
            "model": self.spec.key,
            "quant": self.quant,
            "placement": self.placement,
            "lora": self.lora_active,
            "defaults": model_defaults(self.spec, self.lora_active),
        }

    # ---- loading ----------------------------------------------------------------------------

    def unload(self) -> None:
        if self.pipe is None:
            return
        try:
            self.pipe.remove_all_hooks()
        except Exception:
            pass
        self.pipe = None
        self.spec = None
        self.quant = None
        self.placement = None
        self.lora_active = None
        self._schedulers = {}
        gc.collect()
        self.torch.cuda.empty_cache()

    def ensure_loaded(self, key: str, quant: str, report: Report) -> None:
        spec = MODELS[key]
        quant = resolve_quant(spec, quant)
        if self.pipe is not None and self.spec is not None and self.spec.key == key and self.quant == quant:
            return
        self.unload()
        try:
            self._load(spec, quant, report)
        except BaseException:
            self.unload()
            raise

    def _bnb(self, lib, mode: str, skip: tuple[str, ...] = ()):
        torch = self.torch
        if mode == "nf4":
            kw = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        elif mode == "int8":
            kw = dict(load_in_8bit=True)
        else:
            return None
        if skip:
            kw["llm_int8_skip_modules"] = list(skip)
        return lib(**kw)

    def _load(self, spec: ModelSpec, quant: str, report: Report) -> None:
        import diffusers
        import transformers

        torch = self.torch
        t0 = time.time()
        path = download_repo(spec.repo, report, spec.label)

        # The text encoder tolerates 4-bit well, so 8-bit mode only raises the transformer's precision.
        te_mode = {"nf4": "nf4", "int8": "nf4", "bf16": None}[quant]
        tr_mode = {"nf4": "nf4", "int8": "int8", "bf16": None}[quant]

        # Fail fast instead of after minutes of loading: a quantized transformer must fit in VRAM
        # by itself (the bf16 files shrink to ~29% in 4-bit and ~53% in 8-bit).
        if tr_mode is not None:
            file_bytes = sum(f.stat().st_size for f in Path(path, "transformer").glob("*.safetensors"))
            estimate = file_bytes * {"nf4": 0.29, "int8": 0.53}[tr_mode]
            vram = torch.cuda.get_device_properties(0).total_memory
            if estimate > vram:
                raise UserError(
                    f"{spec.label} needs about {estimate / GiB:.0f} GB of VRAM at this precision setting and your "
                    f"GPU has {vram / GiB:.0f} GB. Pick the 4-bit (or Auto) precision setting."
                )

        report("Loading text encoder…", None)
        te_cls = getattr(transformers, spec.text_encoder_cls)
        te_kwargs = dict(subfolder="text_encoder", dtype=torch.bfloat16)
        te_q = self._bnb(transformers.BitsAndBytesConfig, te_mode)
        if te_q is not None:
            te_kwargs["quantization_config"] = te_q
        text_encoder = te_cls.from_pretrained(path, **te_kwargs)
        if te_q is not None:
            # Quantized weights land on the GPU; park them in RAM until placement so the
            # transformer has room to load.
            text_encoder.to("cpu")
            torch.cuda.empty_cache()

        report("Loading diffusion transformer (this takes a minute)…", None)
        tr_cls = getattr(diffusers, spec.transformer_cls)
        tr_kwargs = dict(subfolder="transformer", dtype=torch.bfloat16)
        tr_q = self._bnb(diffusers.BitsAndBytesConfig, tr_mode, spec.transformer_skip_modules)
        if tr_q is not None:
            tr_kwargs["quantization_config"] = tr_q
        transformer = tr_cls.from_pretrained(path, **tr_kwargs)

        report("Assembling pipeline…", None)
        pipe_cls = getattr(diffusers, spec.pipeline_cls)
        pipe = pipe_cls.from_pretrained(
            path, transformer=transformer, text_encoder=text_encoder, dtype=torch.bfloat16
        )
        pipe.set_progress_bar_config(disable=True)

        lora_active = None
        if spec.lora is not None:
            lora_active = self._load_lora(pipe, spec, report)

        report("Moving model to the GPU…", None)
        self.placement = self._place(pipe, quantized=tr_q is not None or te_q is not None)
        self.pipe, self.spec, self.quant, self.lora_active = pipe, spec, quant, lora_active
        log.info(
            "Loaded %s (%s, %s) in %.0fs. GPU memory in use: %.1f GB",
            spec.key, quant, self.placement, time.time() - t0, torch.cuda.memory_allocated() / GiB,
        )

    def _load_lora(self, pipe, spec: ModelSpec, report: Report) -> bool:
        from diffusers import FlowMatchEulerDiscreteScheduler
        from huggingface_hub import hf_hub_download

        lora = spec.lora
        report("Downloading speed-up LoRA…", None)
        try:
            file = hf_hub_download(lora.repo, lora.filename)
            report("Applying speed-up LoRA…", None)
            pipe.load_lora_weights(os.path.dirname(file), weight_name=os.path.basename(file), adapter_name="speed")
        except Exception as e:
            log.warning("Could not load the LoRA %s (%s). Fast mode will run the full model with fewer steps.",
                        lora.repo, e)
            return False
        self._schedulers = {"base": pipe.scheduler, "lora": pipe.scheduler}
        if lora.shift:
            # Lightning was distilled with a constant shift; mu = ln(shift) with exponential time shift.
            cfg = dict(pipe.scheduler.config)
            cfg.update(
                base_shift=math.log(lora.shift), max_shift=math.log(lora.shift), shift=1.0,
                shift_terminal=None, use_dynamic_shifting=True, time_shift_type="exponential",
                base_image_seq_len=256, max_image_seq_len=8192,
            )
            self._schedulers["lora"] = FlowMatchEulerDiscreteScheduler.from_config(cfg)
        pipe.scheduler = self._schedulers["lora"]
        return True

    def _place(self, pipe, quantized: bool) -> str:
        torch = self.torch
        sizes = {}
        for name, module in pipe.components.items():
            if isinstance(module, torch.nn.Module):
                sizes[name] = sum(t.numel() * t.element_size() for t in list(module.parameters()) + list(module.buffers()))
        total_vram = torch.cuda.get_device_properties(0).total_memory
        budget = total_vram - self.reserve
        need, biggest = sum(sizes.values()), max(sizes.values())
        log.info("Component sizes (GB): %s; budget %.1f GB",
                 {k: round(v / GiB, 1) for k, v in sizes.items()}, budget / GiB)

        if quantized and biggest > total_vram - 1 * GiB:
            name = max(sizes, key=sizes.get)
            raise UserError(
                f"At this precision setting the {name} alone needs {biggest / GiB:.1f} GB of VRAM and your GPU "
                f"has {total_vram / GiB:.1f} GB. Pick the 4-bit (or Auto) precision setting."
            )

        mode = self.offload
        if mode == "auto":
            if need <= budget:
                mode = "gpu"
            elif biggest <= budget or quantized:
                mode = "model"
            else:
                mode = "group"

        if mode == "gpu":
            pipe.to("cuda")
            if total_vram < 24 * GiB and hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                try:
                    pipe.vae.enable_tiling()  # keeps the final decode from spiking VRAM
                except Exception:
                    pass
        elif mode == "model":
            pipe.enable_model_cpu_offload()
        else:
            pipe.enable_group_offload(
                onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                offload_type="leaf_level", use_stream=True,
            )
        return mode

    # ---- editing ----------------------------------------------------------------------------

    def edit(
        self,
        images: list[Image.Image],
        prompt: str,
        *,
        preset: str,
        negative_prompt: str,
        steps: int | None,
        guidance: float | None,
        seed: int,
        size: tuple[int, int],
        on_step: Callable[[int, int], None],
        cancel: threading.Event,
    ) -> Image.Image:
        """Run one edit. images[0] should already be resized to `size` (the output size), so the
        output lines up pixel for pixel with it."""
        torch = self.torch
        spec, pipe = self.spec, self.pipe
        assert spec is not None and pipe is not None
        chosen = get_preset(spec, preset, self.lora_active)
        steps = steps or chosen.steps
        guidance = chosen.guidance if guidance is None else guidance

        if self.lora_active:
            # Fast mode uses the speed-up LoRA and its schedule; Best mode runs the full model.
            if chosen.use_lora:
                pipe.enable_lora()
                pipe.scheduler = self._schedulers["lora"]
            else:
                pipe.disable_lora()
                pipe.scheduler = self._schedulers["base"]

        width, height = size

        def callback(p, i, t, kwargs):
            on_step(i + 1, getattr(p, "_num_timesteps", steps or 0))
            if cancel.is_set():
                p._interrupt = True
            return kwargs

        kwargs = dict(
            image=images if len(images) > 1 else images[0],
            prompt=prompt,
            height=height,
            width=width,
            generator=torch.Generator("cpu").manual_seed(seed),
            callback_on_step_end=callback,
        )
        if steps:
            kwargs["num_inference_steps"] = steps
        kwargs[spec.guidance_param] = guidance
        if spec.supports_negative and guidance > 1.0:
            kwargs["negative_prompt"] = negative_prompt.strip() or PHOTO_NEGATIVE
        if spec.pipeline_cls == "QwenImage21Pipeline":
            # Its condition images are resized to output_resolution**2 pixels; match the output size.
            kwargs["output_resolution"] = int(round(math.sqrt(width * height)))

        try:
            result = pipe(**kwargs).images[0]
        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            torch.cuda.empty_cache()
            raise UserError(
                "Ran out of GPU memory. Try a smaller output size, the 4-bit precision setting, "
                "or close other programs that use the GPU."
            ) from e
        if cancel.is_set():
            raise Cancelled()
        return result
