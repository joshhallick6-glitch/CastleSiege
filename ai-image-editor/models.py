"""The editing models this app can run, and how to run each one on a 16 GB GPU.

Every entry is an open-weight model that diffusers loads from Hugging Face. Weights are
downloaded once into the normal Hugging Face cache (~/.cache/huggingface, or HF_HOME).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LoraSpec:
    """A speed-up LoRA (step distillation) applied on top of a base model."""

    repo: str
    filename: str
    steps: int
    guidance: float
    # The distilled LoRA was trained with a fixed flow shift; None keeps the model's scheduler.
    shift: float | None = None


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    repo: str
    pipeline_cls: str  # diffusers pipeline class
    transformer_cls: str  # diffusers model class of the diffusion transformer
    text_encoder_cls: str  # transformers class of the text/vision encoder
    steps: int | None  # None: the pipeline's own default schedule
    guidance: float
    guidance_param: str  # keyword the pipeline uses for guidance
    supports_negative: bool
    max_refs: int  # extra reference images besides the main one
    default_quant: str  # quantization used when the user picks "auto"
    license: str
    download: str
    description: str
    gated: bool = False
    # Modules kept in bf16 when the transformer is quantized.
    transformer_skip_modules: tuple[str, ...] = ()
    lora: LoraSpec | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)


MODELS: dict[str, ModelSpec] = {
    m.key: m
    for m in [
        ModelSpec(
            key="qwen-image-edit-2511",
            label="Qwen-Image-Edit-2511 (Lightning, 4 steps)",
            repo="Qwen/Qwen-Image-Edit-2511",
            pipeline_cls="QwenImageEditPlusPipeline",
            transformer_cls="QwenImageTransformer2DModel",
            text_encoder_cls="Qwen2_5_VLForConditionalGeneration",
            steps=40,
            guidance=4.0,
            guidance_param="true_cfg_scale",
            supports_negative=True,
            max_refs=2,
            default_quant="nf4",
            license="Apache-2.0",
            download="~59 GB",
            description=(
                "Best all-round instruction editor. 20B model run in 4-bit, with the "
                "Lightning LoRA so an edit takes 4 steps. Keeps faces and text consistent."
            ),
            transformer_skip_modules=("transformer_blocks.0.img_mod",),
            lora=LoraSpec(
                repo="lightx2v/Qwen-Image-Edit-2511-Lightning",
                filename="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
                steps=4,
                guidance=1.0,
                shift=3.0,
            ),
            tags=("default",),
        ),
        ModelSpec(
            key="qwen-image-2.1",
            label="Qwen-Image-2.1",
            repo="Qwen/Qwen-Image-2.1",
            pipeline_cls="QwenImage21Pipeline",
            transformer_cls="QwenImage21Transformer2DModel",
            text_encoder_cls="Qwen3VLForConditionalGeneration",
            steps=None,
            guidance=1.0,
            guidance_param="true_cfg_scale",
            supports_negative=True,
            max_refs=3,
            default_quant="nf4",
            license="Qwen Research (non-commercial)",
            download="~31 GB",
            description=(
                "Newest Qwen image model: one 7B model for editing and generation, "
                "with multi-image editing. No step-distilled version, so it is slower per edit."
            ),
        ),
        ModelSpec(
            key="flux2-klein-4b",
            label="FLUX.2 [klein] 4B (fastest)",
            repo="black-forest-labs/FLUX.2-klein-4B",
            pipeline_cls="Flux2KleinPipeline",
            transformer_cls="Flux2Transformer2DModel",
            text_encoder_cls="Qwen3ForCausalLM",
            steps=4,
            guidance=1.0,
            guidance_param="guidance_scale",
            supports_negative=False,
            max_refs=3,
            default_quant="bf16",
            license="Apache-2.0",
            download="~16 GB",
            description=(
                "Small 4-step model in full precision. Edits in a few seconds; "
                "less precise than Qwen on complex instructions."
            ),
        ),
        ModelSpec(
            key="flux2-klein-9b",
            label="FLUX.2 [klein] 9B",
            repo="black-forest-labs/FLUX.2-klein-9B",
            pipeline_cls="Flux2KleinPipeline",
            transformer_cls="Flux2Transformer2DModel",
            text_encoder_cls="Qwen3ForCausalLM",
            steps=4,
            guidance=1.0,
            guidance_param="guidance_scale",
            supports_negative=False,
            max_refs=3,
            default_quant="nf4",
            license="FLUX non-commercial",
            download="~35 GB",
            description=(
                "Larger 4-step FLUX model, run in 4-bit. You may need to accept its "
                "license on Hugging Face and log in first (see README)."
            ),
            gated=True,
        ),
    ]
}

DEFAULT_MODEL = "qwen-image-edit-2511"

QUANT_MODES: dict[str, str] = {
    "auto": "Auto (recommended for the model)",
    "nf4": "4-bit: least VRAM",
    "int8": "8-bit: closer to full quality, slower",
    "bf16": "Full precision: needs 24 GB+ VRAM or lots of RAM",
}


def resolve_quant(spec: ModelSpec, quant: str) -> str:
    if quant not in QUANT_MODES:
        raise ValueError(f"Unknown quality mode {quant!r}")
    return spec.default_quant if quant == "auto" else quant


def model_defaults(spec: ModelSpec, lora_active: bool | None = None) -> dict:
    """Steps and guidance the UI should show for a model.

    lora_active=None means "not loaded yet": assume the LoRA will load.
    """
    use_lora = spec.lora is not None and lora_active is not False
    if use_lora:
        return {"steps": spec.lora.steps, "guidance": spec.lora.guidance}
    return {"steps": spec.steps, "guidance": spec.guidance}
