"""Offline local image generator (no API) tuned for 6GB VRAM GPUs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from research_moe.ollama_client import OllamaClient


def check_image_backend() -> tuple[bool, str]:
    """Check if torch + diffusers are installed and whether CUDA is available."""
    try:
        import diffusers  # noqa: F401
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return True, f"CUDA ready: {name} ({vram_gb:.1f} GB VRAM)"
        return True, "CPU mode (CUDA not detected; generation will be slower)"
    except ImportError:
        return (
            False,
            "Image dependencies not installed. Run: pip install -e \".[image]\"",
        )


def generate_local_image(
    prompt: str,
    output_dir: Path,
    model_id: str = "stabilityai/sd-turbo",
    steps: int = 4,
    width: int = 512,
    height: int = 512,
    ollama_client: OllamaClient | None = None,
    ollama_model: str | None = None,
) -> Path:
    """Generate an image locally with diffusers, freeing Ollama VRAM first."""
    try:
        import torch
        from diffusers import AutoPipelineForText2Image
    except ImportError as exc:
        raise RuntimeError(
            "Offline image dependencies are missing. Install them with:\n"
            '  .\\.venv\\Scripts\\pip install -e ".[image]"'
        ) from exc

    # Free 6GB VRAM held by Ollama before loading Stable Diffusion
    if ollama_client is not None and ollama_model:
        ollama_client.unload_model(ollama_model)

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32

    pipe = AutoPipelineForText2Image.from_pretrained(
        model_id,
        torch_dtype=dtype,
        variant="fp16" if use_cuda and "turbo" in model_id.lower() else None,
    )

    if use_cuda:
        pipe.enable_attention_slicing()
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cpu")

    # sd-turbo works best with guidance_scale=0.0 and 1-4 steps
    guidance = 0.0 if "turbo" in model_id.lower() else 7.5
    result = pipe(
        prompt=prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=width,
        height=height,
    )
    image = result.images[0]

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"rmoe_img_{stamp}.png"
    image.save(out_path)

    # Release GPU memory after generation
    del pipe
    if use_cuda:
        torch.cuda.empty_cache()

    return out_path
