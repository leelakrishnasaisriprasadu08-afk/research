"""Configuration defaults for Local Research MoE."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    """Runtime configuration for local MoE, charts, characters, and image generation."""

    ollama_url: str = field(
        default_factory=lambda: os.getenv("RMOE_OLLAMA_URL", "http://localhost:11434")
    )
    model: str = field(
        default_factory=lambda: os.getenv("RMOE_MODEL", "qwen2.5:3b")
    )
    model_mode: str = field(
        default_factory=lambda: os.getenv("RMOE_MODEL_MODE", "auto")
    )
    image_model: str = field(
        default_factory=lambda: os.getenv("RMOE_IMAGE_MODEL", "stabilityai/sd-turbo")
    )
    output_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RMOE_OUTPUT_DIR", "outputs"))
    )
    max_context_chars: int = 12000
    vram_gb: int = 0  # 0 = CPU mode by default; auto-detected when CUDA is present

    def ensure_output_dirs(self) -> dict[str, Path]:
        """Create and return output subdirectories."""
        dirs = {
            "root": self.output_dir,
            "reports": self.output_dir / "reports",
            "charts": self.output_dir / "charts",
            "characters": self.output_dir / "characters",
            "images": self.output_dir / "images",
        }
        for path in dirs.values():
            path.mkdir(parents=True, exist_ok=True)
        return dirs
