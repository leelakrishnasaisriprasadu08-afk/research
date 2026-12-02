"""Character and persona generator grounded in research inputs or prompts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from research_moe.ingest import IngestedInput
from research_moe.ollama_client import OllamaClient


@dataclass
class CharacterProfile:
    """Structured character/persona card with an image-generation prompt."""

    name: str
    role: str
    core_traits: list[str]
    foundational_knowledge: list[str]
    basic_tech_focus: list[str]
    backstory: str
    image_prompt: str


def _extract_json_block(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def generate_character(
    ingested: IngestedInput,
    client: OllamaClient | None = None,
    model: str | None = None,
    style: str = "research-grounded",
) -> CharacterProfile:
    """Generate a structured character/persona profile from any input."""
    if client is not None and model:
        system_prompt = (
            "You are the Character & Persona Architect. Create a detailed, grounded character "
            "or domain persona based on the user's input. Respond ONLY with valid JSON matching:\n"
            "{\n"
            '  "name": "string",\n'
            '  "role": "string",\n'
            '  "core_traits": ["trait1", "trait2", "trait3"],\n'
            '  "foundational_knowledge": ["fact1", "fact2"],\n'
            '  "basic_tech_focus": ["tech1", "tech2"],\n'
            '  "backstory": "2-3 concise sentences",\n'
            '  "image_prompt": "detailed visual portrait prompt for local Stable Diffusion"\n'
            "}"
        )
        user_prompt = (
            f"Style: {style}\n"
            f"Source: {ingested.source_name} ({ingested.source_type})\n\n"
            f"Content:\n{ingested.summary_text[:6000]}"
        )
        raw = client.chat(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.4,
        )
        parsed = _extract_json_block(raw)
        if parsed:
            return CharacterProfile(
                name=str(parsed.get("name", "Dr. Aria Vance")),
                role=str(parsed.get("role", "Applied Systems Researcher")),
                core_traits=[str(x) for x in parsed.get("core_traits", [])][:5],
                foundational_knowledge=[
                    str(x) for x in parsed.get("foundational_knowledge", [])
                ][:5],
                basic_tech_focus=[str(x) for x in parsed.get("basic_tech_focus", [])][:5],
                backstory=str(parsed.get("backstory", "")),
                image_prompt=str(
                    parsed.get(
                        "image_prompt",
                        "portrait of a scientist in a modern research lab, crisp lighting, detailed",
                    )
                ),
            )

    # Deterministic fallback when Ollama is offline
    topic = ingested.source_name if ingested.source_type != "query" else ingested.raw_text[:60]
    return CharacterProfile(
        name="Dr. Kaelen Mercer",
        role=f"First-Principles Researcher ({topic})",
        core_traits=["Analytical", "Skeptical of hype", "Systems-minded"],
        foundational_knowledge=[f"Grounded in {topic}"],
        basic_tech_focus=["Core algorithms", "Hardware primitives"],
        backstory=(
            f"A practical researcher focused on stripping away buzzwords around {topic} "
            "to isolate verifiable knowledge and foundational technology."
        ),
        image_prompt=(
            f"portrait of an analytical researcher studying {topic}, warm studio lighting, "
            "clean technical aesthetic, high detail"
        ),
    )


def save_character(profile: CharacterProfile, output_dir: Path) -> tuple[Path, Path]:
    """Save character profile as both JSON and Markdown card."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", profile.name.lower()).strip("_") or "character"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = output_dir / f"{slug}_{stamp}.json"
    md_path = output_dir / f"{slug}_{stamp}.md"

    json_path.write_text(json.dumps(profile.__dict__, indent=2), encoding="utf-8")

    md_lines = [
        f"# {profile.name}",
        f"**Role:** {profile.role}",
        "",
        "## Core Traits",
        *[f"- {t}" for t in profile.core_traits],
        "",
        "## Foundational Knowledge",
        *[f"- {k}" for k in profile.foundational_knowledge],
        "",
        "## Basic Technology Focus",
        *[f"- {b}" for b in profile.basic_tech_focus],
        "",
        "## Backstory",
        profile.backstory,
        "",
        "## Visual Portrait Prompt",
        f"`{profile.image_prompt}`",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return json_path, md_path
