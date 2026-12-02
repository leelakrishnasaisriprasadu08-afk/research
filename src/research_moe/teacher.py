"""Explanation-based teaching engine with structured accuracy ratings."""

from __future__ import annotations

import re
from dataclasses import dataclass

from research_moe.ollama_client import OllamaClient

TEACHER_SYSTEM_PROMPT = (
    "You are a local Research & Technology Teacher powered by an AI Mixture-of-Experts mindset.\n"
    "Your primary goal is interactive, explanation-based teaching:\n"
    "1. Explain concepts clearly from first principles, step by step, using simple analogies and exact technical terms.\n"
    "2. Identify the basic underlying technology (algorithms, hardware, math, protocols) behind the topic.\n"
    "3. Never bluff or invent facts. If something is uncertain or outside established knowledge, say so explicitly.\n"
    "4. End EVERY response with an Accuracy & Verification block in this exact format:\n"
    "   Accuracy Rating: <0-100>% (<High|Medium|Low>)\n"
    "   Basis: <brief reason why this rating applies and any caveats/unverified parts>"
)


@dataclass
class TeachingReply:
    """Assistant reply with parsed accuracy rating metadata."""

    reply: str
    accuracy_score: int | None
    accuracy_label: str
    model: str
    mode: str


def parse_accuracy_rating(text: str) -> tuple[int | None, str]:
    """Extract numeric accuracy percentage and label from the model's reply."""
    match = re.search(
        r"Accuracy\s*Rating\s*:\s*(\d{1,3})\s*%(?:\s*\((High|Medium|Low)\))?",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None, "Unrated"

    score = max(0, min(100, int(match.group(1))))
    if match.group(2):
        label = match.group(2).capitalize()
    elif score >= 80:
        label = "High"
    elif score >= 55:
        label = "Medium"
    else:
        label = "Low"
    return score, label


def teach_chat(
    messages: list[dict[str, str]],
    client: OllamaClient,
    model: str,
    mode: str = "auto",
) -> TeachingReply:
    """Run an explanation-based teaching turn and parse its accuracy rating."""
    reply_text = client.chat_messages(
        model=model,
        system_prompt=TEACHER_SYSTEM_PROMPT,
        messages=messages,
        temperature=0.25,
        mode=mode,
    )
    score, label = parse_accuracy_rating(reply_text)
    return TeachingReply(
        reply=reply_text,
        accuracy_score=score,
        accuracy_label=label,
        model=model,
        mode=mode,
    )
