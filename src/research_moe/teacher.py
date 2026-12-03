"""Explanation-based teaching engine with structured accuracy ratings."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from research_moe.moe import SufficiencyReport, evaluate_search_sufficiency
from research_moe.ollama_client import OllamaClient
from research_moe.web_search import WebResult, format_web_context, search_web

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
    """Assistant reply with parsed accuracy rating and optional web/sufficiency metadata."""

    reply: str
    accuracy_score: int | None
    accuracy_label: str
    model: str
    mode: str
    web_sources: list[WebResult] = field(default_factory=list)
    sufficiency: SufficiencyReport | None = None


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
    use_web_search: bool = False,
    sufficiency_model: str | None = None,
) -> TeachingReply:
    """Run an explanation-based teaching turn with optional web search & sufficiency check."""
    web_sources: list[WebResult] = []
    sufficiency: SufficiencyReport | None = None
    final_messages = list(messages)

    if use_web_search and messages:
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        if last_user:
            ws_resp = search_web(last_user, max_results=5)
            web_sources = list(ws_resp.results)
            web_ctx = format_web_context(ws_resp)

            if ws_resp.online and ws_resp.results:
                judge_model = sufficiency_model or model
                sufficiency = evaluate_search_sufficiency(
                    query=last_user,
                    retrieved_context=web_ctx,
                    client=client,
                    model=judge_model,
                    mode=mode,
                )
                if not sufficiency.is_sufficient and sufficiency.refined_query:
                    refined = search_web(sufficiency.refined_query, max_results=4)
                    if refined.online and refined.results:
                        seen = {r.url for r in web_sources}
                        for item in refined.results:
                            if item.url not in seen:
                                web_sources.append(item)
                                seen.add(item.url)
                        web_ctx += "\n\n" + format_web_context(refined)
                        sufficiency = evaluate_search_sufficiency(
                            query=last_user,
                            retrieved_context=web_ctx,
                            client=client,
                            model=judge_model,
                            mode=mode,
                        )

            final_messages = [
                *messages[:-1],
                {
                    "role": "user",
                    "content": (
                        f"{last_user}\n\n"
                        f"[Retrieved Web Evidence — cite [1], [2] where relevant]\n{web_ctx}"
                    ),
                },
            ]

    reply_text = client.chat_messages(
        model=model,
        system_prompt=TEACHER_SYSTEM_PROMPT,
        messages=final_messages,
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
        web_sources=web_sources,
        sufficiency=sufficiency,
    )
