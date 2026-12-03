"""Local Agentic Mixture-of-Experts (MoE) router, expert personas, and synthesizer."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from research_moe.ingest import IngestedInput
from research_moe.ollama_client import OllamaClient
from research_moe.web_search import WebResult, format_web_context, search_web


@dataclass(frozen=True)
class ExpertSpec:
    """Definition of a specialized MoE expert."""

    id: str
    name: str
    role: str
    system_prompt: str


EXPERTS: dict[str, ExpertSpec] = {
    "first_principles": ExpertSpec(
        id="first_principles",
        name="First-Principles Expert",
        role="Extracts verified core truths, axioms, and foundational concepts",
        system_prompt=(
            "You are the First-Principles Knowledge Expert in a research MoE system. "
            "Strip away marketing buzzwords and surface fluff. Identify ONLY the core, "
            "foundational principles, definitions, mechanisms, and causal relationships. "
            "If something is not supported by the input or established fundamentals, mark it clearly as [UNVERIFIED]."
        ),
    ),
    "basic_tech": ExpertSpec(
        id="basic_tech",
        name="Basic-Tech Deconstructor",
        role="Maps underlying base technologies, primitives, algorithms, and protocols",
        system_prompt=(
            "You are the Basic-Tech Deconstructor Expert. Your job is to identify the "
            "exact foundational technologies underneath the topic or document: "
            "hardware primitives, protocols, data structures, algorithms, math, and core software layers. "
            "Explain how the complex system reduces to basic building blocks."
        ),
    ),
    "evidence_filter": ExpertSpec(
        id="evidence_filter",
        name="Evidence & Hype Filter",
        role="Separates proven evidence from speculation, gaps, and hype",
        system_prompt=(
            "You are the Evidence & Hype Filter Expert. Audit every major claim in the input. "
            "Tag claims as [VERIFIED] (directly supported by data/citations/established science), "
            "[INFERRED] (plausible but not proven), or [HYPE / UNVERIFIED] (vague, exaggerated, or missing evidence). "
            "Be concise, skeptical, and precise."
        ),
    ),
    "data_analyst": ExpertSpec(
        id="data_analyst",
        name="Data & Pattern Expert",
        role="Analyzes tabular/quantitative patterns, anomalies, and chart opportunities",
        system_prompt=(
            "You are the Data & Pattern Expert. Analyze the provided dataset summary, metrics, "
            "distributions, correlations, and outliers. Highlight only what the numbers actually show, "
            "flag data quality issues, and recommend 2-3 high-value charts."
        ),
    ),
    "character_architect": ExpertSpec(
        id="character_architect",
        name="Character & Persona Expert",
        role="Synthesizes grounded research personas, archetypes, or characters",
        system_prompt=(
            "You are the Character & Persona Architect Expert. Based on the input data or prompt, "
            "design realistic, structured characters or domain personas grounded in the source facts. "
            "Include name, role, core traits, knowledge focus, motivation, and a concise visual description."
        ),
    ),
    "web_researcher": ExpertSpec(
        id="web_researcher",
        name="Web Search & Fact Retrieval Expert",
        role="Extracts accurate, cited facts from live web search results",
        system_prompt=(
            "You are the Web Search & Fact Retrieval Expert. Given web search snippets and URLs, "
            "extract ONLY accurate, verifiable facts directly supported by those sources. "
            "Cite source numbers like [1], [2]. Flag any conflicting or weak claims."
        ),
    ),
    "sufficiency_judge": ExpertSpec(
        id="sufficiency_judge",
        name="Search Efficiency & Sufficiency Evaluator",
        role="Evaluates search signal quality and whether obtained data is sufficient",
        system_prompt=(
            "You are the Search Efficiency & Data Sufficiency Evaluator in an MoE pipeline.\n"
            "Inspect the user goal and the retrieved data, then respond in this exact format:\n"
            "Search Efficiency: <0-100>%\n"
            "Data Sufficiency: <0-100>%\n"
            "Refined Query: <better search query if Data Sufficiency < 70%, otherwise NONE>\n"
            "Assessment: <1-2 concise sentences explaining relevance, noise, and any missing gaps>"
        ),
    ),
}


@dataclass
class SufficiencyReport:
    """Evaluation of web/retrieved data efficiency and sufficiency."""

    efficiency_score: int | None
    sufficiency_score: int | None
    is_sufficient: bool
    refined_query: str | None
    assessment: str


@dataclass
class MoEResult:
    """Final synthesized output from the Agentic MoE pipeline."""

    query: str
    source_name: str
    source_type: str
    selected_experts: list[str]
    expert_outputs: dict[str, str]
    synthesis: str
    web_sources: list[WebResult] = field(default_factory=list)
    sufficiency: SufficiencyReport | None = None
    metadata: dict[str, str] = field(default_factory=dict)


def parse_sufficiency_report(text: str) -> SufficiencyReport:
    """Parse Search Efficiency %, Data Sufficiency %, and optional Refined Query."""
    eff_m = re.search(r"Search\s*Efficiency\s*:\s*(\d{1,3})\s*%", text, re.IGNORECASE)
    suf_m = re.search(r"Data\s*Sufficiency\s*:\s*(\d{1,3})\s*%", text, re.IGNORECASE)
    ref_m = re.search(r"Refined\s*Query\s*:\s*(.+)", text, re.IGNORECASE)

    eff = max(0, min(100, int(eff_m.group(1)))) if eff_m else None
    suf = max(0, min(100, int(suf_m.group(1)))) if suf_m else None
    refined: str | None = None
    if ref_m:
        candidate = ref_m.group(1).strip().strip('"').strip("'")
        if candidate and candidate.upper() != "NONE":
            refined = candidate

    is_sufficient = (suf is None) or (suf >= 70)
    return SufficiencyReport(
        efficiency_score=eff,
        sufficiency_score=suf,
        is_sufficient=is_sufficient,
        refined_query=refined,
        assessment=text.strip(),
    )


def evaluate_search_sufficiency(
    query: str,
    retrieved_context: str,
    client: OllamaClient,
    model: str,
    mode: str = "auto",
) -> SufficiencyReport:
    """Run the sufficiency_judge expert to score search efficiency and sufficiency."""
    spec = EXPERTS["sufficiency_judge"]
    raw = client.chat(
        model=model,
        system_prompt=spec.system_prompt,
        user_prompt=f"USER GOAL: {query}\n\nRETRIEVED DATA:\n{retrieved_context[:6000]}",
        temperature=0.1,
        mode=mode,
    )
    return parse_sufficiency_report(raw)


def select_experts(
    query: str,
    ingested: IngestedInput,
    explicit_experts: list[str] | None = None,
    client: OllamaClient | None = None,
    model: str | None = None,
    max_experts: int = 3,
) -> list[str]:
    """Select the top relevant experts using deterministic signals + optional LLM routing."""
    if explicit_experts:
        valid = [e for e in explicit_experts if e in EXPERTS]
        if valid:
            return valid[:max_experts]

    chosen: list[str] = ["first_principles"]
    q_lower = f"{query} {ingested.source_name}".lower()

    if ingested.dataframe is not None or any(
        k in q_lower for k in ("csv", "chart", "plot", "data", "trend", "metric", "table")
    ):
        chosen.append("data_analyst")

    if any(
        k in q_lower
        for k in ("character", "persona", "avatar", "profile", "archetype", "story")
    ):
        chosen.append("character_architect")

    if "basic_tech" not in chosen:
        chosen.append("basic_tech")

    if len(chosen) < max_experts and "evidence_filter" not in chosen:
        chosen.append("evidence_filter")

    # Optional LLM router refinement when Ollama is reachable
    if client is not None and model:
        try:
            expert_menu = "\n".join(
                f"- {spec.id}: {spec.role}" for spec in EXPERTS.values()
            )
            router_prompt = (
                f"Pick up to {max_experts} expert IDs best suited for this task.\n"
                f"Available experts:\n{expert_menu}\n\n"
                f"Input type: {ingested.source_type}\n"
                f"User goal: {query}\n\n"
                'Respond ONLY with a JSON array of expert IDs, e.g. ["first_principles", "basic_tech", "evidence_filter"].'
            )
            raw = client.chat(
                model=model,
                system_prompt="You are a sparse MoE gating router. Output only valid JSON.",
                user_prompt=router_prompt,
                temperature=0.0,
            )
            match = re.search(r"\[.*?\]", raw, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                routed = [e for e in parsed if isinstance(e, str) and e in EXPERTS]
                if routed:
                    return routed[:max_experts]
        except Exception:
            pass

    return chosen[:max_experts]


def run_moe(
    query: str,
    ingested: IngestedInput,
    client: OllamaClient,
    model: str,
    explicit_experts: list[str] | None = None,
    on_step: Callable[[str], None] | None = None,
    mode: str = "auto",
    use_web_search: bool = False,
    expert_models: dict[str, str] | None = None,
) -> MoEResult:
    """Execute the sparse MoE pipeline sequentially, with optional web search & sufficiency check."""
    def notify(msg: str) -> None:
        if on_step:
            on_step(msg)

    model_map = expert_models or {}
    web_sources: list[WebResult] = []
    web_context = ""
    sufficiency: SufficiencyReport | None = None

    if use_web_search:
        notify("Searching web for accurate sources...")
        ws_resp = search_web(query, max_results=5)
        web_sources = list(ws_resp.results)
        web_context = format_web_context(ws_resp)

        if ws_resp.online and ws_resp.results:
            judge_model = model_map.get("sufficiency_judge", model)
            notify("Evaluating search efficiency & data sufficiency...")
            sufficiency = evaluate_search_sufficiency(
                query=query,
                retrieved_context=web_context,
                client=client,
                model=judge_model,
                mode=mode,
            )
            if not sufficiency.is_sufficient and sufficiency.refined_query:
                notify(f"Refining search: {sufficiency.refined_query}...")
                refined_resp = search_web(sufficiency.refined_query, max_results=4)
                if refined_resp.online and refined_resp.results:
                    seen_urls = {r.url for r in web_sources}
                    for item in refined_resp.results:
                        if item.url not in seen_urls:
                            web_sources.append(item)
                            seen_urls.add(item.url)
                    web_context += "\n\n" + format_web_context(refined_resp)
                    sufficiency = evaluate_search_sufficiency(
                        query=query,
                        retrieved_context=web_context,
                        client=client,
                        model=judge_model,
                        mode=mode,
                    )

    notify("Routing query to optimal experts...")
    selected = select_experts(
        query=query,
        ingested=ingested,
        explicit_experts=explicit_experts,
        client=client,
        model=model,
    )
    if use_web_search and "web_researcher" not in selected:
        selected = ["web_researcher", *selected]

    context_block = (
        f"USER GOAL: {query}\n"
        f"SOURCE: {ingested.source_name} ({ingested.source_type})\n\n"
        f"--- INPUT CONTENT ---\n{ingested.summary_text}"
    )
    if web_context:
        context_block += f"\n\n--- WEB SEARCH CONTEXT ---\n{web_context}"

    expert_outputs: dict[str, str] = {}
    for expert_id in selected:
        spec = EXPERTS[expert_id]
        exp_model = model_map.get(expert_id, model)
        notify(f"Running {spec.name} ({exp_model})...")
        expert_outputs[expert_id] = client.chat(
            model=exp_model,
            system_prompt=spec.system_prompt,
            user_prompt=context_block,
            temperature=0.2,
            mode=mode,
        )

    notify("Synthesizing verified knowledge & basic technology report...")
    joined_experts = "\n\n".join(
        f"### {EXPERTS[eid].name}\n{out}" for eid, out in expert_outputs.items()
    )
    synth_system = (
        "You are the MoE Synthesizer & Verifier. Merge the expert analyses into a crisp, "
        "structured markdown report with these sections:\n"
        "1. **Verified Core Knowledge** (bullet points tagged [VERIFIED] or [INFERRED])\n"
        "2. **Basic Underlying Technology** (foundational stack, algorithms, protocols, primitives)\n"
        "3. **Hype, Gaps & Warnings** (what is unverified or missing evidence)\n"
        "4. **Actionable Next Steps** (concise, practical)\n"
        "Do not invent facts not present in the expert outputs or input."
    )
    synthesis = client.chat(
        model=model,
        system_prompt=synth_system,
        user_prompt=f"USER GOAL: {query}\n\nEXPERT ANALYSES:\n{joined_experts}",
        temperature=0.15,
        mode=mode,
    )

    return MoEResult(
        query=query,
        source_name=ingested.source_name,
        source_type=ingested.source_type,
        selected_experts=selected,
        expert_outputs=expert_outputs,
        synthesis=synthesis,
        web_sources=web_sources,
        sufficiency=sufficiency,
        metadata={"model": model},
    )
