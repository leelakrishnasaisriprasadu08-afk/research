"""Training dataset builder, seed generator, and accuracy validator for QLoRA fine-tuning."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from research_moe.ingest import ingest_input
from research_moe.ollama_client import OllamaClient
from research_moe.teacher import TEACHER_SYSTEM_PROMPT, parse_accuracy_rating


@dataclass
class ValidationReport:
    """Summary of JSONL training dataset quality checks."""

    total_rows: int
    valid_rows: int
    invalid_rows: int
    duplicate_prompts: int
    errors: list[str]


SEED_EXAMPLES: list[dict[str, str]] = [
    {
        "instruction": "Teach me how a sparse Mixture of Experts (MoE) layer works from first principles.",
        "output": (
            "1. **First Principles:** A standard dense neural network passes every input token through all parameters. "
            "A sparse MoE splits a feed-forward layer into N smaller expert networks and uses a lightweight **Gating Router** "
            "to send each token to only the top-k (usually k=1 or k=2) experts.\n\n"
            "2. **Basic Underlying Technology:**\n"
            "- **Linear Projection + Softmax:** Computes router scores `G(x) = Softmax(TopK(x · W_g))`.\n"
            "- **Parallel MLPs (Experts):** Independent SwiGLU or GeLU feed-forward blocks.\n"
            "- **Load-Balancing Loss:** Auxiliary loss term preventing all tokens from collapsing onto one expert.\n\n"
            "Accuracy Rating: 95% (High)\n"
            "Basis: Established sparse-gating formulation (Shazeer et al., Switch Transformer, Mixtral)."
        ),
    },
    {
        "instruction": "What basic technology powers modern NVMe SSD storage?",
        "output": (
            "1. **First Principles:** Unlike spinning magnetic disks, an SSD stores bits as electrical charges trapped inside "
            "microscopic floating-gate or charge-trap **NAND flash cells**.\n\n"
            "2. **Basic Underlying Technology:**\n"
            "- **3D NAND Flash:** Vertical stacks of charge-trap transistors (SLC/MLC/TLC/QLC).\n"
            "- **Flash Translation Layer (FTL):** Microcontroller firmware handling wear leveling, garbage collection, and bad-block mapping.\n"
            "- **NVMe Protocol over PCIe:** Parallel command queues (up to 64K queues) replacing legacy single-queue SATA/AHCI.\n\n"
            "Accuracy Rating: 94% (High)\n"
            "Basis: Standard solid-state semiconductor physics and NVMe PCIe specification."
        ),
    },
    {
        "instruction": "Explain how Retrieval-Augmented Generation (RAG) reduces LLM hallucinations.",
        "output": (
            "1. **First Principles:** An LLM's parametric weights are frozen after training and prone to confabulating rare facts. "
            "RAG separates **reasoning** (the LLM) from **knowledge storage** (an external index), injecting verified chunks into the prompt.\n\n"
            "2. **Basic Underlying Technology:**\n"
            "- **Dense Embeddings:** Bi-encoder neural models mapping text to fixed vectors.\n"
            "- **Approximate Nearest Neighbor (ANN) Index:** HNSW or IVF-PQ vector search (cosine/dot-product similarity).\n"
            "- **Cross-Encoder Reranking & Prompt Grounding:** Re-scoring top-k passages before generation.\n\n"
            "Accuracy Rating: 92% (High)\n"
            "Basis: Verified information-retrieval and transformer-context grounding architecture; note RAG still fails if retrieved chunks are wrong."
        ),
    },
]


def write_seed_dataset(output_path: Path) -> Path:
    """Write the curated starter teaching dataset as ChatML/messages JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in SEED_EXAMPLES:
            record = {
                "messages": [
                    {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                    {"role": "user", "content": item["instruction"]},
                    {"role": "assistant", "content": item["output"]},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output_path


def _chunk_text(text: str, chunk_size: int = 2200, overlap: int = 200) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if len(chunk) >= 150:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_dataset_from_sources(
    source_paths: list[Path],
    output_path: Path,
    client: OllamaClient | None = None,
    model: str = "qwen2.5:3b",
    max_chunks_per_file: int = 8,
) -> int:
    """Convert research files (PDF, MD, TXT, CSV, DOCX) into verified teaching JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for path in source_paths:
        ingested = ingest_input(str(path), max_chars=30000)
        chunks = _chunk_text(ingested.raw_text)[:max_chunks_per_file]
        for idx, chunk in enumerate(chunks, start=1):
            if client is not None:
                prompt = (
                    f"Based ONLY on this excerpt from {ingested.source_name}, create 1 teaching Q&A pair.\n"
                    "Respond ONLY with valid JSON: "
                    '{"question": "...", "answer": "... (must include Accuracy Rating: XX% (High|Medium|Low) and Basis: ...)"}\n\n'
                    f"EXCERPT:\n{chunk}"
                )
                raw = client.chat(
                    model=model,
                    system_prompt="You are a strict dataset curator. Never invent facts not in the excerpt.",
                    user_prompt=prompt,
                    temperature=0.1,
                )
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    try:
                        parsed = json.loads(match.group(0))
                        q = str(parsed.get("question", "")).strip()
                        a = str(parsed.get("answer", "")).strip()
                        if q and a:
                            records.append(
                                {
                                    "messages": [
                                        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                                        {"role": "user", "content": q},
                                        {"role": "assistant", "content": a},
                                    ]
                                }
                            )
                            continue
                    except json.JSONDecodeError:
                        pass

            # Deterministic fallback when Ollama is offline
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Explain the core knowledge in {ingested.source_name} (section {idx}).",
                        },
                        {
                            "role": "assistant",
                            "content": (
                                f"1. **Source Grounded Summary ({ingested.source_name}):**\n{chunk[:900]}\n\n"
                                "Accuracy Rating: 85% (High)\n"
                                f"Basis: Directly extracted from {ingested.source_name} section {idx}."
                            ),
                        },
                    ]
                }
            )

    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


def validate_dataset(jsonl_path: Path) -> ValidationReport:
    """Audit a JSONL dataset for schema correctness, duplicates, and Accuracy Rating tags."""
    total = 0
    valid = 0
    duplicates = 0
    seen_prompts: set[str] = set()
    errors: list[str] = []

    for line_no, line in enumerate(
        jsonl_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        total += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc})")
            continue

        msgs = obj.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            errors.append(f"Line {line_no}: missing 'messages' list with user/assistant turns.")
            continue

        user_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        asst_msg = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        if not user_msg.strip() or not asst_msg.strip():
            errors.append(f"Line {line_no}: empty user or assistant message.")
            continue

        norm_prompt = user_msg.strip().lower()
        if norm_prompt in seen_prompts:
            duplicates += 1
            errors.append(f"Line {line_no}: duplicate user prompt.")
            continue
        seen_prompts.add(norm_prompt)

        score, _ = parse_accuracy_rating(asst_msg)
        if score is None:
            errors.append(f"Line {line_no}: assistant reply missing 'Accuracy Rating: XX%'.")
            continue

        valid += 1

    return ValidationReport(
        total_rows=total,
        valid_rows=valid,
        invalid_rows=total - valid,
        duplicate_prompts=duplicates,
        errors=errors,
    )
