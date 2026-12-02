"""Universal input ingestion for documents, tabular data, code, images, and raw queries."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class IngestedInput:
    """Normalized representation of any user input (file or raw text)."""

    source_type: str  # pdf, csv, excel, json, docx, image, text, query
    source_name: str
    raw_text: str
    summary_text: str
    dataframe: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _truncate(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars] + f"\n\n[... truncated {len(text) - max_chars} chars ...]", True


def _dataframe_summary(df: pd.DataFrame, name: str, max_chars: int) -> str:
    lines = [
        f"Dataset: {name}",
        f"Shape: {df.shape[0]} rows x {df.shape[1]} columns",
        "Columns & Types:",
    ]
    for col in df.columns:
        nulls = int(df[col].isna().sum())
        lines.append(f"  - {col}: {df[col].dtype} (nulls: {nulls})")

    numeric_df = df.select_dtypes(include="number")
    if not numeric_df.empty:
        lines.append("\nNumeric Summary:")
        lines.append(numeric_df.describe().round(3).to_string())

    lines.append("\nSample Rows (head 8):")
    lines.append(df.head(8).to_string(index=False))
    text, _ = _truncate("\n".join(lines), max_chars)
    return text


def _ingest_pdf(path: Path, max_chars: int) -> IngestedInput:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages_text: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages_text.append(f"[Page {idx}]\n{extracted}")
    full_text = "\n\n".join(pages_text)
    summary, truncated = _truncate(full_text, max_chars)
    return IngestedInput(
        source_type="pdf",
        source_name=path.name,
        raw_text=full_text,
        summary_text=summary or "(No extractable text found in PDF.)",
        metadata={
            "path": str(path.resolve()),
            "pages": len(reader.pages),
            "chars": len(full_text),
            "truncated": truncated,
        },
    )


def _ingest_csv(path: Path, max_chars: int) -> IngestedInput:
    df = pd.read_csv(path)
    summary = _dataframe_summary(df, path.name, max_chars)
    return IngestedInput(
        source_type="csv",
        source_name=path.name,
        raw_text=summary,
        summary_text=summary,
        dataframe=df,
        metadata={
            "path": str(path.resolve()),
            "rows": int(df.shape[0]),
            "columns": list(map(str, df.columns)),
        },
    )


def _ingest_excel(path: Path, max_chars: int) -> IngestedInput:
    df = pd.read_excel(path)
    summary = _dataframe_summary(df, path.name, max_chars)
    return IngestedInput(
        source_type="excel",
        source_name=path.name,
        raw_text=summary,
        summary_text=summary,
        dataframe=df,
        metadata={
            "path": str(path.resolve()),
            "rows": int(df.shape[0]),
            "columns": list(map(str, df.columns)),
        },
    )


def _ingest_json(path: Path, max_chars: int) -> IngestedInput:
    raw = path.read_text(encoding="utf-8", errors="replace")
    data = json.loads(raw)
    df: pd.DataFrame | None = None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        df = pd.DataFrame(data)
        summary = _dataframe_summary(df, path.name, max_chars)
    else:
        pretty = json.dumps(data, indent=2, ensure_ascii=False)
        summary, _ = _truncate(pretty, max_chars)

    return IngestedInput(
        source_type="json",
        source_name=path.name,
        raw_text=raw,
        summary_text=summary,
        dataframe=df,
        metadata={
            "path": str(path.resolve()),
            "chars": len(raw),
            "is_tabular": df is not None,
        },
    )


def _ingest_docx(path: Path, max_chars: int) -> IngestedInput:
    from docx import Document

    doc = Document(str(path))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    full_text = "\n\n".join(parts)
    summary, truncated = _truncate(full_text, max_chars)
    return IngestedInput(
        source_type="docx",
        source_name=path.name,
        raw_text=full_text,
        summary_text=summary,
        metadata={
            "path": str(path.resolve()),
            "paragraphs": len(parts),
            "chars": len(full_text),
            "truncated": truncated,
        },
    )


def _ingest_image(path: Path) -> IngestedInput:
    from PIL import Image

    with Image.open(path) as img:
        info = {
            "path": str(path.resolve()),
            "format": img.format,
            "mode": img.mode,
            "width": img.width,
            "height": img.height,
        }
    summary = (
        f"Image File: {path.name}\n"
        f"Format: {info['format']}, Mode: {info['mode']}, "
        f"Resolution: {info['width']}x{info['height']}"
    )
    return IngestedInput(
        source_type="image",
        source_name=path.name,
        raw_text=summary,
        summary_text=summary,
        metadata=info,
    )


def _ingest_text_file(path: Path, max_chars: int) -> IngestedInput:
    raw = path.read_text(encoding="utf-8", errors="replace")
    summary, truncated = _truncate(raw, max_chars)
    return IngestedInput(
        source_type="text",
        source_name=path.name,
        raw_text=raw,
        summary_text=summary,
        metadata={
            "path": str(path.resolve()),
            "extension": path.suffix.lower(),
            "chars": len(raw),
            "lines": raw.count("\n") + 1,
            "truncated": truncated,
        },
    )


def ingest_input(target: str, max_chars: int = 18000) -> IngestedInput:
    """Ingest any file path or raw text query into a unified IngestedInput."""
    candidate = Path(target)
    if candidate.exists() and candidate.is_file():
        ext = candidate.suffix.lower()
        if ext == ".pdf":
            return _ingest_pdf(candidate, max_chars)
        if ext == ".csv":
            return _ingest_csv(candidate, max_chars)
        if ext in {".xlsx", ".xls"}:
            return _ingest_excel(candidate, max_chars)
        if ext == ".json":
            return _ingest_json(candidate, max_chars)
        if ext == ".docx":
            return _ingest_docx(candidate, max_chars)
        if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}:
            return _ingest_image(candidate)
        return _ingest_text_file(candidate, max_chars)

    summary, truncated = _truncate(target, max_chars)
    return IngestedInput(
        source_type="query",
        source_name="direct_query",
        raw_text=target,
        summary_text=summary,
        metadata={"chars": len(target), "truncated": truncated},
    )
