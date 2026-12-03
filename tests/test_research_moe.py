"""Unit and CLI tests for research_moe."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
from typer.testing import CliRunner

from research_moe.charts import generate_charts
from research_moe.character_gen import generate_character, save_character
from research_moe.cli import app
from research_moe.ingest import ingest_input
from research_moe.moe import run_moe, select_experts

runner = CliRunner()


def test_ingest_csv_and_generate_charts(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame(
        {
            "category": ["A", "B", "A", "C", "B", "A"],
            "latency_ms": [12.5, 19.0, 14.2, 25.1, 18.4, 11.9],
            "accuracy": [0.91, 0.85, 0.92, 0.78, 0.86, 0.93],
        }
    )
    df.to_csv(csv_path, index=False)

    ingested = ingest_input(str(csv_path))
    assert ingested.source_type == "csv"
    assert ingested.dataframe is not None
    assert ingested.metadata["rows"] == 6

    charts = generate_charts(ingested.dataframe, ingested.source_name, tmp_path / "charts")
    assert len(charts) == 3
    for chart_path in charts:
        assert chart_path.exists()
        assert chart_path.stat().st_size > 0


def test_ingest_json_and_query(tmp_path: Path) -> None:
    json_path = tmp_path / "records.json"
    json_path.write_text(
        json.dumps([{"topic": "MoE", "score": 95}, {"topic": "RAG", "score": 88}]),
        encoding="utf-8",
    )
    ingested_json = ingest_input(str(json_path))
    assert ingested_json.source_type == "json"
    assert ingested_json.dataframe is not None

    ingested_query = ingest_input("Explain attention mechanisms from first principles.")
    assert ingested_query.source_type == "query"


def test_moe_routing_and_synthesis_mocked() -> None:
    ingested = ingest_input("How does a sparse Mixture of Experts router work?")
    experts = select_experts("Analyze basic technology", ingested, client=None)
    assert "first_principles" in experts
    assert "basic_tech" in experts

    fake_client = MagicMock()
    fake_client.chat.side_effect = [
        '["first_principles", "basic_tech"]',
        "Core gating math uses top-k softmax.",
        "Built on linear projections and sparse dispatch.",
        "## Verified Core Knowledge\n- [VERIFIED] Top-k gating.",
    ]

    result = run_moe(
        query="Explain sparse MoE",
        ingested=ingested,
        client=fake_client,
        model="qwen2.5:7b",
    )
    assert result.selected_experts == ["first_principles", "basic_tech"]
    assert "[VERIFIED]" in result.synthesis
    assert fake_client.chat.call_count == 4


def test_character_generation_fallback_and_save(tmp_path: Path) -> None:
    ingested = ingest_input("Quantum error correction")
    profile = generate_character(ingested, client=None)
    assert profile.name
    assert profile.image_prompt

    j_path, m_path = save_character(profile, tmp_path / "chars")
    assert j_path.exists()
    assert m_path.exists()


def test_cli_experts_and_chart(tmp_path: Path) -> None:
    res = runner.invoke(app, ["experts"])
    assert res.exit_code == 0
    assert "First-Principles Expert" in res.stdout

    csv_path = tmp_path / "cli_data.csv"
    pd.DataFrame({"x": [1, 2, 3, 4], "y": [10, 20, 15, 25]}).to_csv(csv_path, index=False)

    res_chart = runner.invoke(app, ["chart", str(csv_path)])
    assert res_chart.exit_code == 0
    assert "Chart saved:" in res_chart.stdout


def test_applet_server_endpoints(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from research_moe.config import Settings
    from research_moe.server import create_app

    api = TestClient(create_app(Settings(output_dir=tmp_path / "out")))

    r_index = api.get("/")
    assert r_index.status_code == 200
    assert "Research MoE Studio" in r_index.text

    r_status = api.get("/api/status")
    assert r_status.status_code == 200
    assert len(r_status.json()["experts"]) == 7

    csv_bytes = b"group,value,score\nA,10,0.8\nB,20,0.9\nA,15,0.85\n"
    r_chart = api.post(
        "/api/chart",
        files={"file": ("metrics.csv", csv_bytes, "text/csv")},
    )
    assert r_chart.status_code == 200
    assert len(r_chart.json()["charts"]) >= 2

    r_gallery = api.get("/api/gallery")
    assert r_gallery.status_code == 200
    assert len(r_gallery.json()["charts"]) >= 2


def test_teaching_chat_and_accuracy_rating(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from research_moe.config import Settings
    from research_moe.ollama_client import OllamaStatus
    from research_moe.server import create_app
    from research_moe.teacher import parse_accuracy_rating

    assert parse_accuracy_rating("Accuracy Rating: 91% (High)\nBasis: Established math.") == (91, "High")
    assert parse_accuracy_rating("Accuracy Rating: 62%") == (62, "Medium")
    assert parse_accuracy_rating("No rating here") == (None, "Unrated")

    fake_ollama = MagicMock()
    fake_ollama.check_health.return_value = OllamaStatus(reachable=True, models=["qwen2.5:3b"])
    fake_ollama.chat_messages.return_value = (
        "Step 1: A sparse MoE routes each token to top-k experts.\n\n"
        "Accuracy Rating: 94% (High)\n"
        "Basis: Standard gating equation."
    )

    api = TestClient(create_app(Settings(output_dir=tmp_path / "out"), ollama_client=fake_ollama))
    r_chat = api.post(
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "Explain MoE routing"}],
            "model": "qwen2.5:3b",
            "mode": "base",
        },
    )
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert body["accuracy_score"] == 94
    assert body["accuracy_label"] == "High"
    assert body["model"] == "qwen2.5:3b"
    assert body["mode"] == "base"


def test_training_dataset_seed_build_and_validate(tmp_path: Path) -> None:
    from research_moe.training_data import (
        build_dataset_from_sources,
        validate_dataset,
        write_seed_dataset,
    )

    seed_path = write_seed_dataset(tmp_path / "seed.jsonl")
    report = validate_dataset(seed_path)
    assert report.total_rows == 3
    assert report.valid_rows == 3
    assert report.invalid_rows == 0

    src_md = tmp_path / "notes.md"
    src_md.write_text("# Consensus\n" + ("Raft elects a leader via randomized timeouts. " * 10), encoding="utf-8")
    built_path = tmp_path / "built.jsonl"
    count = build_dataset_from_sources([src_md], built_path, client=None)
    assert count >= 1
    built_report = validate_dataset(built_path)
    assert built_report.valid_rows == count
    assert built_report.invalid_rows == 0


def test_web_search_sufficiency_and_per_expert_models(monkeypatch) -> None:
    from research_moe.moe import parse_sufficiency_report
    from research_moe.web_search import WebResult, WebSearchResponse

    rep_low = parse_sufficiency_report(
        "Search Efficiency: 45%\nData Sufficiency: 50%\nRefined Query: sparse moe load balancing loss\nAssessment: Too broad."
    )
    assert rep_low.efficiency_score == 45
    assert rep_low.sufficiency_score == 50
    assert rep_low.is_sufficient is False
    assert rep_low.refined_query == "sparse moe load balancing loss"

    fake_ws = WebSearchResponse(
        query="test",
        online=True,
        results=[
            WebResult(
                title="Switch Transformers Paper",
                url="https://arxiv.org/abs/2101.03961",
                snippet="Switch Transformer routes tokens to k=1 expert with load balancing loss.",
            )
        ],
    )
    monkeypatch.setattr("research_moe.moe.search_web", lambda *args, **kwargs: fake_ws)

    fake_client = MagicMock()
    fake_client.chat.side_effect = [
        "Search Efficiency: 88%\nData Sufficiency: 85%\nRefined Query: NONE\nAssessment: High signal.",
        '["first_principles"]',
        "Web facts [1]: Switch Transformer uses k=1 routing.",
        "Core principle: sparse routing.",
        "## Verified Core Knowledge\n- [VERIFIED] k=1 routing [1].",
    ]

    ingested = ingest_input("How does Switch Transformer route tokens?")
    res = run_moe(
        query="How does Switch Transformer route tokens?",
        ingested=ingested,
        client=fake_client,
        model="llama3.2:latest",
        use_web_search=True,
        expert_models={"sufficiency_judge": "qwen2.5:1.5b", "web_researcher": "qwen2.5:3b"},
    )
    assert res.sufficiency is not None
    assert res.sufficiency.efficiency_score == 88
    assert res.sufficiency.sufficiency_score == 85
    assert len(res.web_sources) == 1
    assert "web_researcher" in res.selected_experts




