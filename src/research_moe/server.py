"""FastAPI local backend for the offline Research MoE desktop/web applet."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from research_moe import __version__
from research_moe.charts import generate_charts
from research_moe.character_gen import generate_character, save_character
from research_moe.config import Settings
from research_moe.image_gen import check_image_backend, generate_local_image
from research_moe.ingest import IngestedInput, ingest_input
from research_moe.moe import EXPERTS, run_moe
from research_moe.ollama_client import OllamaClient
from research_moe.teacher import teach_chat

STATIC_DIR = Path(__file__).parent / "static"


class ImagineRequest(BaseModel):
    prompt: str
    steps: int = 4
    width: int = 512
    height: int = 512


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str = ""
    mode: str = "auto"
    use_web_search: bool = False
    sufficiency_model: str = ""


def create_app(
    settings: Settings | None = None,
    ollama_client: OllamaClient | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    dirs = cfg.ensure_output_dirs()
    client = ollama_client or OllamaClient(cfg.ollama_url)

    app = FastAPI(title="Research MoE Studio", version=__version__)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/outputs", StaticFiles(directory=str(dirs["root"])), name="outputs")

    def _to_output_url(path: Path) -> str:
        rel = path.resolve().relative_to(dirs["root"].resolve())
        return "/outputs/" + str(rel).replace("\\", "/")

    def _ingest_upload_or_text(
        upload: UploadFile | None,
        text_input: str,
    ) -> IngestedInput:
        if upload is not None and upload.filename:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir) / Path(upload.filename).name
                with tmp_path.open("wb") as f:
                    shutil.copyfileobj(upload.file, f)
                return ingest_input(str(tmp_path), max_chars=cfg.max_context_chars)
        if not text_input.strip():
            raise HTTPException(status_code=400, detail="Provide a file or text input.")
        return ingest_input(text_input.strip(), max_chars=cfg.max_context_chars)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.post("/api/chat")
    def api_chat(req: ChatRequest) -> dict:
        if not req.messages:
            raise HTTPException(status_code=400, detail="Messages list cannot be empty.")

        ollama = client.check_health()
        if not ollama.reachable:
            raise HTTPException(
                status_code=503,
                detail="Ollama is offline. Start it with `ollama serve` and pull a local model (e.g. `ollama pull qwen2.5:3b`).",
            )

        selected_model = req.model.strip() or (
            cfg.model if cfg.model in ollama.models else (ollama.models[0] if ollama.models else cfg.model)
        )
        msg_dicts = [{"role": m.role, "content": m.content} for m in req.messages]
        result = teach_chat(
            messages=msg_dicts,
            client=client,
            model=selected_model,
            mode=req.mode or cfg.model_mode,
            use_web_search=req.use_web_search,
            sufficiency_model=req.sufficiency_model.strip() or None,
        )
        return {
            "reply": result.reply,
            "accuracy_score": result.accuracy_score,
            "accuracy_label": result.accuracy_label,
            "model": result.model,
            "mode": result.mode,
            "web_sources": [
                {"title": s.title, "url": s.url, "snippet": s.snippet}
                for s in result.web_sources
            ],
            "search_efficiency": result.sufficiency.efficiency_score if result.sufficiency else None,
            "data_sufficiency": result.sufficiency.sufficiency_score if result.sufficiency else None,
            "sufficiency_assessment": result.sufficiency.assessment if result.sufficiency else None,
        }

    @app.get("/api/status")
    def get_status() -> dict:
        ollama = client.check_health()
        img_ok, img_msg = check_image_backend()
        active_model = cfg.model
        if ollama.reachable and ollama.models:
            if cfg.model in ollama.models:
                active_model = cfg.model
            else:
                active_model = ollama.models[0]
        return {
            "version": __version__,
            "ollama": {
                "reachable": ollama.reachable,
                "models": ollama.models,
                "active_model": active_model,
                "mode": cfg.model_mode,
                "error": ollama.error,
            },
            "image_backend": {"ready": img_ok, "message": img_msg},
            "experts": [
                {"id": e.id, "name": e.name, "role": e.role}
                for e in EXPERTS.values()
            ],
        }

    @app.post("/api/analyze")
    def api_analyze(
        query: str = Form("Extract verified foundational knowledge and underlying basic technology."),
        text_input: str = Form(""),
        model: str = Form(""),
        mode: str = Form("auto"),
        experts: str = Form(""),
        expert_models: str = Form(""),
        use_web_search: bool = Form(False),
        generate_chart: bool = Form(True),
        generate_char: bool = Form(False),
        file: Optional[UploadFile] = File(None),
    ) -> dict:
        ingested = _ingest_upload_or_text(file, text_input or query)
        chart_urls: list[str] = []
        if generate_chart and ingested.dataframe is not None:
            chart_paths = generate_charts(ingested.dataframe, ingested.source_name, dirs["charts"])
            chart_urls = [_to_output_url(p) for p in chart_paths]

        ollama = client.check_health()
        if not ollama.reachable:
            raise HTTPException(
                status_code=503,
                detail="Ollama is offline. Start it with `ollama serve` and pull a CPU-friendly model (e.g. `ollama pull qwen2.5:3b`).",
            )

        selected_model = model.strip() or (
            cfg.model if cfg.model in ollama.models else (ollama.models[0] if ollama.models else cfg.model)
        )
        explicit = [x.strip() for x in experts.split(",") if x.strip()] or None
        parsed_expert_models: dict[str, str] | None = None
        if expert_models.strip():
            import json
            try:
                raw_map = json.loads(expert_models)
                if isinstance(raw_map, dict):
                    parsed_expert_models = {str(k): str(v) for k, v in raw_map.items() if v}
            except json.JSONDecodeError:
                pass

        result = run_moe(
            query=query,
            ingested=ingested,
            client=client,
            model=selected_model,
            explicit_experts=explicit,
            mode=mode,
            use_web_search=use_web_search,
            expert_models=parsed_expert_models,
        )

        char_payload = None
        if generate_char:
            profile = generate_character(ingested, client=client, model=selected_model)
            save_character(profile, dirs["characters"])
            char_payload = profile.__dict__

        return {
            "source_name": result.source_name,
            "source_type": result.source_type,
            "query": result.query,
            "model": selected_model,
            "mode": mode,
            "selected_experts": result.selected_experts,
            "expert_outputs": result.expert_outputs,
            "synthesis": result.synthesis,
            "charts": chart_urls,
            "character": char_payload,
            "web_sources": [
                {"title": s.title, "url": s.url, "snippet": s.snippet}
                for s in result.web_sources
            ],
            "search_efficiency": result.sufficiency.efficiency_score if result.sufficiency else None,
            "data_sufficiency": result.sufficiency.sufficiency_score if result.sufficiency else None,
        }

    @app.post("/api/chart")
    def api_chart(
        max_charts: int = Form(3),
        file: UploadFile = File(...),
    ) -> dict:
        ingested = _ingest_upload_or_text(file, "")
        if ingested.dataframe is None:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file does not contain tabular data (CSV, Excel, or JSON list).",
            )
        paths = generate_charts(
            ingested.dataframe, ingested.source_name, dirs["charts"], max_charts=max_charts
        )
        return {
            "source_name": ingested.source_name,
            "rows": ingested.metadata.get("rows"),
            "columns": ingested.metadata.get("columns"),
            "charts": [_to_output_url(p) for p in paths],
        }

    @app.post("/api/character")
    def api_character(
        prompt: str = Form(""),
        style: str = Form("research-grounded"),
        model: str = Form(""),
        generate_image: bool = Form(False),
        file: Optional[UploadFile] = File(None),
    ) -> dict:
        ingested = _ingest_upload_or_text(file, prompt)
        ollama = client.check_health()
        selected_model = None
        if ollama.reachable and ollama.models:
            selected_model = model.strip() or (
                cfg.model if cfg.model in ollama.models else ollama.models[0]
            )

        profile = generate_character(
            ingested,
            client=client if selected_model else None,
            model=selected_model,
            style=style,
        )
        j_path, m_path = save_character(profile, dirs["characters"])
        image_url = None
        if generate_image:
            img_path = generate_local_image(
                prompt=profile.image_prompt,
                output_dir=dirs["images"],
                model_id=cfg.image_model,
                ollama_client=client if selected_model else None,
                ollama_model=selected_model,
            )
            image_url = _to_output_url(img_path)

        return {
            "character": profile.__dict__,
            "json_url": _to_output_url(j_path),
            "md_url": _to_output_url(m_path),
            "image_url": image_url,
        }

    @app.post("/api/imagine")
    def api_imagine(req: ImagineRequest) -> dict:
        try:
            out_path = generate_local_image(
                prompt=req.prompt,
                output_dir=dirs["images"],
                model_id=cfg.image_model,
                steps=req.steps,
                width=req.width,
                height=req.height,
                ollama_client=client,
                ollama_model=cfg.model,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        return {"image_url": _to_output_url(out_path)}

    @app.get("/api/gallery")
    def api_gallery() -> dict:
        def _list_urls(folder: Path, exts: set[str]) -> list[str]:
            if not folder.exists():
                return []
            files = sorted(
                (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            return [_to_output_url(p) for p in files[:24]]

        return {
            "charts": _list_urls(dirs["charts"], {".png", ".jpg"}),
            "images": _list_urls(dirs["images"], {".png", ".jpg"}),
            "characters": _list_urls(dirs["characters"], {".md", ".json"}),
        }

    return app
