"""Polished Rich + Typer CLI and interactive terminal UI for Local Research MoE."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from research_moe import __version__
from research_moe.charts import generate_charts
from research_moe.character_gen import CharacterProfile, generate_character, save_character
from research_moe.config import Settings
from research_moe.image_gen import check_image_backend, generate_local_image
from research_moe.ingest import IngestedInput, ingest_input
from research_moe.moe import EXPERTS, MoEResult, run_moe
from research_moe.ollama_client import OllamaClient
from research_moe.training_data import (
    build_dataset_from_sources,
    validate_dataset,
    write_seed_dataset,
)

app = typer.Typer(
    name="rmoe",
    help="Local Agentic MoE CLI for verified knowledge, basic tech, data charts, characters & offline images.",
    no_args_is_help=False,
)
train_data_app = typer.Typer(help="Curate and validate accurate training datasets for QLoRA.")
app.add_typer(train_data_app, name="train-data")
console = Console()


def _resolve_model(client: OllamaClient, requested: str) -> str:
    """Use requested model if installed, otherwise fall back to first available Ollama model."""
    status = client.check_health()
    if not status.reachable or not status.models:
        return requested
    if requested in status.models:
        return requested
    for m in status.models:
        if m.startswith(requested.split(":")[0]):
            return m
    return status.models[0]


def _render_banner(settings: Settings, client: OllamaClient) -> None:
    status = client.check_health()
    ollama_badge = (
        f"[bold green]ONLINE[/bold green] ({len(status.models)} models)"
        if status.reachable
        else "[bold red]OFFLINE[/bold red] (run `ollama serve`)"
    )
    active_model = _resolve_model(client, settings.model)
    subtitle = (
        f"[bold cyan]Local Agentic MoE[/bold cyan] v{__version__}  |  "
        f"Ollama: {ollama_badge}  |  "
        f"Model: [yellow]{active_model}[/yellow]  |  "
        f"VRAM Mode: [magenta]{settings.vram_gb}GB Smart-Swap[/magenta]"
    )
    console.print(
        Panel.fit(
            "[bold white]RESEARCH MoE[/bold white] — Verified Knowledge & Basic Technology Engine\n"
            + subtitle,
            border_style="bright_cyan",
            padding=(1, 2),
        )
    )


def _render_moe_result(result: MoEResult, show_experts: bool = False) -> None:
    expert_names = ", ".join(EXPERTS[e].name for e in result.selected_experts if e in EXPERTS)
    meta_table = Table(box=box.ROUNDED, show_header=False, border_style="cyan")
    meta_table.add_row("[bold]Source[/bold]", f"{result.source_name} ({result.source_type})")
    meta_table.add_row("[bold]Goal[/bold]", result.query)
    meta_table.add_row("[bold]Active Experts[/bold]", expert_names)
    meta_table.add_row("[bold]Model[/bold]", result.metadata.get("model", "-"))
    console.print(meta_table)

    console.print(
        Panel(
            Markdown(result.synthesis),
            title="[bold green]Verified Knowledge & Basic Technology Report[/bold green]",
            border_style="green",
            padding=(1, 2),
        )
    )

    if show_experts:
        for eid, text in result.expert_outputs.items():
            spec = EXPERTS.get(eid)
            title = spec.name if spec else eid
            console.print(
                Panel(
                    Markdown(text),
                    title=f"[bold cyan]{title}[/bold cyan]",
                    border_style="dim cyan",
                )
            )


def _render_character(profile: CharacterProfile) -> None:
    table = Table(box=box.SIMPLE_HEAVY, show_header=False)
    table.add_row("[bold cyan]Name[/bold cyan]", profile.name)
    table.add_row("[bold cyan]Role[/bold cyan]", profile.role)
    table.add_row("[bold cyan]Traits[/bold cyan]", ", ".join(profile.core_traits))
    table.add_row(
        "[bold cyan]Verified Knowledge[/bold cyan]",
        " | ".join(profile.foundational_knowledge),
    )
    table.add_row(
        "[bold cyan]Basic Tech Focus[/bold cyan]",
        " | ".join(profile.basic_tech_focus),
    )
    table.add_row("[bold cyan]Backstory[/bold cyan]", profile.backstory)
    table.add_row("[bold cyan]Image Prompt[/bold cyan]", f"[italic]{profile.image_prompt}[/italic]")
    console.print(
        Panel(
            table,
            title="[bold magenta]Generated Character / Persona[/bold magenta]",
            border_style="magenta",
        )
    )


def _save_report(result: MoEResult, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(result.source_name).stem or "query"
    out_path = reports_dir / f"{stem}_moe_{stamp}.md"
    content = (
        f"# Research MoE Report — {result.source_name}\n\n"
        f"- **Query:** {result.query}\n"
        f"- **Experts:** {', '.join(result.selected_experts)}\n"
        f"- **Model:** {result.metadata.get('model', '')}\n\n"
        f"{result.synthesis}\n"
    )
    out_path.write_text(content, encoding="utf-8")
    return out_path


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Launch the interactive Research MoE shell when called without a subcommand."""
    if ctx.invoked_subcommand is None:
        shell()


@app.command()
def doctor() -> None:
    """Check Ollama connection, installed models, GPU/VRAM, and image backend."""
    settings = Settings()
    client = OllamaClient(settings.ollama_url)
    _render_banner(settings, client)

    table = Table(title="System Diagnostics", box=box.ROUNDED, border_style="cyan")
    table.add_column("Component", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    status = client.check_health()
    if status.reachable:
        models_str = ", ".join(status.models[:8]) if status.models else "None pulled yet"
        table.add_row("Ollama Server", "[green]OK[/green]", models_str)
    else:
        table.add_row(
            "Ollama Server",
            "[red]UNREACHABLE[/red]",
            "Start Ollama (`ollama serve`) and pull a model (`ollama pull qwen2.5:7b`)",
        )

    img_ok, img_msg = check_image_backend()
    table.add_row(
        "Offline Image Gen",
        "[green]READY[/green]" if img_ok else "[yellow]OPTIONAL[/yellow]",
        img_msg,
    )
    table.add_row("Output Directory", "[green]OK[/green]", str(settings.output_dir.resolve()))
    console.print(table)


@app.command(name="app")
def launch_applet(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8765, "--port", help="Bind port."),
    headless: bool = typer.Option(False, "--headless", help="Run local server only without opening a desktop window."),
) -> None:
    """Launch the offline Research MoE Studio as a native desktop applet (no browser)."""
    import threading
    import time
    import httpx
    import uvicorn

    from research_moe.server import create_app

    url = f"http://{host}:{port}"
    console.print(
        Panel.fit(
            f"[bold cyan]Research MoE Studio Applet[/bold cyan]\n"
            f"Running 100% offline at [bold green]{url}[/bold green]\n"
            f"Close the applet window (or press [bold]Ctrl+C[/bold]) to stop.",
            border_style="cyan",
        )
    )

    if headless:
        uvicorn.run(create_app(), host=host, port=port, log_level="warning")
        return

    import webview

    config = uvicorn.Config(create_app(), host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait briefly for the local server to bind before opening the native window
    for _ in range(30):
        try:
            if httpx.get(f"{url}/api/status", timeout=0.5).status_code == 200:
                break
        except Exception:
            time.sleep(0.15)

    webview.create_window(
        "Research MoE Studio — Offline",
        url,
        width=1280,
        height=840,
        min_size=(960, 640),
        background_color="#090d16",
    )
    webview.start()
    server.should_exit = True


@app.command()
def experts() -> None:
    """List all specialized MoE experts."""
    table = Table(title="Research MoE Experts", box=box.ROUNDED, border_style="cyan")
    table.add_column("ID", style="bold cyan")
    table.add_column("Name", style="bold")
    table.add_column("Specialty")
    for spec in EXPERTS.values():
        table.add_row(spec.id, spec.name, spec.role)
    console.print(table)


@app.command()
def analyze(
    target: str = typer.Argument(..., help="File path (PDF, CSV, XLSX, JSON, DOCX, code, image) OR text query."),
    query: str = typer.Option(
        "Extract verified foundational knowledge and underlying basic technology.",
        "--query",
        "-q",
        help="Research question or analysis goal.",
    ),
    expert_list: Optional[str] = typer.Option(
        None, "--experts", "-e", help="Comma-separated expert IDs to force."
    ),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Ollama model name."),
    web: bool = typer.Option(False, "--web", help="Enable zero-API web search + sufficiency check."),
    chart: bool = typer.Option(False, "--chart", help="Auto-generate charts if input is tabular."),
    character: bool = typer.Option(False, "--character", help="Also generate a grounded character/persona."),
    image: bool = typer.Option(False, "--image", help="Also generate an offline illustration via diffusers."),
    show_experts: bool = typer.Option(False, "--show-experts", help="Show individual expert outputs."),
    save: bool = typer.Option(True, "--save/--no-save", help="Save markdown report to outputs/reports/."),
) -> None:
    """Run the local Agentic MoE pipeline on any file or research query."""
    settings = Settings()
    dirs = settings.ensure_output_dirs()
    client = OllamaClient(settings.ollama_url)
    active_model = _resolve_model(client, model or settings.model)

    ingested: IngestedInput = ingest_input(target, max_chars=settings.max_context_chars)
    console.print(
        f"[cyan]Ingested:[/cyan] [bold]{ingested.source_name}[/bold] "
        f"(type: {ingested.source_type})"
    )

    if chart and ingested.dataframe is not None:
        chart_paths = generate_charts(ingested.dataframe, ingested.source_name, dirs["charts"])
        for p in chart_paths:
            console.print(f"[green]Chart saved:[/green] {p}")

    status = client.check_health()
    if not status.reachable:
        console.print(
            Panel(
                "[bold red]Ollama is not running.[/bold red]\n"
                "Start it with `ollama serve` (or open the Ollama app) and ensure a model is pulled, e.g.:\n"
                "  `ollama pull qwen2.5:7b`",
                title="Ollama Offline",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    explicit = [x.strip() for x in expert_list.split(",")] if expert_list else None
    with console.status("[bold cyan]Running Agentic MoE...[/bold cyan]") as status_spinner:
        result = run_moe(
            query=query,
            ingested=ingested,
            client=client,
            model=active_model,
            explicit_experts=explicit,
            use_web_search=web,
            on_step=lambda msg: status_spinner.update(f"[bold cyan]{msg}[/bold cyan]"),
        )

    _render_moe_result(result, show_experts=show_experts)

    if save:
        report_path = _save_report(result, dirs["reports"])
        console.print(f"[green]Report saved:[/green] {report_path}")

    if character:
        with console.status("[bold magenta]Generating character profile...[/bold magenta]"):
            profile = generate_character(ingested, client=client, model=active_model)
        _render_character(profile)
        j_path, m_path = save_character(profile, dirs["characters"])
        console.print(f"[green]Character saved:[/green] {m_path} ({j_path})")
        if image:
            with console.status("[bold yellow]Generating offline portrait (unloading Ollama VRAM)...[/bold yellow]"):
                img_path = generate_local_image(
                    prompt=profile.image_prompt,
                    output_dir=dirs["images"],
                    model_id=settings.image_model,
                    ollama_client=client,
                    ollama_model=active_model,
                )
            console.print(f"[green]Image saved:[/green] {img_path}")
    elif image:
        img_prompt = f"technical scientific illustration of {ingested.source_name}: {query[:120]}"
        with console.status("[bold yellow]Generating offline image (unloading Ollama VRAM)...[/bold yellow]"):
            img_path = generate_local_image(
                prompt=img_prompt,
                output_dir=dirs["images"],
                model_id=settings.image_model,
                ollama_client=client,
                ollama_model=active_model,
            )
        console.print(f"[green]Image saved:[/green] {img_path}")


@app.command()
def chart(
    file_path: str = typer.Argument(..., help="Path to CSV, Excel (.xlsx/.xls), or JSON file."),
    max_charts: int = typer.Option(3, "--max", help="Maximum number of charts to generate."),
) -> None:
    """Generate data charts directly from any CSV, Excel, or JSON file (no LLM needed)."""
    settings = Settings()
    dirs = settings.ensure_output_dirs()
    ingested = ingest_input(file_path)
    if ingested.dataframe is None:
        console.print("[red]Input does not contain tabular data (CSV/Excel/JSON list).[/red]")
        raise typer.Exit(code=1)

    with console.status("[bold cyan]Generating charts...[/bold cyan]"):
        paths = generate_charts(ingested.dataframe, ingested.source_name, dirs["charts"], max_charts=max_charts)

    if not paths:
        console.print("[yellow]No plottable numeric or categorical columns found.[/yellow]")
        return

    for p in paths:
        console.print(f"[green]Chart saved:[/green] {p}")


@app.command()
def character(
    target: str = typer.Argument(..., help="Prompt or file path (PDF, CSV, TXT, etc.) to ground the character."),
    style: str = typer.Option("research-grounded", "--style", "-s", help="Character style/tone."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Ollama model name."),
    image: bool = typer.Option(False, "--image", help="Generate offline portrait image too."),
) -> None:
    """Generate a structured character/persona card from any prompt or file."""
    settings = Settings()
    dirs = settings.ensure_output_dirs()
    client = OllamaClient(settings.ollama_url)
    active_model = _resolve_model(client, model or settings.model)
    online = client.check_health().reachable

    ingested = ingest_input(target, max_chars=settings.max_context_chars)
    with console.status("[bold magenta]Crafting character profile...[/bold magenta]"):
        profile = generate_character(
            ingested,
            client=client if online else None,
            model=active_model if online else None,
            style=style,
        )

    _render_character(profile)
    j_path, m_path = save_character(profile, dirs["characters"])
    console.print(f"[green]Character saved:[/green] {m_path} ({j_path})")

    if image:
        with console.status("[bold yellow]Generating offline portrait...[/bold yellow]"):
            img_path = generate_local_image(
                prompt=profile.image_prompt,
                output_dir=dirs["images"],
                model_id=settings.image_model,
                ollama_client=client if online else None,
                ollama_model=active_model if online else None,
            )
        console.print(f"[green]Portrait saved:[/green] {img_path}")


@app.command()
def imagine(
    prompt: str = typer.Argument(..., help="Text prompt for offline local image generation."),
    steps: int = typer.Option(4, "--steps", help="Inference steps (4 is ideal for sd-turbo)."),
    width: int = typer.Option(512, "--width", help="Image width in pixels."),
    height: int = typer.Option(512, "--height", help="Image height in pixels."),
    model_id: Optional[str] = typer.Option(None, "--model-id", help="HuggingFace diffusers model ID."),
) -> None:
    """Generate an image 100% locally with no external API (6GB VRAM safe)."""
    settings = Settings()
    dirs = settings.ensure_output_dirs()
    client = OllamaClient(settings.ollama_url)

    with console.status("[bold yellow]Loading local diffusion pipeline & generating image...[/bold yellow]"):
        out_path = generate_local_image(
            prompt=prompt,
            output_dir=dirs["images"],
            model_id=model_id or settings.image_model,
            steps=steps,
            width=width,
            height=height,
            ollama_client=client,
            ollama_model=settings.model,
        )
    console.print(f"[green]Image saved:[/green] {out_path}")


@train_data_app.command("seed")
def train_data_seed(
    out: Path = typer.Option(Path("training/data/seed_teaching.jsonl"), "--out", "-o", help="Output JSONL path."),
) -> None:
    """Generate the curated starter teaching dataset."""
    saved = write_seed_dataset(out)
    console.print(f"[green]Seed dataset written:[/green] {saved}")


@train_data_app.command("build")
def train_data_build(
    sources: list[Path] = typer.Argument(..., help="One or more PDF/MD/TXT/CSV/DOCX files."),
    out: Path = typer.Option(Path("training/data/custom_teaching.jsonl"), "--out", "-o", help="Output JSONL path."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Ollama model to curate Q&A pairs."),
) -> None:
    """Build a JSONL teaching dataset from local research files."""
    settings = Settings()
    client = OllamaClient(settings.ollama_url)
    online = client.check_health().reachable
    active_model = _resolve_model(client, model or settings.model)

    with console.status("[bold cyan]Curating training dataset...[/bold cyan]"):
        count = build_dataset_from_sources(
            source_paths=sources,
            output_path=out,
            client=client if online else None,
            model=active_model,
        )
    console.print(f"[green]Dataset saved:[/green] {out} ({count} examples)")


@train_data_app.command("validate")
def train_data_validate(
    jsonl_path: Path = typer.Argument(..., help="Path to JSONL dataset to validate."),
) -> None:
    """Validate a JSONL dataset for schema, duplicates, and Accuracy Rating tags."""
    if not jsonl_path.exists():
        console.print(f"[red]File not found:[/red] {jsonl_path}")
        raise typer.Exit(code=1)

    report = validate_dataset(jsonl_path)
    table = Table(title=f"Dataset Audit: {jsonl_path.name}", box=box.ROUNDED, border_style="cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Total Rows", str(report.total_rows))
    table.add_row("Valid Rows", f"[green]{report.valid_rows}[/green]")
    table.add_row("Invalid Rows", f"[red]{report.invalid_rows}[/red]" if report.invalid_rows else "0")
    table.add_row("Duplicates", str(report.duplicate_prompts))
    console.print(table)

    if report.errors:
        for err in report.errors[:10]:
            console.print(f"[yellow]- {err}[/yellow]")
        raise typer.Exit(code=1)


@app.command()
def shell() -> None:
    """Interactive Terminal UI mode."""
    settings = Settings()
    client = OllamaClient(settings.ollama_url)
    _render_banner(settings, client)

    while True:
        console.print(
            "\n[bold cyan]Menu:[/bold cyan] "
            "[1] Analyze (File/Query)  "
            "[2] Data Chart  "
            "[3] Character Gen  "
            "[4] Offline Image  "
            "[5] Doctor  "
            "[q] Quit"
        )
        choice = Prompt.ask("Select action", choices=["1", "2", "3", "4", "5", "q"], default="1")
        if choice == "q":
            console.print("[dim]Goodbye![/dim]")
            break
        try:
            if choice == "1":
                target = Prompt.ask("Enter file path or research query")
                q = Prompt.ask(
                    "Research goal",
                    default="Extract verified foundational knowledge and underlying basic technology.",
                )
                do_chart = Confirm.ask("Auto-generate charts if tabular?", default=True)
                do_char = Confirm.ask("Also generate a character/persona?", default=False)
                analyze(
                    target=target,
                    query=q,
                    expert_list=None,
                    model=None,
                    chart=do_chart,
                    character=do_char,
                    image=False,
                    show_experts=False,
                    save=True,
                )
            elif choice == "2":
                path = Prompt.ask("Enter CSV / Excel / JSON file path")
                chart(file_path=path, max_charts=3)
            elif choice == "3":
                target = Prompt.ask("Enter prompt or file path")
                do_img = Confirm.ask("Generate offline portrait image too?", default=False)
                character(target=target, style="research-grounded", model=None, image=do_img)
            elif choice == "4":
                prompt = Prompt.ask("Enter image prompt")
                imagine(prompt=prompt, steps=4, width=512, height=512, model_id=None)
            elif choice == "5":
                doctor()
        except typer.Exit:
            continue
        except Exception as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")


if __name__ == "__main__":
    app()
