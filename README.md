# Research MoE (`rmoe`)

A local **Agentic Mixture-of-Experts (MoE)** CLI tool built for **6GB VRAM / 16GB RAM** laptops using **Ollama** + **diffusers**.

It helps you cut through hype to extract **verified foundational knowledge** and **underlying basic technology** from any input—plus **automatic data charts**, **character/persona generation**, and **100% offline image generation** (no API keys).

## Features

- **Universal Input Ingestion:** `.pdf`, `.csv`, `.xlsx`/`.xls`, `.json`, `.docx`, `.md`, `.txt`, code files, images, or direct text queries.
- **Agentic MoE Pipeline (via local Ollama):**
  - `first_principles` — Extracts core verified truths & definitions
  - `basic_tech` — Maps underlying algorithms, protocols, and hardware/software primitives
  - `evidence_filter` — Tags claims as `[VERIFIED]`, `[INFERRED]`, or `[HYPE / UNVERIFIED]`
  - `data_analyst` — Analyzes tabular distributions, correlations, and anomalies
  - `character_architect` — Creates grounded research personas / characters
- **6GB VRAM Smart-Swap:** Keeps one model warm during MoE expert passes, then automatically unloads Ollama (`keep_alive: 0`) before running local Stable Diffusion.
- **Data Chart Generator:** Produces distribution, correlation heatmap, and category bar charts from CSV/Excel/JSON.
- **Character & Offline Image Generator:** Generates structured character cards + local `sd-turbo` PNGs with zero external API calls.

## Setup

```powershell
# 1. Create and activate venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install core CLI + MoE + charts
pip install -e ".[dev]"

# 3. (Optional) Install offline image generation (torch + diffusers)
pip install -e ".[image]"

# 4. Start Ollama and pull a CPU-friendly base or lightweight model
ollama pull qwen2.5:3b
# (Later, when you train or switch to instruct models, select them right in the UI!)
```

## Quick Usage

### 1. Offline Native Desktop Applet (Recommended)

```powershell
.\.venv\Scripts\rmoe app
```

This opens **Research MoE Studio** in its own standalone native desktop window (via `pywebview`, no browser needed)—100% offline, with drag-and-drop file upload, model/mode (`Auto` / `Base` / `Instruct`) switching, instant data charts, character lab, and offline image studio.

### 2. CLI Mode

```powershell
# Launch interactive Terminal UI
rmoe

# Check system, GPU/VRAM, and Ollama status
rmoe doctor

# Analyze a PDF, CSV, code file, or question
rmoe analyze paper.pdf
rmoe analyze data.csv --chart
rmoe analyze "How do transformers actually work?" --show-experts

# Generate charts directly from CSV/Excel/JSON (works even offline)
rmoe chart data.csv

# Generate a character/persona card (+ optional offline portrait)
rmoe character paper.pdf --image

# Generate an offline image (no API)
rmoe imagine "clean schematic diagram of a neural network, minimalist dark background"
```
