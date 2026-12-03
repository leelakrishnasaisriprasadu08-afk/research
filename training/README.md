# Research MoE Training Pipeline (Data Curation -> RTX 6GB QLoRA -> Ollama)

## Step 1: Curate & Validate Accurate Training Data (CPU or GPU laptop)

```powershell
# 1a. Generate the starter seed dataset
.\.venv\Scripts\rmoe train-data seed

# 1b. (Optional) Generate training pairs from your own PDFs / notes / CSVs
.\.venv\Scripts\rmoe train-data build path\to\paper.pdf --out training\data\my_research.jsonl

# 1c. Validate dataset quality (checks schema, duplicates, and Accuracy Rating tags)
.\.venv\Scripts\rmoe train-data validate training\data\seed_teaching.jsonl
```

## Step 2: Train with 4-bit QLoRA on Your RTX (6GB VRAM) Laptop

```powershell
# Install training dependencies on the RTX laptop
pip install -e ".[train]"

# Run 6GB-VRAM-tuned QLoRA training
python training\train_qlora.py --base-model Qwen/Qwen2.5-1.5B --dataset training\data\seed_teaching.jsonl --epochs 3 --merge
```

## Step 3: Import Into Ollama & Use in `rmoe app`

```powershell
# Convert merged model to GGUF (via llama.cpp convert_hf_to_gguf.py) or wrap a local model:
ollama create research-moe-teacher -f training\Modelfile.template

# Launch the offline desktop applet and select `research-moe-teacher`
.\.venv\Scripts\rmoe app
```
