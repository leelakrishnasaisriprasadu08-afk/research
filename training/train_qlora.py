"""6GB-VRAM RTX QLoRA fine-tuning script for Research MoE Teacher models.

Run this on your RTX (6GB VRAM) laptop after validating your JSONL dataset:
    pip install -e ".[train]"
    python training/train_qlora.py --dataset training/data/seed_teaching.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning tuned for 6GB RTX VRAM.")
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-1.5B",
        help="HuggingFace base or instruct model ID (1.5B-3B recommended for 6GB VRAM).",
    )
    parser.add_argument(
        "--dataset",
        default="training/data/seed_teaching.jsonl",
        help="Path to validated messages JSONL dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default="training/output/research-moe-lora",
        help="Directory to save LoRA adapter and Modelfile.",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--max-seq-len", type=int, default=1024, help="Max token sequence length.")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge LoRA weights into full model (requires extra RAM).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Run this script on your RTX (6GB VRAM) laptop."
        )

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")

    def _format_example(example: dict) -> dict:
        msgs = example["messages"]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        else:
            lines = [f"### {m['role'].capitalize()}\n{m['content']}" for m in msgs]
            text = "\n\n".join(lines) + (tokenizer.eos_token or "")
        return {"text": text}

    formatted = dataset.map(_format_example)

    sft_config = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=5,
        save_strategy="epoch",
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        max_seq_length=args.max_seq_len,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=formatted,
        peft_config=lora_config,
        processing_class=tokenizer,
    )
    trainer.train()

    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"LoRA adapter saved to: {adapter_dir}")

    if args.merge:
        merged_dir = out_dir / "merged"
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        print(f"Merged model saved to: {merged_dir}")

    modelfile_path = out_dir / "Modelfile"
    modelfile_template = Path(__file__).parent / "Modelfile.template"
    if modelfile_template.exists():
        modelfile_path.write_text(modelfile_template.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Ollama Modelfile template written to: {modelfile_path}")


if __name__ == "__main__":
    main()
