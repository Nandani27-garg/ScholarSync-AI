"""Modular LoRA / QLoRA fine-tuning pipeline for ScholarSync AI.

Automatically uses 4-bit QLoRA (via bitsandbytes) when a CUDA GPU is available
and falls back cleanly to CPU-compatible float32 LoRA when no GPU is detected.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

from config import BASE_DIR
from training.prepare_dataset import prepare_instruction_dataset

logger = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_DATASET_PATH = BASE_DIR / "training" / "data" / "research_qa.jsonl"
DEFAULT_ADAPTER_DIR = BASE_DIR / "models" / "scholarsync-lora-adapter"
DEFAULT_OUTPUTS_DIR = BASE_DIR / "training" / "outputs"


def detect_hardware_profile() -> dict[str, Any]:
    """Detect CUDA GPU and bitsandbytes availability for QLoRA vs CPU LoRA."""
    cuda_available = bool(torch.cuda.is_available())
    bnb_available = importlib.util.find_spec("bitsandbytes") is not None
    device_name = "CPU"
    vram_gb = 0.0
    bf16_supported = False

    if cuda_available:
        try:
            device_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
            bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        except Exception:
            pass

    use_qlora = cuda_available and bnb_available
    mode = "4-bit QLoRA (CUDA)" if use_qlora else ("LoRA fp16/bf16 (CUDA)" if cuda_available else "CPU-Compatible LoRA (fp32)")
    return {
        "cuda_available": cuda_available,
        "bitsandbytes_available": bnb_available,
        "use_qlora": use_qlora,
        "device_name": device_name,
        "vram_gb": vram_gb,
        "bf16_supported": bf16_supported,
        "mode": mode,
    }


def load_instruction_dataset(jsonl_path: Path | str) -> list[dict[str, Any]]:
    """Load, clean, deduplicate, and validate JSONL instruction-tuning samples."""
    prep = prepare_instruction_dataset(input_path=jsonl_path, output_path=None)
    records = list(prep["records"])
    if len(records) < 4:
        raise ValueError("Dataset must contain at least 4 valid examples for train/validation splitting.")
    return records


def build_chat_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    """Convert an instruction record into standard system/user/assistant chat messages."""
    system_prompt = (
        record.get("system")
        or "You are ScholarSync AI, an academic research assistant. Answer strictly from the provided context with [Document, p. Page] citations."
    ).strip()
    instruction = str(record.get("instruction", "")).strip()
    context = str(record.get("context", "")).strip()
    response = str(record.get("response", "")).strip()

    user_content = f"Context:\n{context}\n\nTask:\n{instruction}" if context else instruction
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": response},
    ]


def format_example_text(record: dict[str, Any], tokenizer: Any = None) -> str:
    """Render a training sample using the model's chat template when available."""
    messages = build_chat_messages(record)
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        except Exception:
            pass
    return (
        f"<|system|>\n{messages[0]['content']}\n"
        f"<|user|>\n{messages[1]['content']}\n"
        f"<|assistant|>\n{messages[2]['content']}"
    )


def infer_lora_target_modules(model: Any) -> list[str]:
    """Select attention + MLP projection modules present in the loaded transformer architecture."""
    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    preferred = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    found = [m for m in preferred if m in module_names]
    if found:
        return found
    for fallback in ("c_attn", "query_key_value", "Wqkv"):
        if fallback in module_names:
            return [fallback]
    linear_names = [
        name.split(".")[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and "lm_head" not in name
    ]
    if linear_names:
        return list(dict.fromkeys(linear_names))[:4]
    return ["q_proj", "v_proj"]


def plot_loss_curve(
    log_history: list[dict[str, Any]],
    output_path: Path | str,
    title_suffix: str = "",
) -> Path:
    """Plot training and validation loss curves and save as a PNG image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []
    for entry in log_history:
        step = entry.get("step")
        if step is None:
            continue
        if "loss" in entry and entry["loss"] is not None:
            train_steps.append(int(step))
            train_losses.append(float(entry["loss"]))
        if "eval_loss" in entry and entry["eval_loss"] is not None:
            eval_steps.append(int(step))
            eval_losses.append(float(entry["eval_loss"]))

    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=150)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#1E293B")

    if train_steps:
        ax.plot(
            train_steps,
            train_losses,
            marker="o",
            linewidth=2.2,
            markersize=5,
            color="#10B981",
            label="Training Loss",
        )
    if eval_steps:
        ax.plot(
            eval_steps,
            eval_losses,
            marker="s",
            linestyle="--",
            linewidth=2.0,
            markersize=5,
            color="#38BDF8",
            label="Validation Loss",
        )

    title = "ScholarSync AI — LoRA Fine-Tuning Loss Curve"
    if title_suffix:
        title = f"{title} ({title_suffix})"
    ax.set_title(title, color="#F8FAFC", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Training Step", color="#CBD5E1", fontsize=10)
    ax.set_ylabel("Cross-Entropy Loss", color="#CBD5E1", fontsize=10)
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, linestyle=":", linewidth=0.8, color="#334155", alpha=0.8)
    if train_steps or eval_steps:
        legend = ax.legend(facecolor="#0F172A", edgecolor="#334155")
        for txt in legend.get_texts():
            txt.set_color("#F8FAFC")

    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def train_lora_adapter(
    base_model_name: str = DEFAULT_BASE_MODEL,
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    adapter_output_dir: Path | str = DEFAULT_ADAPTER_DIR,
    outputs_dir: Path | str = DEFAULT_OUTPUTS_DIR,
    epochs: float = 3.0,
    max_steps: int = -1,
    batch_size: int = 2,
    grad_accum_steps: int = 4,
    max_length: int = 512,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Run reproducible LoRA/QLoRA SFT training on the instruction dataset and save best adapter + metrics."""
    from datasets import Dataset
    from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    started_at = time.perf_counter()
    hw = detect_hardware_profile()
    adapter_dir = Path(adapter_output_dir)
    out_dir = Path(outputs_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = BASE_DIR / "training" / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    records = load_instruction_dataset(dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    formatted_rows = [
        {"text": format_example_text(rec, tokenizer=tokenizer), "task": rec.get("task", "qa")}
        for rec in records
    ]
    full_ds = Dataset.from_list(formatted_rows)
    split_ds = full_ds.train_test_split(test_size=0.2, seed=42)
    train_ds = split_ds["train"]
    eval_ds = split_ds["test"]

    model_kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
        "low_cpu_mem_usage": True,
    }
    if hw["use_qlora"]:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if hw["bf16_supported"] else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
    elif hw["cuda_available"]:
        model_kwargs["dtype"] = torch.bfloat16 if hw["bf16_supported"] else torch.float16
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
    if hw["use_qlora"]:
        model = prepare_model_for_kbit_training(model)

    target_modules = infer_lora_target_modules(model)
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_modules,
    )

    step_mode = max_steps > 0
    eval_steps_val = max(1, max_steps // 2) if step_mode else None
    sft_args = SFTConfig(
        output_dir=str(checkpoints_dir),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_strategy="steps",
        logging_steps=1,
        eval_strategy="steps" if step_mode else "epoch",
        eval_steps=eval_steps_val,
        save_strategy="steps" if step_mode else "epoch",
        save_steps=eval_steps_val,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        use_cpu=not hw["cuda_available"],
        fp16=hw["cuda_available"] and not hw["bf16_supported"],
        bf16=hw["cuda_available"] and hw["bf16_supported"],
        dataset_text_field="text",
        max_length=max_length,
        packing=False,
        seed=42,
        data_seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    train_output = trainer.train()
    eval_metrics = trainer.evaluate()

    # Save best LoRA adapter weights, adapter_config.json, and tokenizer metadata locally
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log_history = list(trainer.state.log_history or [])
    eval_loss = eval_metrics.get("eval_loss")
    if eval_loss is not None:
        log_history.append({"step": int(trainer.state.global_step), "eval_loss": float(eval_loss)})

    loss_curve_path = plot_loss_curve(
        log_history=log_history,
        output_path=out_dir / "loss_curve.png",
        title_suffix=f"{base_model_name.split('/')[-1]} · {hw['mode']}",
    )

    train_losses = [float(x["loss"]) for x in log_history if "loss" in x and x["loss"] is not None]
    eval_losses = [float(x["eval_loss"]) for x in log_history if "eval_loss" in x and x["eval_loss"] is not None]

    metrics_payload = {
        "base_model": base_model_name,
        "adapter_dir": str(adapter_dir),
        "dataset_path": str(dataset_path),
        "total_examples": len(records),
        "train_examples": len(train_ds),
        "eval_examples": len(eval_ds),
        "hardware_mode": hw["mode"],
        "cuda_available": hw["cuda_available"],
        "use_qlora": hw["use_qlora"],
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "target_modules": target_modules,
        "epochs": epochs,
        "global_steps": int(trainer.state.global_step),
        "initial_train_loss": train_losses[0] if train_losses else None,
        "final_train_loss": train_losses[-1] if train_losses else float(getattr(train_output, "training_loss", 0.0)),
        "final_eval_loss": eval_losses[-1] if eval_losses else None,
        "duration_seconds": round(time.perf_counter() - started_at, 2),
        "completed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "loss_curve_path": str(loss_curve_path),
        "log_history": log_history,
    }
    metrics_path = out_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ScholarSync AI local Qwen LoRA/QLoRA adapter.")
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL, help="Hugging Face base model ID.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Path to JSONL instruction dataset.")
    parser.add_argument("--output-dir", default=str(DEFAULT_ADAPTER_DIR), help="Directory to save PEFT LoRA adapter.")
    parser.add_argument("--outputs-dir", default=str(DEFAULT_OUTPUTS_DIR), help="Directory for loss curve & metrics.")
    parser.add_argument("--epochs", type=float, default=3.0, help="Number of training epochs.")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional step limit (-1 runs full epochs).")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device batch size.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--max-length", type=int, default=512, help="Max token sequence length.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha.")
    parser.add_argument("--local-files-only", action="store_true", help="Load base model from local cache only.")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    summary = train_lora_adapter(
        base_model_name=args.model,
        dataset_path=args.dataset,
        adapter_output_dir=args.output_dir,
        outputs_dir=args.outputs_dir,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        max_length=args.max_length,
        learning_rate=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        local_files_only=args.local_files_only,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, indent=2))
