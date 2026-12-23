"""Evaluate Base Model vs. Fine-Tuned Local LoRA Adapter on held-out research QA tasks."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Optional

from config import BASE_DIR, INSUFFICIENT_EVIDENCE_MESSAGE
from core.citation_manager import CitationManager
from core.evaluation_engine import compute_token_f1_relevance
from services.llm_service import LocalLoRAProvider
from training.prepare_dataset import prepare_instruction_dataset

DEFAULT_DATASET_PATH = BASE_DIR / "training" / "data" / "research_qa.jsonl"
DEFAULT_ADAPTER_DIR = BASE_DIR / "models" / "scholarsync-lora-adapter"
DEFAULT_EVAL_OUT = BASE_DIR / "training" / "outputs" / "base_vs_lora_eval.json"


def _content_tokens(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower())
        if w not in {"the", "and", "for", "with", "that", "this", "from", "are", "was"}
    }


def _extract_context_doc_pages(context: str) -> set[tuple[str, int]]:
    """Extract (document_name_lower, page_number) pairs from context headers like [Doc.pdf | p. 2]."""
    matches = re.findall(r"\[([^|\]]+?)\s*\|\s*p\.\s*(\d+)\]", context or "", flags=re.IGNORECASE)
    return {(doc.strip().lower(), int(pg)) for doc, pg in matches}


def score_prediction(
    prediction: str,
    reference: str,
    context: str,
    task: str,
) -> dict[str, Any]:
    """Compute transparent Answer Relevance, Context Relevance, Citation Correctness, and Hallucination indicators."""
    pred = (prediction or "").strip()
    clean_ref = re.sub(r"\[[^\]]+\]", " ", reference or "").strip()
    ans_rel = compute_token_f1_relevance(pred, clean_ref)

    pred_toks = _content_tokens(pred)
    ctx_toks = _content_tokens(context)
    ctx_rel = (len(pred_toks & ctx_toks) / len(pred_toks)) if pred_toks else 0.0

    ctx_pairs = _extract_context_doc_pages(context)
    cited_pairs = CitationManager.extract_referenced_pages(pred)
    if cited_pairs:
        valid = sum(
            1
            for doc, pg in cited_pairs
            if any((doc.lower() in cd or cd in doc.lower()) and pg == cp for cd, cp in ctx_pairs)
        )
        cite_acc = valid / len(cited_pairs)
    else:
        cite_acc = 1.0 if task == "abstention" else 0.0

    lower_pred = pred.lower()
    abstained = (
        INSUFFICIENT_EVIDENCE_MESSAGE.lower() in lower_pred
        or "cannot be established from the uploaded documents" in lower_pred
        or "not enough information" in lower_pred
        or "insufficient information" in lower_pred
    )

    # Hallucination heuristic:
    # - On abstention tasks: failure to abstain counts as hallucinated answer (1.0 vs 0.0).
    # - On grounded tasks: numeric tokens in prediction absent from context indicate numeric fabrication.
    if task == "abstention":
        hallucinated = 0.0 if abstained else 1.0
    else:
        pred_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", pred))
        ctx_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", context))
        unseen_nums = [n for n in pred_nums if n not in ctx_nums]
        hallucinated = (len(unseen_nums) / len(pred_nums)) if pred_nums else 0.0

    return {
        "answer_relevance": round(ans_rel, 4),
        "context_relevance": round(ctx_rel, 4),
        "citation_correctness": round(cite_acc, 4),
        "hallucination_rate": round(hallucinated, 4),
        "abstained": abstained,
    }


def evaluate_base_vs_lora(
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    adapter_dir: Path | str = DEFAULT_ADAPTER_DIR,
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    max_eval_samples: int = 10,
    local_files_only: bool = True,
    output_path: Optional[Path | str] = DEFAULT_EVAL_OUT,
) -> dict[str, Any]:
    """Run identical test prompts through Base Model vs. LoRA Fine-Tuned Model and compare metrics."""
    from datasets import Dataset

    prep = prepare_instruction_dataset(dataset_path)
    ds = Dataset.from_list(prep["records"]).train_test_split(test_size=0.2, seed=42)
    eval_items = list(ds["test"])[: max(1, int(max_eval_samples))]

    base_provider = LocalLoRAProvider(
        base_model=base_model,
        adapter_dir=adapter_dir,
        local_files_only=local_files_only,
        apply_adapter=False,
    )
    lora_provider = LocalLoRAProvider(
        base_model=base_model,
        adapter_dir=adapter_dir,
        local_files_only=local_files_only,
        require_adapter=True,
        apply_adapter=True,
    )

    def _run_suite(provider: LocalLoRAProvider) -> dict[str, Any]:
        rows = []
        for item in eval_items:
            prompt = f"Context:\n{item['context']}\n\nTask:\n{item['instruction']}"
            resp = provider.generate(
                prompt=prompt,
                system_prompt=item["system"],
                temperature=0.0,
                max_tokens=256,
            )
            if not resp.success:
                raise RuntimeError(resp.error_message)
            metrics = score_prediction(
                prediction=resp.text,
                reference=item["response"],
                context=item["context"],
                task=item["task"],
            )
            metrics["task"] = item["task"]
            metrics["instruction"] = item["instruction"]
            metrics["prediction_preview"] = resp.text[:200]
            rows.append(metrics)

        n = len(rows)
        return {
            "num_samples": n,
            "avg_answer_relevance": round(sum(r["answer_relevance"] for r in rows) / n, 4),
            "avg_context_relevance": round(sum(r["context_relevance"] for r in rows) / n, 4),
            "avg_citation_correctness": round(sum(r["citation_correctness"] for r in rows) / n, 4),
            "avg_hallucination_rate": round(sum(r["hallucination_rate"] for r in rows) / n, 4),
            "items": rows,
        }

    base_res = _run_suite(base_provider)
    lora_res = _run_suite(lora_provider)
    payload = {
        "base_model": base_model,
        "adapter_dir": str(adapter_dir),
        "dataset_path": str(dataset_path),
        "base_model_metrics": base_res,
        "fine_tuned_lora_metrics": lora_res,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Base Model vs. LoRA Adapter on held-out research QA.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter-dir", default=str(DEFAULT_ADAPTER_DIR))
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_EVAL_OUT))
    args = parser.parse_args()
    res = evaluate_base_vs_lora(
        base_model=args.model,
        adapter_dir=args.adapter_dir,
        dataset_path=args.dataset,
        max_eval_samples=args.max_samples,
        local_files_only=not args.allow_download,
        output_path=args.out,
    )
    print(
        json.dumps(
            {
                "base_model_metrics": {k: v for k, v in res["base_model_metrics"].items() if k != "items"},
                "fine_tuned_lora_metrics": {k: v for k, v in res["fine_tuned_lora_metrics"].items() if k != "items"},
            },
            indent=2,
        )
    )
