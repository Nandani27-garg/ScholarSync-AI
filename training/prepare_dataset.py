"""Reproducible dataset cleaning, deduplication, and validation pipeline for ScholarSync AI LoRA."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from config import BASE_DIR, INSUFFICIENT_EVIDENCE_MESSAGE

DEFAULT_RAW_PATH = BASE_DIR / "training" / "data" / "research_qa.jsonl"
REQUIRED_FIELDS = ("instruction", "response")


def clean_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines without altering citations or LaTeX."""
    cleaned = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def standardize_abstention(task: str, response: str) -> str:
    """Ensure abstention targets consistently include the canonical refusal phrase."""
    if task != "abstention":
        return response
    lower = response.lower()
    if INSUFFICIENT_EVIDENCE_MESSAGE.lower() in lower:
        return response
    if "cannot be established from the uploaded documents" in lower:
        return re.sub(
            r"The answer cannot be established from the uploaded documents\.?",
            INSUFFICIENT_EVIDENCE_MESSAGE,
            response,
            flags=re.IGNORECASE,
        )
    return f"{INSUFFICIENT_EVIDENCE_MESSAGE} {response}".strip()


def prepare_instruction_dataset(
    input_path: Path | str = DEFAULT_RAW_PATH,
    output_path: Path | str | None = None,
    min_response_chars: int = 12,
) -> dict[str, Any]:
    """
    Validate, clean, standardize abstentions, deduplicate, and inspect split balance
    for a JSONL instruction-tuning dataset.
    """
    in_path = Path(input_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {in_path}")

    seen_keys: set[tuple[str, str]] = set()
    cleaned_records: list[dict[str, str]] = []
    skipped_invalid = 0
    skipped_duplicates = 0

    with in_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                skipped_invalid += 1
                continue

            if not isinstance(row, dict):
                skipped_invalid += 1
                continue

            instruction = clean_text(str(row.get("instruction", "")))
            response = clean_text(str(row.get("response", "")))
            context = clean_text(str(row.get("context", "")))
            system = clean_text(str(row.get("system", "")))
            task = clean_text(str(row.get("task", "grounded_qa"))) or "grounded_qa"

            if not instruction or len(response) < min_response_chars:
                skipped_invalid += 1
                continue

            response = standardize_abstention(task, response)
            dedup_key = (instruction.lower(), context.lower())
            if dedup_key in seen_keys:
                skipped_duplicates += 1
                continue
            seen_keys.add(dedup_key)

            cleaned_records.append(
                {
                    "task": task,
                    "system": system
                    or (
                        "You are ScholarSync AI, an academic research assistant. Answer strictly from "
                        "the provided context with [Document, p. Page] citations. If evidence is missing, say: "
                        f'"{INSUFFICIENT_EVIDENCE_MESSAGE}"'
                    ),
                    "instruction": instruction,
                    "context": context,
                    "response": response,
                }
            )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "\n".join(json.dumps(rec, ensure_ascii=False) for rec in cleaned_records) + "\n",
            encoding="utf-8",
        )

    task_counts = dict(Counter(r["task"] for r in cleaned_records))
    return {
        "input_path": str(in_path),
        "output_path": str(output_path or in_path),
        "total_clean_examples": len(cleaned_records),
        "skipped_invalid": skipped_invalid,
        "skipped_duplicates": skipped_duplicates,
        "task_distribution": task_counts,
        "records": cleaned_records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean, deduplicate, and validate ScholarSync AI training JSONL.")
    parser.add_argument("--input", default=str(DEFAULT_RAW_PATH), help="Input JSONL dataset path.")
    parser.add_argument("--output", default=str(DEFAULT_RAW_PATH), help="Output cleaned JSONL dataset path.")
    args = parser.parse_args()
    report = prepare_instruction_dataset(input_path=args.input, output_path=args.output)
    summary = {k: v for k, v in report.items() if k != "records"}
    print(json.dumps(summary, indent=2))
