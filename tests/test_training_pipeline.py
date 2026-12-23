"""Independent unit tests for dataset preparation, LoRA/QLoRA training helpers, and Base-vs-LoRA scoring."""

from __future__ import annotations

import json
from pathlib import Path

from config import INSUFFICIENT_EVIDENCE_MESSAGE
from training.evaluate_model import score_prediction
from training.prepare_dataset import prepare_instruction_dataset
from training.train import (
    DEFAULT_DATASET_PATH,
    build_chat_messages,
    detect_hardware_profile,
    format_example_text,
    load_instruction_dataset,
    plot_loss_curve,
)


def test_sample_instruction_dataset_is_valid_and_covers_all_tasks():
    records = load_instruction_dataset(DEFAULT_DATASET_PATH)
    assert len(records) >= 50
    tasks = {r.get("task") for r in records}
    assert {"grounded_qa", "abstention", "summarization", "comparison", "research_gap"}.issubset(tasks)

    for rec in records:
        msgs = build_chat_messages(rec)
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        rendered = format_example_text(rec)
        assert rec["instruction"] in rendered
        assert rec["response"] in rendered


def test_prepare_dataset_deduplicates_and_standardizes_abstention(tmp_path: Path):
    raw_path = tmp_path / "raw.jsonl"
    out_path = tmp_path / "clean.jsonl"
    rows = [
        {"task": "grounded_qa", "instruction": "Q1", "context": "C1", "response": "Answer 1 [a.pdf, p. 1]."},
        {"task": "grounded_qa", "instruction": "Q1", "context": "C1", "response": "Duplicate answer long enough."},
        {"task": "abstention", "instruction": "Q2", "context": "C2", "response": "The answer cannot be established from the uploaded documents."},
        {"task": "grounded_qa", "instruction": "", "context": "C3", "response": "Invalid"},
    ]
    raw_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    res = prepare_instruction_dataset(raw_path, output_path=out_path)
    assert res["total_clean_examples"] == 2
    assert res["skipped_duplicates"] == 1
    assert res["skipped_invalid"] == 1
    cleaned = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert INSUFFICIENT_EVIDENCE_MESSAGE in cleaned[1]["response"]


def test_hardware_detection_returns_valid_lora_profile():
    hw = detect_hardware_profile()
    assert "cuda_available" in hw
    assert "use_qlora" in hw
    assert "mode" in hw
    if not hw["cuda_available"]:
        assert hw["use_qlora"] is False
        assert "CPU" in hw["mode"]


def test_plot_loss_curve_creates_png_and_handles_eval_points(tmp_path: Path):
    history = [
        {"step": 1, "loss": 2.45},
        {"step": 2, "loss": 2.10},
        {"step": 3, "loss": 1.82, "eval_loss": 1.95},
        {"step": 4, "loss": 1.55},
        {"step": 4, "eval_loss": 1.70},
    ]
    out_png = tmp_path / "loss_curve.png"
    res = plot_loss_curve(history, out_png, title_suffix="Test Run")
    assert res.exists()
    assert res.stat().st_size > 2000


def test_evaluate_model_scoring_logic():
    ctx = "[MediRAG_2024.pdf | p. 2] MediRAG achieved 84.6% accuracy on PubMedQA."
    good = score_prediction(
        prediction="MediRAG achieved 84.6% accuracy on PubMedQA [MediRAG_2024.pdf, p. 2].",
        reference="MediRAG achieved 84.6% accuracy on PubMedQA [MediRAG_2024.pdf, p. 2].",
        context=ctx,
        task="grounded_qa",
    )
    assert good["answer_relevance"] == 1.0
    assert good["citation_correctness"] == 1.0
    assert good["hallucination_rate"] == 0.0

    hallucinated_num = score_prediction(
        prediction="MediRAG achieved 99.1% accuracy [FakePaper.pdf, p. 9].",
        reference=INSUFFICIENT_EVIDENCE_MESSAGE,
        context=ctx,
        task="abstention",
    )
    assert hallucinated_num["hallucination_rate"] == 1.0
    assert hallucinated_num["citation_correctness"] == 0.0
