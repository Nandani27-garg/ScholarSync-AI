"""Independent unit tests for the ScholarSync AI LoRA/QLoRA training pipeline."""

from __future__ import annotations

import json
from pathlib import Path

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
    assert len(records) >= 16
    tasks = {r.get("task") for r in records}
    assert "grounded_qa" in tasks
    assert "abstention" in tasks
    assert "summarization" in tasks
    assert "comparison" in tasks
    assert "research_gap" in tasks

    for rec in records:
        msgs = build_chat_messages(rec)
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        rendered = format_example_text(rec)
        assert rec["instruction"] in rendered
        assert rec["response"] in rendered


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
