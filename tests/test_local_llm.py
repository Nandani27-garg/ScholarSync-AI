"""Unit tests for strictly local PEFT LoRA LLM inference, validation, and offline embeddings."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from config import BASE_DIR, AppConfig, get_config
from core.embedding_manager import EmbeddingManager
from services.llm_service import (
    LLMService,
    LocalLoRAProvider,
    adapter_is_present,
    is_hf_model_cached,
    read_adapter_base_model,
)


def test_adapter_detection_and_base_model_reading(tmp_path: Path):
    adapter_dir = tmp_path / "adapter"
    assert adapter_is_present(adapter_dir) is False
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": 8, "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}),
        encoding="utf-8",
    )
    assert adapter_is_present(adapter_dir) is False
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
    assert adapter_is_present(adapter_dir) is True
    assert read_adapter_base_model(adapter_dir) == "Qwen/Qwen2.5-0.5B-Instruct"


def test_real_trained_adapter_and_base_model_present_locally():
    adapter_dir = BASE_DIR / "models" / "scholarsync-lora-adapter"
    assert adapter_is_present(adapter_dir) is True
    assert read_adapter_base_model(adapter_dir) == "Qwen/Qwen2.5-0.5B-Instruct"
    assert is_hf_model_cached("Qwen/Qwen2.5-0.5B-Instruct") is True

    svc = LLMService(config=replace(AppConfig(), lora_adapter_dir=adapter_dir, local_files_only=True))
    assert svc.is_configured() is True
    info = svc.get_provider_info()
    assert info["provider"] == "local_lora"
    assert info["adapter_ready"] == "yes"
    assert info["local_cached"] == "yes"


def test_local_lora_validation_errors_no_silent_external_fallback(tmp_path: Path):
    # 1. Missing required adapter returns explicit error
    missing_dir = tmp_path / "missing_adapter"
    svc_missing = LLMService(
        config=replace(AppConfig(), lora_adapter_dir=missing_dir, require_lora_adapter=True)
    )
    assert svc_missing.is_configured() is False
    resp_missing = svc_missing.generate("Test question")
    assert resp_missing.success is False
    assert "adapter" in resp_missing.error_message.lower()

    # 2. Base model mismatch between adapter_config.json and LOCAL_LLM_MODEL fails explicitly
    mismatch_dir = tmp_path / "mismatch_adapter"
    mismatch_dir.mkdir()
    (mismatch_dir / "adapter_config.json").write_text(
        json.dumps({"r": 8, "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}),
        encoding="utf-8",
    )
    (mismatch_dir / "adapter_model.safetensors").write_bytes(b"weights")
    prov_mismatch = LocalLoRAProvider(
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_dir=mismatch_dir,
    )
    ok, err = prov_mismatch.validate_setup()
    assert ok is False
    assert "mismatch" in err.lower()


def test_local_lora_provider_generation_with_mock_model(tmp_path: Path):
    import torch

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": 8, "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        chat_template = "mock"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        def __call__(self, text, return_tensors="pt", truncation=True, max_length=3072):
            return {"input_ids": torch.tensor([[10, 11, 12]])}

        def decode(self, token_ids, skip_special_tokens=True):
            return "Grounded answer citing [Paper1.pdf, p. 2]."

    class FakeModel:
        def generate(self, **kwargs):
            return torch.tensor([[10, 11, 12, 99, 100]])

    provider = LocalLoRAProvider(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir=adapter_dir,
        pipeline_loader=lambda: (FakeModel(), FakeTokenizer(), True, "cpu"),
    )
    resp = provider.generate("What is accuracy?", system_prompt="Be grounded.")
    assert resp.success is True
    assert resp.provider == "local_lora"
    assert resp.adapter_applied is True
    assert "+LoRA" in resp.model
    assert "[Paper1.pdf, p. 2]" in resp.text


def test_scholarsync_data_dir_env_relocation(monkeypatch, tmp_path: Path):
    custom_data = tmp_path / "persistent_volume"
    monkeypatch.setenv("SCHOLARSYNC_DATA_DIR", str(custom_data))
    cfg = get_config()
    assert cfg.data_dir == custom_data
    assert cfg.db_path == custom_data / "scholarsync.db"
    assert cfg.auth_db_path == custom_data / "users.db"


def test_offline_cached_embedding_manager():
    em = EmbeddingManager(model_name="all-MiniLM-L6-v2", local_files_only=True)
    vecs = em.embed_texts(["Retrieval augmented generation with local Qwen LoRA."])
    assert len(vecs) == 1
    assert len(vecs[0]) == 384
