"""Unit tests for strictly local PEFT LoRA LLM inference, validation, and offline embeddings."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from config import BASE_DIR, AppConfig, get_config
from core.embedding_manager import EmbeddingManager
from services.llm_service import (
    GeminiProvider,
    HuggingFaceInferenceProvider,
    LLMService,
    LocalLoRAProvider,
    _classify_api_error,
    adapter_is_present,
    is_hf_model_cached,
    read_adapter_base_model,
)
from training.push_adapter_to_hf import push_adapter_to_hf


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


def test_real_trained_adapter_and_base_model_present_locally(monkeypatch):
    monkeypatch.setattr("services.llm_service.detect_low_ram_or_cloud_env", lambda: False)
    adapter_dir = BASE_DIR / "models" / "scholarsync-lora-adapter"
    assert adapter_is_present(adapter_dir) is True
    assert read_adapter_base_model(adapter_dir) == "Qwen/Qwen2.5-0.5B-Instruct"
    assert is_hf_model_cached("Qwen/Qwen2.5-0.5B-Instruct") is True

    svc = LLMService(config=replace(AppConfig(), llm_mode="local", lora_adapter_dir=adapter_dir, local_files_only=True))
    assert svc.is_configured() is True
    info = svc.get_provider_info()
    assert info["provider"] == "local_lora"
    assert info["adapter_ready"] == "yes"
    assert info["local_cached"] == "yes"


def test_local_lora_validation_errors_no_silent_external_fallback(tmp_path: Path):
    # 1. Missing required adapter returns explicit error
    missing_dir = tmp_path / "missing_adapter"
    svc_missing = LLMService(
        config=replace(AppConfig(), llm_mode="local", lora_adapter_dir=missing_dir, require_lora_adapter=True)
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


def test_cloud_fallback_to_base_qwen_when_adapter_endpoint_unavailable():
    seen_targets: list[str] = []

    class FallbackClient:
        def __init__(self, target: str) -> None:
            self.target = target

        def chat_completion(self, messages, max_tokens=512, temperature=0.2):
            if "custom-adapter" in self.target:
                raise RuntimeError("404 Not Found: adapter endpoint not deployed")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Fallback base answer [Paper.pdf, p. 1]."))]
            )

    def factory(target: str, token: str):
        seen_targets.append(target)
        return FallbackClient(target)

    provider = HuggingFaceInferenceProvider(
        api_key="hf_SecretCloudToken123456",
        model="nandani27/custom-adapter",
        fallback_model="Qwen/Qwen2.5-1.5B-Instruct",
        max_retries=1,
        base_delay=0.0,
        client_factory=factory,
    )
    resp = provider.generate("Summarize Paper.pdf")
    assert resp.success is True
    assert resp.fallback_used is True
    assert resp.model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert seen_targets == ["nandani27/custom-adapter", "Qwen/Qwen2.5-1.5B-Instruct"]


def test_classify_api_error_ignores_hex_request_id_digits():
    from services.llm_service import _classify_api_error

    err = RuntimeError(
        "(Request ID: Root=1-6b2ce5e7-267b11d34688f4015d466791;1cdb477d) "
        "The requested model 'Qwen/Qwen2.5-1.5B-Instruct' is not supported by any provider."
    )
    err_type, _ = _classify_api_error(err)
    assert err_type == "model_not_found"


def test_hybrid_auto_mode_switches_to_cloud_on_low_ram(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("services.llm_service.detect_low_ram_or_cloud_env", lambda: True)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    cfg = replace(
        AppConfig(),
        llm_mode="auto",
        gemini_api_key="",
        hf_token="hf_cloud_token",
        hf_inference_model="Qwen/Qwen2.5-1.5B-Instruct",
        lora_adapter_dir=tmp_path / "missing",
    )
    svc = LLMService(config=cfg)
    assert svc.resolve_active_mode() == "cloud"
    assert svc.is_configured() is True
    info = svc.get_provider_info()
    assert info["provider"] == "hf_cloud"
    assert info["model"] == "Qwen/Qwen2.5-1.5B-Instruct"


def test_streamlit_cloud_uses_gemini_as_primary_cloud_fallback(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STREAMLIT_CLOUD", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaMockPrimaryCloudKey12345")
    monkeypatch.setenv("HF_TOKEN", "hf_secondary_token")
    cfg = replace(
        AppConfig(),
        llm_mode="auto",
        lora_adapter_dir=tmp_path / "missing",
    )
    svc = LLMService(config=cfg)
    assert svc.resolve_active_mode() == "cloud"
    assert svc.is_configured() is True
    info = svc.get_provider_info()
    assert info["provider"] == "gemini"
    assert info["mode"] == "Cloud Fallback Mode (Gemini)"
    assert info["model"] == cfg.gemini_model
    assert info["hf_adapter_repo"] == "nandani27/scholarsync-qwen-lora"

    # Also verify detection from st.secrets when env vars are absent
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    import streamlit as st

    monkeypatch.setattr(st, "secrets", {"GEMINI_API_KEY": "AIzaSecretsPrimaryKey12345"}, raising=False)
    cfg_secrets = replace(
        AppConfig(),
        llm_mode="auto",
        gemini_api_key="",
        lora_adapter_dir=tmp_path / "missing",
    )
    svc_secrets = LLMService(config=cfg_secrets)
    assert svc_secrets.is_configured() is True
    assert svc_secrets.get_provider_info()["provider"] == "gemini"
    assert isinstance(svc_secrets._build_cloud_provider(), GeminiProvider)


def test_streamlit_cloud_uses_hf_secondary_when_gemini_absent(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STREAMLIT_CLOUD", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    import streamlit as st

    monkeypatch.setattr(st, "secrets", {}, raising=False)
    cfg = replace(
        AppConfig(),
        llm_mode="auto",
        gemini_api_key="",
        hf_token="hf_secondary_token",
        hf_inference_model="meta-llama/Llama-3.1-8B-Instruct",
        hf_inference_endpoint="https://custom-endpoint.endpoints.huggingface.cloud",
        lora_adapter_dir=tmp_path / "missing",
    )
    svc = LLMService(config=cfg)
    assert svc.resolve_active_mode() == "cloud"
    assert svc.is_configured() is True
    info = svc.get_provider_info()
    assert info["provider"] == "hf_cloud"
    assert isinstance(svc._build_cloud_provider(), HuggingFaceInferenceProvider)


def test_gemini_provider_retry_fallback_and_secret_redaction():
    called_models: list[str] = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            called_models.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("503 UNAVAILABLE for key AIzaSecretLeakValue999999")
            return SimpleNamespace(text="Grounded Gemini response [Paper.pdf, p. 3].")

    prov = GeminiProvider(
        api_key="AIzaSecretLeakValue999999",
        model="gemini-3.5-flash-lite",
        fallback_models=("gemini-2.5-flash-lite",),
        max_retries=2,
        base_delay=0.0,
        client_factory=lambda _key: SimpleNamespace(models=FakeModels()),
    )
    resp = prov.generate("Explain retrieval.", system_prompt="Be grounded.")
    assert resp.success is True
    assert resp.provider == "gemini"
    assert resp.model == "gemini-2.5-flash-lite"
    assert resp.fallback_used is True
    assert resp.attempts == 3
    assert called_models == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]

    err_type, err_msg = _classify_api_error(RuntimeError("403 PERMISSION_DENIED AIzaSecretLeakValue999999"))
    assert err_type == "invalid_key"
    assert "AIzaSecretLeakValue999999" not in err_msg
    assert "credentials" in err_msg.lower()


def test_push_adapter_to_hf_missing_token_and_403_errors(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACEHUB_API_TOKEN", raising=False)
    monkeypatch.delenv("HF_API_TOKEN", raising=False)
    monkeypatch.setattr("training.push_adapter_to_hf.BASE_DIR", tmp_path)

    with pytest.raises(RuntimeError, match="HF_TOKEN is missing"):
        push_adapter_to_hf(adapter_dir=tmp_path, token="")

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")

    class ReadOnlyApi:
        def whoami(self):
            return {"name": "nandani27"}

        def create_repo(self, **kwargs):
            raise RuntimeError("403 Forbidden: You don't have the rights to create a model")

    with pytest.raises(PermissionError, match="Fine-grained token"):
        push_adapter_to_hf(
            repo_id="nandani27/scholarsync-qwen-lora",
            adapter_dir=adapter_dir,
            token="hf_readonly_token",
            api_factory=lambda tok: ReadOnlyApi(),
        )
