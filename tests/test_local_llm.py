"""Unit tests for LocalLoRAProvider, HuggingFaceInferenceProvider, Hybrid Mode, and offline embeddings."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from config import AppConfig
from core.embedding_manager import EmbeddingManager
from services.llm_service import (
    HuggingFaceInferenceProvider,
    LLMService,
    LocalLoRAProvider,
    adapter_is_present,
)


def test_adapter_detection(tmp_path: Path):
    adapter_dir = tmp_path / "adapter"
    assert adapter_is_present(adapter_dir) is False
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
    assert adapter_is_present(adapter_dir) is False
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
    assert adapter_is_present(adapter_dir) is True


def test_local_lora_provider_generation_with_mock_model(tmp_path: Path):
    import torch

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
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
    assert "+LoRA" in resp.model
    assert "[Paper1.pdf, p. 2]" in resp.text


def test_huggingface_cloud_fallback_retries_and_redacts_token():
    calls = {"n": 0}

    class FakeHFClient:
        def chat_completion(self, messages, max_tokens=512, temperature=0.2):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("503 Service Unavailable loading model")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Cloud fallback response [Doc.pdf, p. 1]."))]
            )

    provider = HuggingFaceInferenceProvider(
        api_key="hf_SecretTestToken123456",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        max_retries=2,
        base_delay=0.0,
        client_factory=lambda m, t: FakeHFClient(),
    )
    resp = provider.generate("Summarize Doc.pdf")
    assert resp.success is True
    assert resp.provider == "hf_cloud"
    assert resp.attempts == 2
    assert "Cloud fallback response" in resp.text

    # Verify missing token is handled cleanly without crashing
    no_key = HuggingFaceInferenceProvider(api_key="", model="Qwen/Qwen2.5-1.5B-Instruct")
    missing_resp = no_key.generate("Hello")
    assert missing_resp.success is False
    assert missing_resp.error_type == "missing_key"

    # Verify secret token never leaks on 401
    class UnauthorizedClient:
        def chat_completion(self, **kwargs):
            raise RuntimeError("401 Unauthorized hf_ShouldNeverLeak123456")

    bad_provider = HuggingFaceInferenceProvider(
        api_key="hf_ShouldNeverLeak123456",
        client_factory=lambda m, t: UnauthorizedClient(),
    )
    bad_resp = bad_provider.generate("Hello")
    assert bad_resp.success is False
    assert bad_resp.error_type == "invalid_key"
    assert "hf_ShouldNeverLeak123456" not in bad_resp.error_message


def test_hybrid_mode_auto_resolution_cloud_vs_local(monkeypatch, tmp_path: Path):
    adapter_dir = tmp_path / "scholarsync-lora-adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")

    cfg = replace(
        AppConfig(),
        llm_mode="auto",
        local_llm_model="Qwen/Qwen2.5-0.5B-Instruct",
        lora_adapter_dir=adapter_dir,
        hf_token="hf_test_cloud_token",
    )

    # Non-cloud local machine with adapter present -> Local Fine-Tuned Mode
    monkeypatch.setattr("services.llm_service.detect_low_ram_or_cloud_env", lambda: False)
    svc_local = LLMService(config=cfg)
    assert svc_local.resolve_active_mode() == "local"
    info_local = svc_local.get_provider_info()
    assert "Local" in info_local["mode"]
    assert info_local["adapter_ready"] == "yes"

    # Low-RAM cloud host (Streamlit Community Cloud) -> Cloud Lightweight Fallback Mode
    monkeypatch.setattr("services.llm_service.detect_low_ram_or_cloud_env", lambda: True)
    svc_cloud = LLMService(config=cfg)
    assert svc_cloud.resolve_active_mode() == "cloud"
    info_cloud = svc_cloud.get_provider_info()
    assert "Cloud" in info_cloud["mode"]
    assert svc_cloud.is_configured() is True


def test_offline_cached_embedding_manager():
    em = EmbeddingManager(model_name="all-MiniLM-L6-v2", local_files_only=True)
    vecs = em.embed_texts(["Retrieval augmented generation with local Qwen LoRA."])
    assert len(vecs) == 1
    assert len(vecs[0]) == 384


def test_hf_token_detected_from_env_and_st_secrets(monkeypatch):
    import streamlit as st

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACEHUB_API_TOKEN", raising=False)
    monkeypatch.delenv("HF_API_TOKEN", raising=False)

    # 1. Detected from os.getenv("HF_TOKEN")
    monkeypatch.setenv("HF_TOKEN", "hf_env_detected_token")
    cfg_env = replace(AppConfig(), llm_mode="cloud")
    svc_env = LLMService(config=cfg_env)
    assert svc_env.is_configured() is True
    assert svc_env._effective_hf_token() == "hf_env_detected_token"

    # 2. Detected from st.secrets.get("HF_TOKEN") even when env var is absent and cfg.hf_token is empty
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(st, "secrets", {"HF_TOKEN": "hf_st_secrets_token"}, raising=False)
    cfg_empty = replace(AppConfig(), llm_mode="cloud", hf_token="")
    svc_secrets = LLMService(config=cfg_empty)
    assert svc_secrets.is_configured() is True
    assert svc_secrets._effective_hf_token() == "hf_st_secrets_token"
    assert AppConfig().hf_token == "hf_st_secrets_token"


def test_hf_adapter_repo_in_provider_info_and_custom_endpoint():
    cfg = replace(
        AppConfig(),
        llm_mode="cloud",
        hf_token="hf_dummy_token",
        hf_adapter_repo="nandani27/scholarsync-qwen-lora",
        hf_inference_endpoint="https://custom-endpoint.endpoints.huggingface.cloud",
    )
    svc = LLMService(config=cfg)
    info = svc.get_provider_info()
    assert info["provider"] == "cloud"
    assert info["hf_adapter_repo"] == "nandani27/scholarsync-qwen-lora"
    assert info["model"] == "https://custom-endpoint.endpoints.huggingface.cloud"

    seen = {}

    class EndpointClient:
        def chat_completion(self, messages, max_tokens=512, temperature=0.2):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Endpoint OK"))])

    def factory(model_or_url, token):
        seen["target"] = model_or_url
        return EndpointClient()

    prov = HuggingFaceInferenceProvider(
        api_key="hf_dummy_token",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        endpoint_url="https://custom-endpoint.endpoints.huggingface.cloud",
        adapter_repo="nandani27/scholarsync-qwen-lora",
        client_factory=factory,
    )
    resp = prov.generate("Test")
    assert resp.success is True
    assert seen["target"] == "https://custom-endpoint.endpoints.huggingface.cloud"
