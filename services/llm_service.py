"""Modular Hybrid LLM Service: Local Open-Source Qwen + PEFT LoRA & Cloud Lightweight Fallback."""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from config import AppConfig, _read_secret_or_env, get_config

logger = logging.getLogger(__name__)

_TRANSIENT_ERROR_TYPES = {"rate_limit", "unavailable", "timeout"}
_FALLBACK_ELIGIBLE_ERROR_TYPES = {
    "rate_limit",
    "unavailable",
    "timeout",
    "model_not_found",
    "empty_response",
    "api_error",
}
_LOCAL_MODEL_CACHE: dict[tuple[str, str, bool], tuple[Any, Any, bool, str]] = {}


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    success: bool = True
    error_type: str = ""
    error_message: str = ""
    fallback_used: bool = False
    attempts: int = 1


class BaseLLMProvider(Protocol):
    """Protocol for modular LLM backends (LocalLoRA, HuggingFaceCloud, Gemini, Mock)."""

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse: ...


def _classify_api_error(exc: Exception) -> tuple[str, str]:
    """Return a sanitized (error_type, user_friendly_message) without leaking secrets."""
    msg = str(exc)
    msg = re.sub(
        r"(AIza[0-9A-Za-z\-_]{10,}|AQ\.[0-9A-Za-z\-_.]{10,}|hf_[0-9A-Za-z]{10,}|sk-[0-9A-Za-z\-_]{10,}|gsk_[0-9A-Za-z\-_]{10,})",
        "[REDACTED]",
        msg,
    )
    lower = msg.lower()
    if (
        "api_key" in lower
        or "api key" in lower
        or "permission_denied" in lower
        or "unauthorized" in lower
        or "401" in lower
        or "403" in lower
        or ("invalid" in lower and "key" in lower)
        or ("invalid" in lower and "token" in lower)
    ):
        return "invalid_key", "Credentials appear invalid or unauthorized. Please check Settings or environment secrets."
    if "404" in lower or "not_found" in lower or "no longer available" in lower or "deprecated" in lower:
        return "model_not_found", f"Requested model is unavailable ({msg[:180]})."
    if "503" in lower or "unavailable" in lower or "overloaded" in lower or "502" in lower or "504" in lower or "500" in lower:
        return "unavailable", "Inference service is temporarily unavailable (503/5xx). Retrying automatically."
    if "429" in lower or "rate limit" in lower or "quota" in lower or "resource_exhausted" in lower:
        return "rate_limit", "Inference rate limit or quota exceeded (429). Retrying with backoff."
    if "timeout" in lower or "timed out" in lower or "deadline" in lower:
        return "timeout", "The inference request timed out. Retrying automatically."
    return "api_error", f"LLM generation failed: {msg[:280]}"


def detect_low_ram_or_cloud_env() -> bool:
    """Detect constrained cloud environments (e.g. Streamlit Community Cloud 1 GB RAM)."""
    if os.getenv("STREAMLIT_SHARING_MODE") or os.getenv("STREAMLIT_CLOUD"):
        return True
    if os.getenv("HOME", "").startswith("/home/adminuser") or Path("/mount/src").exists():
        return True
    try:
        import psutil

        total_gb = psutil.virtual_memory().total / (1024**3)
        if total_gb < 3.0:
            return True
    except Exception:
        pass
    return False


def adapter_is_present(adapter_dir: Path | str) -> bool:
    """Check whether a saved PEFT LoRA adapter exists on disk."""
    path = Path(adapter_dir)
    if not path.is_dir():
        return False
    has_cfg = (path / "adapter_config.json").exists()
    has_weights = (path / "adapter_model.safetensors").exists() or (path / "adapter_model.bin").exists()
    return has_cfg and has_weights


def is_hf_model_cached(model_name: str) -> bool:
    """Check whether a Hugging Face model snapshot already exists in the local cache."""
    if not model_name:
        return False
    local_path = Path(model_name)
    if local_path.is_dir():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=model_name, filename="config.json")
        return isinstance(cached, str) and Path(cached).exists()
    except Exception:
        return False


class LocalLoRAProvider:
    """Local open-source LLM inference using transformers + PEFT LoRA adapters (offline capable)."""

    def __init__(
        self,
        base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir: Optional[Path | str] = None,
        local_files_only: bool = False,
        cpu_max_new_tokens: int = 384,
        pipeline_loader: Optional[Callable[[], tuple[Any, Any, bool, str]]] = None,
    ) -> None:
        self.base_model = (base_model or "Qwen/Qwen2.5-0.5B-Instruct").strip()
        self.adapter_dir = Path(adapter_dir) if adapter_dir else (get_config().lora_adapter_dir)
        self.local_files_only = bool(local_files_only)
        self.cpu_max_new_tokens = max(64, int(cpu_max_new_tokens))
        self._pipeline_loader = pipeline_loader

    def has_adapter(self) -> bool:
        return adapter_is_present(self.adapter_dir)

    def _load_model_and_tokenizer(self) -> tuple[Any, Any, bool, str]:
        if self._pipeline_loader is not None:
            return self._pipeline_loader()

        cache_key = (self.base_model, str(self.adapter_dir.resolve()), self.local_files_only)
        if cache_key in _LOCAL_MODEL_CACHE:
            return _LOCAL_MODEL_CACHE[cache_key]

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cuda_ok = bool(torch.cuda.is_available())
        adapter_ok = self.has_adapter()

        tok_source = str(self.adapter_dir) if (adapter_ok and (self.adapter_dir / "tokenizer_config.json").exists()) else self.base_model
        try:
            tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=self.local_files_only)
        except Exception:
            if not self.local_files_only:
                tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=True)
            else:
                raise
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs: dict[str, Any] = {
            "local_files_only": self.local_files_only,
            "low_cpu_mem_usage": True,
        }
        if cuda_ok:
            model_kwargs["torch_dtype"] = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float16
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = torch.float32

        try:
            model = AutoModelForCausalLM.from_pretrained(self.base_model, **model_kwargs)
        except Exception:
            if not self.local_files_only:
                model_kwargs["local_files_only"] = True
                model = AutoModelForCausalLM.from_pretrained(self.base_model, **model_kwargs)
            else:
                raise

        if adapter_ok and importlib.util.find_spec("peft") is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(self.adapter_dir), is_trainable=False)

        model.eval()
        device = str(next(model.parameters()).device) if any(True for _ in model.parameters()) else "cpu"
        entry = (model, tokenizer, adapter_ok, device)
        _LOCAL_MODEL_CACHE[cache_key] = entry
        return entry

    def _format_prompt(self, tokenizer: Any, prompt: str, system_prompt: str) -> str:
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})
        if getattr(tokenizer, "chat_template", None):
            try:
                return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            except Exception:
                pass
        sys_txt = f"<|system|>\n{system_prompt.strip()}\n" if system_prompt.strip() else ""
        return f"{sys_txt}<|user|>\n{prompt.strip()}\n<|assistant|>\n"

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        try:
            import torch

            model, tokenizer, adapter_ok, device = self._load_model_and_tokenizer()
            rendered = self._format_prompt(tokenizer, prompt=prompt, system_prompt=system_prompt)
            inputs = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=3072)
            if device != "cpu":
                inputs = {k: v.to(device) for k, v in inputs.items()}

            is_cpu = str(device).startswith("cpu")
            new_tokens = min(int(max_tokens), self.cpu_max_new_tokens) if is_cpu else min(int(max_tokens), 1024)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max(32, new_tokens),
                "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            }
            if temperature > 0.05:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = min(float(temperature), 1.0)
                gen_kwargs["top_p"] = 0.9
            else:
                gen_kwargs["do_sample"] = False

            with torch.no_grad():
                output_ids = model.generate(**inputs, **gen_kwargs)

            input_len = int(inputs["input_ids"].shape[-1])
            generated_ids = output_ids[0][input_len:]
            text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            provider_label = "local_lora" if adapter_ok else "local_base"
            model_label = f"{self.base_model} (+LoRA)" if adapter_ok else self.base_model

            if not text:
                return LLMResponse(
                    text="",
                    model=model_label,
                    provider=provider_label,
                    success=False,
                    error_type="empty_response",
                    error_message="Local model returned an empty response.",
                )
            return LLMResponse(text=text, model=model_label, provider=provider_label, success=True)
        except Exception as exc:
            err_msg = str(exc)
            if self.local_files_only and ("not found" in err_msg.lower() or "cache" in err_msg.lower() or "connect" in err_msg.lower()):
                return LLMResponse(
                    text="",
                    model=self.base_model,
                    provider="local_lora",
                    success=False,
                    error_type="model_not_cached",
                    error_message=(
                        f"Offline mode is enabled (`local_files_only=True`), but '{self.base_model}' "
                        "is not downloaded in the local Hugging Face cache yet."
                    ),
                )
            return LLMResponse(
                text="",
                model=self.base_model,
                provider="local_lora",
                success=False,
                error_type="local_inference_error",
                error_message=f"Local model inference failed: {err_msg[:260]}",
            )


class HuggingFaceInferenceProvider:
    """Cloud Lightweight Fallback Mode using Hugging Face InferenceClient (low-RAM Streamlit Cloud safe)."""

    def __init__(
        self,
        api_key: str,
        model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        endpoint_url: str = "",
        adapter_repo: str = "",
        max_retries: int = 3,
        base_delay: float = 1.0,
        timeout_sec: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        client_factory: Optional[Callable[[str, str], Any]] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = (model or "Qwen/Qwen2.5-1.5B-Instruct").strip()
        self.endpoint_url = (endpoint_url or "").strip()
        self.adapter_repo = (adapter_repo or "").strip()
        self.max_retries = max(1, int(max_retries))
        self.base_delay = max(0.0, float(base_delay))
        self.timeout_sec = timeout_sec
        self._sleep = sleep_fn
        self._client_factory = client_factory

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        if not self.api_key and not self.endpoint_url:
            return LLMResponse(
                text="",
                model=self.model,
                provider="hf_cloud",
                success=False,
                error_type="missing_key",
                error_message="HF_TOKEN is not configured for Cloud Lightweight Fallback Mode. Set HF_TOKEN in st.secrets or Settings.",
            )

        try:
            if self._client_factory is not None:
                client = self._client_factory(self.endpoint_url or self.model, self.api_key)
            else:
                from huggingface_hub import InferenceClient

                client = InferenceClient(
                    model=self.endpoint_url or self.model,
                    token=self.api_key or None,
                    timeout=self.timeout_sec,
                )
        except Exception as exc:
            err_type, err_msg = _classify_api_error(exc)
            return LLMResponse(
                text="",
                model=self.model,
                provider="hf_cloud",
                success=False,
                error_type=err_type,
                error_message=err_msg,
            )

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        last_err_type = "api_error"
        last_err_msg = "Hugging Face Inference request failed."
        for attempt in range(self.max_retries):
            try:
                text = ""
                if hasattr(client, "chat_completion"):
                    resp = client.chat_completion(
                        messages=messages,
                        max_tokens=min(int(max_tokens), 1024),
                        temperature=max(0.01, float(temperature)),
                    )
                    choices = getattr(resp, "choices", None) or []
                    if choices:
                        msg_obj = getattr(choices[0], "message", None)
                        text = (getattr(msg_obj, "content", None) or "").strip()
                if not text and hasattr(client, "text_generation"):
                    full_prompt = f"{system_prompt}\n\n{prompt}".strip()
                    text = str(
                        client.text_generation(
                            full_prompt,
                            max_new_tokens=min(int(max_tokens), 1024),
                            temperature=max(0.01, float(temperature)),
                        )
                    ).strip()
                if text:
                    return LLMResponse(
                        text=text,
                        model=self.endpoint_url or self.model,
                        provider="hf_cloud",
                        success=True,
                        attempts=attempt + 1,
                    )
                last_err_type = "empty_response"
                last_err_msg = "Cloud inference returned an empty response."
                break
            except Exception as exc:
                err_type, err_msg = _classify_api_error(exc)
                last_err_type = err_type
                last_err_msg = err_msg
                if err_type == "invalid_key" or err_type not in _TRANSIENT_ERROR_TYPES:
                    break
                if attempt < self.max_retries - 1 and self.base_delay > 0:
                    self._sleep(self.base_delay * (2**attempt))

        return LLMResponse(
            text="",
            model=self.endpoint_url or self.model,
            provider="hf_cloud",
            success=False,
            error_type=last_err_type,
            error_message=last_err_msg,
            attempts=self.max_retries,
        )


class GeminiProvider:
    """Optional legacy cloud provider using the Google GenAI SDK with retries and model fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        fallback_models: Optional[tuple[str, ...] | list[str]] = None,
        max_retries: int = 3,
        base_delay: float = 1.0,
        timeout_sec: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        client_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip() or "gemini-3.5-flash-lite"
        raw_fallbacks = list(fallback_models or ("gemini-2.5-flash-lite", "gemini-3.5-flash"))
        seen = {self.model}
        self.fallback_models: list[str] = []
        for fb in raw_fallbacks:
            fb_clean = fb.strip()
            if fb_clean and fb_clean not in seen:
                seen.add(fb_clean)
                self.fallback_models.append(fb_clean)
        self.max_retries = max(1, int(max_retries))
        self.base_delay = max(0.0, float(base_delay))
        self.timeout_sec = timeout_sec
        self._sleep = sleep_fn
        self._client_factory = client_factory

    def _invoke_once(
        self,
        client: Any,
        types_mod: Any,
        model_name: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt

        cfg = types_mod.GenerateContentConfig(**config_kwargs) if types_mod is not None else config_kwargs
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=cfg,
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            return LLMResponse(
                text="",
                model=model_name,
                provider="gemini",
                success=False,
                error_type="empty_response",
                error_message="The LLM returned an empty response.",
            )
        return LLMResponse(text=text, model=model_name, provider="gemini", success=True)

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            return LLMResponse(
                text="",
                model=self.model,
                provider="gemini",
                success=False,
                error_type="missing_key",
                error_message="GEMINI_API_KEY is not configured.",
            )

        try:
            if self._client_factory is not None:
                client = self._client_factory(self.api_key)
                types_mod = None
            else:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=self.api_key)
                types_mod = types
        except Exception as exc:
            err_type, err_msg = _classify_api_error(exc)
            return LLMResponse(
                text="",
                model=self.model,
                provider="gemini",
                success=False,
                error_type=err_type,
                error_message=err_msg,
            )

        candidate_models = [self.model] + self.fallback_models
        total_attempts = 0
        last_err_type = "api_error"
        last_err_msg = "Gemini API request failed."

        for m_idx, model_name in enumerate(candidate_models):
            for attempt in range(self.max_retries):
                total_attempts += 1
                try:
                    resp = self._invoke_once(
                        client=client,
                        types_mod=types_mod,
                        model_name=model_name,
                        prompt=prompt,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    if resp.success:
                        resp.fallback_used = m_idx > 0
                        resp.attempts = total_attempts
                        return resp
                    last_err_type = resp.error_type or "empty_response"
                    last_err_msg = resp.error_message
                    break
                except Exception as exc:
                    err_type, err_msg = _classify_api_error(exc)
                    last_err_type = err_type
                    last_err_msg = err_msg
                    if err_type == "invalid_key":
                        return LLMResponse(
                            text="",
                            model=model_name,
                            provider="gemini",
                            success=False,
                            error_type=err_type,
                            error_message=err_msg,
                            attempts=total_attempts,
                        )
                    if err_type not in _TRANSIENT_ERROR_TYPES:
                        break
                    if attempt < self.max_retries - 1 and self.base_delay > 0:
                        self._sleep(self.base_delay * (2**attempt))

            if last_err_type not in _FALLBACK_ELIGIBLE_ERROR_TYPES:
                break

        friendly_msg = (
            f"All Gemini models ({', '.join(candidate_models)}) failed after {total_attempts} attempt(s). "
            f"Last issue: {last_err_msg}"
        )
        return LLMResponse(
            text="",
            model=candidate_models[-1],
            provider="gemini",
            success=False,
            error_type=last_err_type,
            error_message=friendly_msg,
            fallback_used=len(candidate_models) > 1,
            attempts=total_attempts,
        )


class LLMService:
    """Facade for Hybrid Local Fine-Tuned Mode & Cloud Lightweight Fallback Mode."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        provider: Optional[BaseLLMProvider] = None,
        runtime_api_key: Optional[str] = None,
        runtime_model: Optional[str] = None,
        runtime_mode: Optional[str] = None,
        runtime_hf_token: Optional[str] = None,
        runtime_hf_adapter_repo: Optional[str] = None,
        runtime_hf_model: Optional[str] = None,
        runtime_hf_endpoint: Optional[str] = None,
        runtime_local_files_only: Optional[bool] = None,
    ) -> None:
        self.config = config or get_config()
        self._custom_provider = provider
        self.runtime_api_key = runtime_api_key
        self.runtime_model = runtime_model
        self.runtime_mode = runtime_mode
        self.runtime_hf_token = runtime_hf_token
        self.runtime_hf_adapter_repo = runtime_hf_adapter_repo
        self.runtime_hf_model = runtime_hf_model
        self.runtime_hf_endpoint = runtime_hf_endpoint
        self.runtime_local_files_only = runtime_local_files_only

    def _effective_local_model(self) -> str:
        return (self.runtime_model or self.config.local_llm_model).strip() or "Qwen/Qwen2.5-0.5B-Instruct"

    def _effective_hf_token(self) -> str:
        if self.runtime_hf_token is not None and self.runtime_hf_token.strip():
            return self.runtime_hf_token.strip()
        if (self.config.hf_token or "").strip():
            return self.config.hf_token.strip()
        return _read_secret_or_env("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HF_API_TOKEN", default="")

    def _effective_hf_model(self) -> str:
        return (self.runtime_hf_model or self.config.hf_inference_model).strip() or "Qwen/Qwen2.5-1.5B-Instruct"

    def _effective_hf_adapter_repo(self) -> str:
        if self.runtime_hf_adapter_repo is not None and self.runtime_hf_adapter_repo.strip():
            return self.runtime_hf_adapter_repo.strip()
        if (self.config.hf_adapter_repo or "").strip():
            return self.config.hf_adapter_repo.strip()
        return _read_secret_or_env("HF_ADAPTER_REPO", default="nandani27/scholarsync-qwen-lora")

    def _effective_hf_endpoint(self) -> str:
        return (self.runtime_hf_endpoint if self.runtime_hf_endpoint is not None else self.config.hf_inference_endpoint).strip()

    def _effective_local_files_only(self) -> bool:
        if self.runtime_local_files_only is not None:
            return bool(self.runtime_local_files_only)
        return bool(self.config.local_files_only)

    def resolve_active_mode(self) -> str:
        """
        Resolve effective execution mode: 'local', 'cloud', or 'gemini'.

        In 'auto' (Hybrid Mode):
          - Uses Local Fine-Tuned Mode when local adapter or cached local model exists AND system is not low-RAM cloud.
          - Falls back automatically to Cloud Lightweight Fallback Mode in low-RAM cloud hosts or when local weights are absent.
        """
        if self._custom_provider is not None:
            return "custom"

        requested = (self.runtime_mode or self.config.llm_mode or "auto").strip().lower()
        if requested in {"local", "cloud", "gemini"}:
            return requested

        # Smart Hybrid Auto Detection
        low_ram_cloud = detect_low_ram_or_cloud_env()
        has_adapter = adapter_is_present(self.config.lora_adapter_dir)
        has_cached_base = is_hf_model_cached(self._effective_local_model())

        if low_ram_cloud:
            return "cloud"
        if has_adapter or has_cached_base:
            return "local"
        if self._effective_hf_token() or self._effective_hf_endpoint():
            return "cloud"
        return "local"

    def is_configured(self) -> bool:
        if self._custom_provider is not None:
            return True
        active = self.resolve_active_mode()
        if active == "local":
            if self._effective_local_files_only():
                return is_hf_model_cached(self._effective_local_model()) or adapter_is_present(self.config.lora_adapter_dir)
            return True
        if active == "cloud":
            return bool(self._effective_hf_token() or self._effective_hf_endpoint())
        if active == "gemini":
            key = (self.runtime_api_key or self.config.gemini_api_key or "").strip()
            return bool(key and key != "your_gemini_api_key_here")
        return False

    def get_provider_info(self) -> dict[str, str]:
        active = self.resolve_active_mode()
        adapter_ok = adapter_is_present(self.config.lora_adapter_dir)
        if active == "local":
            model_name = self._effective_local_model()
            mode_label = "Local Fine-Tuned Mode (LoRA)" if adapter_ok else "Local Open-Source Mode"
        elif active == "cloud":
            model_name = self._effective_hf_endpoint() or self._effective_hf_model()
            mode_label = "Cloud Lightweight Fallback Mode (HF)"
        elif active == "gemini":
            model_name = (self.runtime_model or self.config.gemini_model).strip()
            mode_label = "Legacy Gemini Fallback"
        else:
            model_name = "Custom Provider"
            mode_label = "Custom"
        return {
            "provider": active,
            "mode": mode_label,
            "model": model_name,
            "hf_adapter_repo": self._effective_hf_adapter_repo(),
            "adapter_ready": "yes" if adapter_ok else "no",
            "local_cached": "yes" if is_hf_model_cached(self._effective_local_model()) else "no",
            "configured": "yes" if self.is_configured() else "no",
        }

    def _get_provider(self) -> BaseLLMProvider:
        if self._custom_provider is not None:
            return self._custom_provider
        active = self.resolve_active_mode()
        if active == "local":
            return LocalLoRAProvider(
                base_model=self._effective_local_model(),
                adapter_dir=self.config.lora_adapter_dir,
                local_files_only=self._effective_local_files_only(),
            )
        if active == "cloud":
            return HuggingFaceInferenceProvider(
                api_key=self._effective_hf_token(),
                model=self._effective_hf_model(),
                endpoint_url=self._effective_hf_endpoint(),
                adapter_repo=self._effective_hf_adapter_repo(),
                max_retries=self.config.llm_max_retries,
                base_delay=self.config.llm_retry_base_delay,
            )
        if active == "gemini":
            api_key = (self.runtime_api_key or self.config.gemini_api_key or "").strip()
            model = (self.runtime_model or self.config.gemini_model).strip()
            return GeminiProvider(
                api_key=api_key,
                model=model,
                fallback_models=self.config.gemini_fallback_models,
                max_retries=self.config.llm_max_retries,
                base_delay=self.config.llm_retry_base_delay,
            )
        raise ValueError(f"Unsupported LLM mode '{active}'.")

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        try:
            provider = self._get_provider()
            return provider.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            err_type, err_msg = _classify_api_error(exc)
            return LLMResponse(
                text="",
                model=self._effective_local_model(),
                provider=self.resolve_active_mode(),
                success=False,
                error_type=err_type,
                error_message=err_msg,
            )
