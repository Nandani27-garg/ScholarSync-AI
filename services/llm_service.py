"""Hybrid LLM Service: Local Qwen + PEFT LoRA locally, Gemini & HF Cloud Fallback on Streamlit Cloud."""

from __future__ import annotations

import importlib.util
import json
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
_LOCAL_MODEL_CACHE: dict[tuple[str, str, bool, bool], tuple[Any, Any, bool, str]] = {}


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    success: bool = True
    error_type: str = ""
    error_message: str = ""
    adapter_applied: bool = False
    fallback_used: bool = False
    device: str = "cpu"
    attempts: int = 1


class BaseLLMProvider(Protocol):
    """Protocol for modular LLM backends (LocalLoRA, Gemini, HuggingFaceCloud, Mock)."""

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse: ...


def _classify_api_error(exc: Exception) -> tuple[str, str]:
    """Return a sanitized (error_type, user_friendly_message) without leaking secret tokens."""
    msg = str(exc)
    msg = re.sub(
        r"(AIza[0-9A-Za-z\-_]{10,}|AQ\.[0-9A-Za-z\-_.]{10,}|hf_[0-9A-Za-z]{10,}|sk-[0-9A-Za-z\-_]{10,}|gsk_[0-9A-Za-z\-_]{10,})",
        "[REDACTED]",
        msg,
    )
    # Strip Hugging Face hex Request IDs so substrings like '401'/'403' in UUIDs don't trigger false status matches
    msg_no_req_id = re.sub(r"\(Request ID:\s*[^)]+\)", "", msg, flags=re.IGNORECASE)
    lower = msg_no_req_id.lower()
    if (
        "api_key" in lower
        or "api key" in lower
        or "permission_denied" in lower
        or "unauthorized" in lower
        or re.search(r"\b(?:401|403)\b", lower)
        or "forbidden" in lower
        or ("invalid" in lower and ("key" in lower or "token" in lower))
    ):
        return (
            "invalid_key",
            "Cloud API credentials appear invalid or unauthorized. Verify GEMINI_API_KEY or HF_TOKEN in st.secrets or Settings.",
        )
    if re.search(r"\b402\b", lower) or "payment required" in lower or "credits" in lower:
        return "rate_limit", "Cloud inference credits/quota exhausted (402 Payment Required)."
    if (
        re.search(r"\b404\b", lower)
        or "not_found" in lower
        or "not found" in lower
        or "does not exist" in lower
        or "no longer available" in lower
        or "deprecated" in lower
        or "not supported" in lower
        or "model_not_supported" in lower
    ):
        return "model_not_found", f"Requested model or endpoint is unavailable ({msg_no_req_id.strip()[:180]})."
    if re.search(r"\b(?:500|502|503|504)\b", lower) or "unavailable" in lower or "overloaded" in lower or "loading" in lower:
        return "unavailable", "Cloud inference service is temporarily unavailable or warming up (503). Retrying."
    if re.search(r"\b429\b", lower) or "rate limit" in lower or "quota" in lower or "resource_exhausted" in lower:
        return "rate_limit", "Cloud inference rate limit or quota reached (429). Retrying with backoff."
    if "timeout" in lower or "timed out" in lower or "deadline" in lower:
        return "timeout", "Cloud inference request timed out. Retrying."
    return "api_error", f"Cloud inference failed: {msg_no_req_id.strip()[:260]}"


def detect_low_ram_or_cloud_env() -> bool:
    """Detect constrained cloud environments (e.g. Streamlit Community Cloud 1 GB RAM, no GPU)."""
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
    """Return True if ``adapter_dir`` contains valid PEFT adapter config and weights."""
    path = Path(adapter_dir)
    if not path.is_dir():
        return False
    has_cfg = (path / "adapter_config.json").exists()
    has_weights = (path / "adapter_model.safetensors").exists() or (path / "adapter_model.bin").exists()
    return has_cfg and has_weights


def read_adapter_base_model(adapter_dir: Path | str) -> str:
    """Inspect ``adapter_config.json`` and return its ``base_model_name_or_path`` if available."""
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    if not cfg_path.exists():
        return ""
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return str(data.get("base_model_name_or_path") or "").strip()
    except Exception:
        return ""


def is_hf_model_cached(model_name: str) -> bool:
    """Check whether a Hugging Face model snapshot already exists in the local cache or folder."""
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


def is_hf_repo_available(repo_id: str, token: str = "") -> bool:
    """Verify via Hugging Face Hub API whether a model/adapter repository exists remotely."""
    clean_repo = (repo_id or "").strip()
    if not clean_repo or "/" not in clean_repo:
        return False
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token.strip() or None)
        return bool(api.repo_exists(clean_repo, repo_type="model"))
    except Exception:
        return False


class LocalLoRAProvider:
    """Local open-source LLM inference using Hugging Face Transformers + PEFT LoRA adapters."""

    def __init__(
        self,
        base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir: Optional[Path | str] = None,
        local_files_only: bool = False,
        require_adapter: bool = False,
        apply_adapter: bool = True,
        cpu_max_new_tokens: int = 384,
        pipeline_loader: Optional[Callable[[], tuple[Any, Any, bool, str]]] = None,
    ) -> None:
        self.base_model = (base_model or "Qwen/Qwen2.5-0.5B-Instruct").strip()
        self.adapter_dir = Path(adapter_dir) if adapter_dir else get_config().lora_adapter_dir
        self.local_files_only = bool(local_files_only)
        self.require_adapter = bool(require_adapter)
        self.apply_adapter = bool(apply_adapter)
        self.cpu_max_new_tokens = max(64, int(cpu_max_new_tokens))
        self._pipeline_loader = pipeline_loader

    def has_adapter(self) -> bool:
        return adapter_is_present(self.adapter_dir)

    def validate_setup(self) -> tuple[bool, str]:
        """Validate that the local model, torch/peft deps, and optional adapter can load."""
        if importlib.util.find_spec("torch") is None:
            return (
                False,
                "PyTorch is not installed in this environment. Install local training/inference deps with "
                "`pip install -r requirements-local.txt` or switch to Cloud Lightweight Fallback Mode.",
            )
        if self.require_adapter and not self.has_adapter():
            return (
                False,
                f"Fine-tuned LoRA adapter weights not found at '{self.adapter_dir}'. "
                "Run `python -m training.train` to generate adapter weights.",
            )
        if self.apply_adapter and self.has_adapter():
            if importlib.util.find_spec("peft") is None:
                return (
                    False,
                    "PEFT is not installed in this lightweight environment. Install `requirements-local.txt` "
                    "for local LoRA execution or use Cloud Lightweight Fallback Mode.",
                )
            adapter_base = read_adapter_base_model(self.adapter_dir)
            if adapter_base and adapter_base != self.base_model:
                return (
                    False,
                    f"LoRA adapter base model mismatch: adapter expects '{adapter_base}', "
                    f"but configured LOCAL_LLM_MODEL is '{self.base_model}'.",
                )
        if self.local_files_only and not is_hf_model_cached(self.base_model):
            return (
                False,
                f"Offline mode (`local_files_only=True`) is enabled, but base model '{self.base_model}' "
                "is not present in the local Hugging Face cache.",
            )
        return True, ""

    def _load_model_and_tokenizer(self) -> tuple[Any, Any, bool, str]:
        if self._pipeline_loader is not None:
            return self._pipeline_loader()

        ok, err_msg = self.validate_setup()
        if not ok:
            raise RuntimeError(err_msg)

        adapter_ok = self.apply_adapter and self.has_adapter()
        cache_key = (self.base_model, str(self.adapter_dir.resolve()), self.local_files_only, adapter_ok)
        if cache_key in _LOCAL_MODEL_CACHE:
            return _LOCAL_MODEL_CACHE[cache_key]

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cuda_ok = bool(torch.cuda.is_available())
        tok_source = (
            str(self.adapter_dir)
            if (adapter_ok and (self.adapter_dir / "tokenizer_config.json").exists())
            else self.base_model
        )

        tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=self.local_files_only)
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs: dict[str, Any] = {
            "local_files_only": self.local_files_only,
            "low_cpu_mem_usage": True,
        }
        if cuda_ok:
            bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
            model_kwargs["dtype"] = torch.bfloat16 if bf16_ok else torch.float16
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["dtype"] = torch.float32

        model = AutoModelForCausalLM.from_pretrained(self.base_model, **model_kwargs)

        applied = False
        if adapter_ok:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(self.adapter_dir), is_trainable=False)
            applied = True
            logger.info("Applied local PEFT LoRA adapter from '%s'", self.adapter_dir)

        model.eval()
        device = str(next(model.parameters()).device) if any(True for _ in model.parameters()) else "cpu"
        entry = (model, tokenizer, applied, device)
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

            model, tokenizer, applied, device = self._load_model_and_tokenizer()
            rendered = self._format_prompt(tokenizer, prompt=prompt, system_prompt=system_prompt)
            inputs = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=3072)
            if not str(device).startswith("cpu"):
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
            provider_label = "local_lora" if applied else "local_base"
            model_label = f"{self.base_model} (+LoRA)" if applied else self.base_model

            if not text:
                return LLMResponse(
                    text="",
                    model=model_label,
                    provider=provider_label,
                    success=False,
                    error_type="empty_response",
                    error_message="Local model generated an empty response.",
                    adapter_applied=applied,
                    device=device,
                )
            return LLMResponse(
                text=text,
                model=model_label,
                provider=provider_label,
                success=True,
                adapter_applied=applied,
                device=device,
            )
        except Exception as exc:
            err_msg = str(exc).strip()
            err_type = "model_not_cached" if "local_files_only" in err_msg.lower() else "local_inference_error"
            return LLMResponse(
                text="",
                model=self.base_model,
                provider="local_lora",
                success=False,
                error_type=err_type,
                error_message=f"Could not run local model '{self.base_model}': {err_msg[:320]}",
                adapter_applied=False,
            )


class HuggingFaceInferenceProvider:
    """
    Cloud Lightweight Fallback using Hugging Face InferenceClient (low-RAM Streamlit Cloud safe).

    Routes to a configured custom Inference Endpoint or fine-tuned target first, and gracefully
    falls back to the base Hugging Face model (default ``Qwen/Qwen2.5-1.5B-Instruct``) if the
    fine-tuned adapter endpoint isn't hosted/available yet.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        endpoint_url: str = "",
        adapter_repo: str = "",
        fallback_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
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
        self.fallback_model = (fallback_model or "Qwen/Qwen2.5-1.5B-Instruct").strip()
        self.max_retries = max(1, int(max_retries))
        self.base_delay = max(0.0, float(base_delay))
        self.timeout_sec = timeout_sec
        self._sleep = sleep_fn
        self._client_factory = client_factory

    def _candidate_targets(self) -> list[str]:
        targets: list[str] = []
        primary = self.endpoint_url or self.model
        if primary:
            targets.append(primary)
        if self.fallback_model and self.fallback_model not in targets:
            targets.append(self.fallback_model)
        return targets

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
                error_message="HF_TOKEN is not configured for Cloud Lightweight Fallback Mode. Set HF_TOKEN in Streamlit st.secrets or Settings.",
            )

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        targets = self._candidate_targets()
        total_attempts = 0
        last_err_type = "api_error"
        last_err_msg = "Hugging Face Inference request failed."

        for t_idx, target in enumerate(targets):
            try:
                if self._client_factory is not None:
                    client = self._client_factory(target, self.api_key)
                else:
                    from huggingface_hub import InferenceClient

                    client = InferenceClient(
                        model=target,
                        token=self.api_key or None,
                        timeout=self.timeout_sec,
                    )
            except Exception as exc:
                last_err_type, last_err_msg = _classify_api_error(exc)
                continue

            for attempt in range(self.max_retries):
                total_attempts += 1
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
                            model=target,
                            provider="hf_cloud",
                            success=True,
                            fallback_used=t_idx > 0,
                            attempts=total_attempts,
                            device="cloud_api",
                        )
                    last_err_type = "empty_response"
                    last_err_msg = "Cloud inference returned an empty response."
                    break
                except Exception as exc:
                    err_type, err_msg = _classify_api_error(exc)
                    last_err_type = err_type
                    last_err_msg = err_msg
                    if err_type == "invalid_key":
                        return LLMResponse(
                            text="",
                            model=target,
                            provider="hf_cloud",
                            success=False,
                            error_type=err_type,
                            error_message=err_msg,
                            attempts=total_attempts,
                            device="cloud_api",
                        )
                    if err_type not in _TRANSIENT_ERROR_TYPES:
                        # e.g. 404 / unsupported endpoint -> gracefully fall back to base HF model
                        break
                    if attempt < self.max_retries - 1 and self.base_delay > 0:
                        self._sleep(self.base_delay * (2**attempt))

        return LLMResponse(
            text="",
            model=targets[-1] if targets else self.model,
            provider="hf_cloud",
            success=False,
            error_type=last_err_type,
            error_message=last_err_msg,
            fallback_used=len(targets) > 1,
            attempts=max(1, total_attempts),
            device="cloud_api",
        )


class GeminiProvider:
    """Primary lightweight cloud fallback using google-genai with retries and model fallback."""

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
                device="cloud_api",
            )
        return LLMResponse(text=text, model=model_name, provider="gemini", success=True, device="cloud_api")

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
                device="cloud_api",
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
                device="cloud_api",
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
                            device="cloud_api",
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
            device="cloud_api",
        )


class LLMService:
    """Facade for Hybrid execution: Local PEFT LoRA on PC + Gemini/HF Cloud Fallback on Streamlit Cloud."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        provider: Optional[BaseLLMProvider] = None,
        runtime_mode: Optional[str] = None,
        runtime_model: Optional[str] = None,
        runtime_local_files_only: Optional[bool] = None,
        runtime_adapter_dir: Optional[Path | str] = None,
        runtime_require_adapter: Optional[bool] = None,
        runtime_api_key: Optional[str] = None,
        runtime_gemini_model: Optional[str] = None,
        runtime_hf_token: Optional[str] = None,
        runtime_hf_adapter_repo: Optional[str] = None,
        runtime_hf_model: Optional[str] = None,
        runtime_hf_endpoint: Optional[str] = None,
    ) -> None:
        self.config = config or get_config()
        self._custom_provider = provider
        self.runtime_mode = runtime_mode
        self.runtime_model = runtime_model
        self.runtime_local_files_only = runtime_local_files_only
        self.runtime_adapter_dir = runtime_adapter_dir
        self.runtime_require_adapter = runtime_require_adapter
        self.runtime_api_key = runtime_api_key
        self.runtime_gemini_model = runtime_gemini_model
        self.runtime_hf_token = runtime_hf_token
        self.runtime_hf_adapter_repo = runtime_hf_adapter_repo
        self.runtime_hf_model = runtime_hf_model
        self.runtime_hf_endpoint = runtime_hf_endpoint

    def _effective_local_model(self) -> str:
        return (self.runtime_model or self.config.local_llm_model).strip() or "Qwen/Qwen2.5-0.5B-Instruct"

    def _effective_adapter_dir(self) -> Path:
        if self.runtime_adapter_dir is not None and str(self.runtime_adapter_dir).strip():
            return Path(self.runtime_adapter_dir)
        return self.config.lora_adapter_dir

    def _effective_local_files_only(self) -> bool:
        if self.runtime_local_files_only is not None:
            return bool(self.runtime_local_files_only)
        return bool(self.config.local_files_only)

    def _effective_require_adapter(self) -> bool:
        if self.runtime_require_adapter is not None:
            return bool(self.runtime_require_adapter)
        return bool(self.config.require_lora_adapter)

    def _effective_gemini_key(self) -> str:
        candidates = [
            (self.runtime_api_key or "").strip(),
            (getattr(self.config, "gemini_api_key", "") or "").strip(),
            _read_secret_or_env("GEMINI_API_KEY", "GOOGLE_API_KEY", default=""),
        ]
        for cand in candidates:
            if cand and cand != "your_gemini_api_key_here":
                return cand
        return ""

    def _effective_gemini_model(self) -> str:
        return (
            self.runtime_gemini_model or getattr(self.config, "gemini_model", "") or ""
        ).strip() or "gemini-3.5-flash-lite"

    def _effective_hf_token(self) -> str:
        if self.runtime_hf_token is not None and self.runtime_hf_token.strip():
            return self.runtime_hf_token.strip()
        if (self.config.hf_token or "").strip():
            return self.config.hf_token.strip()
        return _read_secret_or_env("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HF_API_TOKEN", default="")

    def _effective_hf_adapter_repo(self) -> str:
        if self.runtime_hf_adapter_repo is not None and self.runtime_hf_adapter_repo.strip():
            return self.runtime_hf_adapter_repo.strip()
        if (self.config.hf_adapter_repo or "").strip():
            return self.config.hf_adapter_repo.strip()
        return _read_secret_or_env("HF_ADAPTER_REPO", default="nandani27/scholarsync-qwen-lora")

    def _effective_hf_model(self) -> str:
        return (self.runtime_hf_model or self.config.hf_inference_model).strip() or "Qwen/Qwen2.5-1.5B-Instruct"

    def _effective_hf_endpoint(self) -> str:
        return (
            self.runtime_hf_endpoint if self.runtime_hf_endpoint is not None else self.config.hf_inference_endpoint
        ).strip()

    def _has_hf_secondary_config(self) -> bool:
        return bool(self._effective_hf_endpoint() or (self._effective_hf_token() and self._effective_hf_model()))

    def _resolve_cloud_provider_kind(self) -> str:
        """Select Gemini as primary cloud fallback when GEMINI_API_KEY is present; HF as secondary."""
        requested = (self.runtime_mode or self.config.llm_mode or "auto").strip().lower()
        if requested == "hf_cloud":
            return "hf_cloud"
        if requested == "gemini":
            return "gemini"
        if self._effective_gemini_key():
            return "gemini"
        return "hf_cloud"

    def resolve_active_mode(self) -> str:
        """Resolve 'local', 'cloud', or 'custom' safely without OOMing Streamlit Cloud."""
        if self._custom_provider is not None:
            return "custom"

        requested = (self.runtime_mode or self.config.llm_mode or "auto").strip().lower()
        if requested in {"local", "cloud"}:
            return requested
        if requested in {"gemini", "hf_cloud"}:
            return "cloud"

        # Auto Hybrid detection:
        # 1. Low-RAM cloud host or missing local torch/peft -> Cloud Lightweight Fallback
        if detect_low_ram_or_cloud_env():
            return "cloud"
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("peft") is None:
            return "cloud"

        # 2. On local PC: prefer Local Fine-Tuned Mode if adapter or cached base weights exist
        has_adapter = adapter_is_present(self._effective_adapter_dir())
        has_cached_base = is_hf_model_cached(self._effective_local_model())
        if has_adapter or has_cached_base:
            return "local"

        # 3. If local weights haven't been downloaded yet and a cloud key/endpoint is configured, use Cloud fallback
        if self._effective_gemini_key() or self._has_hf_secondary_config():
            return "cloud"
        return "local"

    def _build_local_provider(self) -> LocalLoRAProvider:
        return LocalLoRAProvider(
            base_model=self._effective_local_model(),
            adapter_dir=self._effective_adapter_dir(),
            local_files_only=self._effective_local_files_only(),
            require_adapter=self._effective_require_adapter(),
        )

    def _build_gemini_provider(self) -> GeminiProvider:
        fallbacks = getattr(self.config, "gemini_fallback_models", ("gemini-2.5-flash-lite", "gemini-3.5-flash"))
        return GeminiProvider(
            api_key=self._effective_gemini_key(),
            model=self._effective_gemini_model(),
            fallback_models=fallbacks,
            max_retries=self.config.llm_max_retries,
            base_delay=self.config.llm_retry_base_delay,
        )

    def _build_hf_cloud_provider(self) -> HuggingFaceInferenceProvider:
        return HuggingFaceInferenceProvider(
            api_key=self._effective_hf_token(),
            model=self._effective_hf_model(),
            endpoint_url=self._effective_hf_endpoint(),
            adapter_repo=self._effective_hf_adapter_repo(),
            fallback_model="Qwen/Qwen2.5-1.5B-Instruct",
            max_retries=self.config.llm_max_retries,
            base_delay=self.config.llm_retry_base_delay,
        )

    def _build_cloud_provider(self) -> BaseLLMProvider:
        if self._resolve_cloud_provider_kind() == "gemini":
            return self._build_gemini_provider()
        return self._build_hf_cloud_provider()

    def is_configured(self) -> bool:
        if self._custom_provider is not None:
            return True
        active = self.resolve_active_mode()
        if active == "local":
            ok, _ = self._build_local_provider().validate_setup()
            return ok
        kind = self._resolve_cloud_provider_kind()
        if kind == "gemini":
            return bool(self._effective_gemini_key())
        return self._has_hf_secondary_config()

    def get_readiness_error(self) -> str:
        if self._custom_provider is not None:
            return ""
        active = self.resolve_active_mode()
        if active == "local":
            ok, err = self._build_local_provider().validate_setup()
            return "" if ok else err
        if not self.is_configured():
            return (
                "Cloud Fallback Mode requires GEMINI_API_KEY (primary) or HF_INFERENCE_ENDPOINT / HF_TOKEN "
                "(secondary) in Streamlit st.secrets or .env."
            )
        return ""

    def get_provider_info(self) -> dict[str, str]:
        if self._custom_provider is not None:
            return {
                "provider": "custom",
                "mode": "Custom Provider",
                "model": "Custom Provider",
                "adapter_dir": "",
                "hf_adapter_repo": self._effective_hf_adapter_repo(),
                "adapter_ready": "no",
                "local_cached": "yes",
                "configured": "yes",
            }
        active = self.resolve_active_mode()
        adapter_dir = self._effective_adapter_dir()
        adapter_ok = adapter_is_present(adapter_dir)
        hf_repo = self._effective_hf_adapter_repo()
        if active == "cloud":
            if self._resolve_cloud_provider_kind() == "gemini":
                return {
                    "provider": "gemini",
                    "mode": "Cloud Fallback Mode (Gemini)",
                    "model": self._effective_gemini_model(),
                    "adapter_dir": str(adapter_dir),
                    "hf_adapter_repo": hf_repo,
                    "adapter_ready": "yes" if adapter_ok else "no",
                    "local_cached": "yes" if is_hf_model_cached(self._effective_local_model()) else "no",
                    "configured": "yes" if self.is_configured() else "no",
                }
            model_name = self._effective_hf_endpoint() or self._effective_hf_model()
            return {
                "provider": "hf_cloud",
                "mode": "Cloud Lightweight Fallback Mode",
                "model": model_name,
                "adapter_dir": str(adapter_dir),
                "hf_adapter_repo": hf_repo,
                "adapter_ready": "yes" if adapter_ok else "no",
                "local_cached": "yes" if is_hf_model_cached(self._effective_local_model()) else "no",
                "configured": "yes" if self.is_configured() else "no",
            }

        model_name = self._effective_local_model()
        cached = is_hf_model_cached(model_name)
        ok, _ = self._build_local_provider().validate_setup()
        mode_label = "Local Fine-Tuned Mode (LoRA)" if adapter_ok else "Local Base Model Mode"
        return {
            "provider": "local_lora" if adapter_ok else "local_base",
            "mode": mode_label,
            "model": model_name,
            "adapter_dir": str(adapter_dir),
            "hf_adapter_repo": hf_repo,
            "adapter_ready": "yes" if adapter_ok else "no",
            "local_cached": "yes" if cached else "no",
            "configured": "yes" if ok else "no",
        }

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        if self._custom_provider is not None:
            return self._custom_provider.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        active = self.resolve_active_mode()
        if active != "cloud":
            return self._build_local_provider().generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        primary = self._build_cloud_provider()
        resp = primary.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        # If Gemini failed and a custom secondary HF endpoint was explicitly configured, try HF secondary once.
        if (
            not resp.success
            and resp.provider == "gemini"
            and self._effective_hf_endpoint()
        ):
            hf_resp = self._build_hf_cloud_provider().generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if hf_resp.success:
                hf_resp.fallback_used = True
                return hf_resp
        return resp
