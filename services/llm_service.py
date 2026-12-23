"""Local open-source LLM inference service using Transformers + PEFT LoRA adapters."""

from __future__ import annotations

import importlib.util
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from config import AppConfig, get_config

logger = logging.getLogger(__name__)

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
    device: str = "cpu"
    attempts: int = 1


class BaseLLMProvider(Protocol):
    """Protocol for modular LLM backends (LocalLoRA or unit-test Mock providers)."""

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse: ...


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
        """Validate that the local model and (if required) LoRA adapter can be loaded."""
        if self.require_adapter and not self.has_adapter():
            return (
                False,
                f"Fine-tuned LoRA adapter weights not found at '{self.adapter_dir}'. "
                "Run `python -m training.train` to generate adapter weights.",
            )
        if self.apply_adapter and self.has_adapter():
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
            if importlib.util.find_spec("peft") is None:
                raise RuntimeError("PEFT library is not installed; cannot apply local LoRA adapter.")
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


class LLMService:
    """Facade enforcing strictly local fine-tuned model execution without silent external fallbacks."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        provider: Optional[BaseLLMProvider] = None,
        runtime_model: Optional[str] = None,
        runtime_local_files_only: Optional[bool] = None,
        runtime_adapter_dir: Optional[Path | str] = None,
        runtime_require_adapter: Optional[bool] = None,
    ) -> None:
        self.config = config or get_config()
        self._custom_provider = provider
        self.runtime_model = runtime_model
        self.runtime_local_files_only = runtime_local_files_only
        self.runtime_adapter_dir = runtime_adapter_dir
        self.runtime_require_adapter = runtime_require_adapter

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

    def _build_local_provider(self) -> LocalLoRAProvider:
        return LocalLoRAProvider(
            base_model=self._effective_local_model(),
            adapter_dir=self._effective_adapter_dir(),
            local_files_only=self._effective_local_files_only(),
            require_adapter=self._effective_require_adapter(),
        )

    def is_configured(self) -> bool:
        if self._custom_provider is not None:
            return True
        ok, _ = self._build_local_provider().validate_setup()
        return ok

    def get_readiness_error(self) -> str:
        if self._custom_provider is not None:
            return ""
        ok, err = self._build_local_provider().validate_setup()
        return "" if ok else err

    def get_provider_info(self) -> dict[str, str]:
        if self._custom_provider is not None:
            return {
                "provider": "custom",
                "mode": "Custom Provider",
                "model": "Custom Provider",
                "adapter_dir": "",
                "adapter_ready": "no",
                "local_cached": "yes",
                "configured": "yes",
            }
        model_name = self._effective_local_model()
        adapter_dir = self._effective_adapter_dir()
        adapter_ok = adapter_is_present(adapter_dir)
        cached = is_hf_model_cached(model_name)
        ok, _ = self._build_local_provider().validate_setup()
        mode_label = "Local PEFT LoRA" if adapter_ok else "Local Base Model (No Adapter)"
        return {
            "provider": "local_lora" if adapter_ok else "local_base",
            "mode": mode_label,
            "model": model_name,
            "adapter_dir": str(adapter_dir),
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
        provider = self._build_local_provider()
        return provider.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
