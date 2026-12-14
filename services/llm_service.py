"""Modular LLM service supporting Gemini with exponential-backoff retries and model fallback."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol

from config import AppConfig, get_config

logger = logging.getLogger(__name__)

_TRANSIENT_ERROR_TYPES = {"rate_limit", "unavailable", "timeout"}
_FALLBACK_ELIGIBLE_ERROR_TYPES = {"rate_limit", "unavailable", "timeout", "model_not_found", "empty_response", "api_error"}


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
    """Protocol for modular LLM backends (Gemini, OpenAI, Groq, Mock)."""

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
        r"(AIza[0-9A-Za-z\-_]{10,}|AQ\.[0-9A-Za-z\-_.]{10,}|sk-[0-9A-Za-z\-_]{10,}|gsk_[0-9A-Za-z\-_]{10,})",
        "[REDACTED]",
        msg,
    )
    lower = msg.lower()
    if (
        "api_key" in lower
        or "api key" in lower
        or "permission_denied" in lower
        or "401" in lower
        or "403" in lower
        or ("invalid" in lower and "key" in lower)
    ):
        return "invalid_key", "API key appears invalid or unauthorized. Please verify your API key in Settings or .env."
    if "404" in lower or "not_found" in lower or "no longer available" in lower or "deprecated" in lower:
        return "model_not_found", f"Requested model is unavailable ({msg[:180]})."
    if "503" in lower or "unavailable" in lower or "overloaded" in lower or "502" in lower or "504" in lower or "500" in lower:
        return "unavailable", "Gemini service is temporarily unavailable (503/5xx). Retrying automatically."
    if "429" in lower or "rate limit" in lower or "quota" in lower or "resource_exhausted" in lower:
        return "rate_limit", "LLM API rate limit or quota exceeded (429). Retrying with backoff."
    if "timeout" in lower or "timed out" in lower or "deadline" in lower:
        return "timeout", "The LLM request timed out. Retrying automatically."
    return "api_error", f"LLM generation failed: {msg[:280]}"


class GeminiProvider:
    """Primary LLM provider using the official Google GenAI SDK with retries and model fallback."""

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
        # Deduplicate while preserving order and excluding the primary model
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
                error_message="GEMINI_API_KEY is not configured. Add it in Settings or your .env file.",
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
                    # Empty response: break to fallback model rather than burning retries
                    break
                except Exception as exc:
                    err_type, err_msg = _classify_api_error(exc)
                    last_err_type = err_type
                    last_err_msg = err_msg
                    logger.warning(
                        "GeminiProvider attempt %d/%d on '%s' failed (%s): %s",
                        attempt + 1,
                        self.max_retries,
                        model_name,
                        err_type,
                        err_msg,
                    )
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
                        # e.g. model_not_found (404) -> move straight to next fallback model
                        break
                    if attempt < self.max_retries - 1 and self.base_delay > 0:
                        delay = self.base_delay * (2 ** attempt)
                        self._sleep(delay)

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
    """Facade for LLM calls with provider selection, retries, and graceful degradation."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        provider: Optional[BaseLLMProvider] = None,
        runtime_api_key: Optional[str] = None,
        runtime_model: Optional[str] = None,
    ) -> None:
        self.config = config or get_config()
        self._custom_provider = provider
        self.runtime_api_key = runtime_api_key
        self.runtime_model = runtime_model

    def is_configured(self) -> bool:
        if self._custom_provider is not None:
            return True
        key = (self.runtime_api_key or self.config.gemini_api_key or "").strip()
        return bool(key and key != "your_gemini_api_key_here")

    def get_provider_info(self) -> dict[str, str]:
        model = (self.runtime_model or self.config.gemini_model).strip()
        return {
            "provider": self.config.llm_provider or "gemini",
            "model": model,
            "configured": "yes" if self.is_configured() else "no",
        }

    def _get_provider(self) -> BaseLLMProvider:
        if self._custom_provider is not None:
            return self._custom_provider
        provider_name = (self.config.llm_provider or "gemini").lower()
        if provider_name == "gemini":
            api_key = (self.runtime_api_key or self.config.gemini_api_key or "").strip()
            model = (self.runtime_model or self.config.gemini_model).strip()
            return GeminiProvider(
                api_key=api_key,
                model=model,
                fallback_models=self.config.gemini_fallback_models,
                max_retries=self.config.llm_max_retries,
                base_delay=self.config.llm_retry_base_delay,
            )
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider_name}'. Supported: 'gemini'. "
            "Add OpenAI/Groq providers in services/llm_service.py when needed."
        )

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
                model=self.runtime_model or self.config.gemini_model,
                provider=self.config.llm_provider,
                success=False,
                error_type=err_type,
                error_message=err_msg,
            )
