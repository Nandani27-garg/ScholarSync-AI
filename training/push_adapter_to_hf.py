"""Upload trained ScholarSync AI PEFT LoRA adapter and training loss plot to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
import tomllib
from pathlib import Path
from typing import Any, Optional

from config import BASE_DIR

DEFAULT_ADAPTER_DIR = BASE_DIR / "models" / "scholarsync-lora-adapter"
DEFAULT_LOSS_CURVE = BASE_DIR / "training" / "outputs" / "loss_curve.png"
DEFAULT_METRICS_JSON = BASE_DIR / "training" / "outputs" / "training_metrics.json"
DEFAULT_REPO_NAME = "scholarsync-qwen-lora"


def resolve_hf_token(explicit_token: Optional[str] = None) -> str:
    """Resolve HF_TOKEN from explicit arg, environment variables, .env, or .streamlit/secrets.toml."""
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()

    for key in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HF_API_TOKEN"):
        val = os.getenv(key, "").strip()
        if val:
            return val

    secrets_path = BASE_DIR / ".streamlit" / "secrets.toml"
    if secrets_path.exists():
        try:
            data = tomllib.loads(secrets_path.read_text(encoding="utf-8"))
            for key in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HF_API_TOKEN"):
                val = str(data.get(key, "")).strip()
                if val:
                    return val
        except Exception:
            pass

    return ""


def _raise_hf_auth_error(exc: Exception, repo_id: str = "", action: str = "access Hugging Face Hub") -> None:
    """Raise a clear PermissionError on 401/403 responses without leaking secret values."""
    msg = str(exc)
    lower = msg.lower()
    if "403" in lower or "forbidden" in lower or "don't have the rights" in lower:
        target = f" for '{repo_id}'" if repo_id else ""
        raise PermissionError(
            f"403 Forbidden while attempting to {action}{target}. "
            "Your HF_TOKEN lacks repository write permission. Generate or update a Fine-grained token at "
            "https://huggingface.co/settings/tokens with Write permission enabled under "
            "'Repositories -> Write access to contents/settings of all repos under your personal namespace' "
            "(or use a classic Write token), then re-run `python -m training.push_adapter_to_hf`."
        ) from exc
    if "401" in lower or "unauthorized" in lower or "invalid username or password" in lower:
        raise PermissionError(
            f"401 Unauthorized while attempting to {action}. Please verify that your HF_TOKEN is valid and active."
        ) from exc
    raise exc


def push_adapter_to_hf(
    repo_id: Optional[str] = None,
    adapter_dir: Path | str = DEFAULT_ADAPTER_DIR,
    loss_curve_path: Path | str = DEFAULT_LOSS_CURVE,
    metrics_json_path: Path | str = DEFAULT_METRICS_JSON,
    token: Optional[str] = None,
    private: bool = False,
    api_factory: Optional[Any] = None,
) -> dict[str, Any]:
    """Create/update a Hugging Face Hub model repo with the LoRA adapter and loss curve."""
    resolved_token = resolve_hf_token(token)
    if not resolved_token:
        raise RuntimeError(
            "HF_TOKEN is missing. Set HF_TOKEN in your environment, .env, or .streamlit/secrets.toml "
            "using a Fine-grained token with Write repository permissions before uploading."
        )

    adapter_path = Path(adapter_dir)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")
    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(f"adapter_config.json missing in {adapter_path}")
    if not ((adapter_path / "adapter_model.safetensors").exists() or (adapter_path / "adapter_model.bin").exists()):
        raise FileNotFoundError(f"Adapter weight file missing in {adapter_path}")

    if api_factory is not None:
        api = api_factory(resolved_token)
    else:
        from huggingface_hub import HfApi

        api = HfApi(token=resolved_token)

    try:
        user_info = api.whoami()
    except Exception as exc:
        _raise_hf_auth_error(exc, action="authenticate with Hugging Face Hub")
        user_info = {}

    username = str((user_info or {}).get("name") or "").strip()
    if not repo_id:
        if not username:
            raise RuntimeError("Could not determine authenticated Hugging Face username.")
        repo_id = f"{username}/{DEFAULT_REPO_NAME}"

    try:
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    except Exception as exc:
        _raise_hf_auth_error(exc, repo_id=repo_id, action="create/access model repository")

    try:
        api.upload_folder(
            folder_path=str(adapter_path),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload ScholarSync AI Qwen2.5 LoRA adapter weights and config",
        )
    except Exception as exc:
        _raise_hf_auth_error(exc, repo_id=repo_id, action="upload LoRA adapter folder")

    uploaded_extras: list[str] = []
    curve = Path(loss_curve_path)
    if curve.exists():
        try:
            api.upload_file(
                path_or_fileobj=str(curve),
                path_in_repo="loss_curve.png",
                repo_id=repo_id,
                repo_type="model",
                commit_message="Upload ScholarSync AI LoRA training/validation loss curve",
            )
            uploaded_extras.append("loss_curve.png")
        except Exception as exc:
            _raise_hf_auth_error(exc, repo_id=repo_id, action="upload loss_curve.png")

    metrics = Path(metrics_json_path)
    if metrics.exists():
        try:
            api.upload_file(
                path_or_fileobj=str(metrics),
                path_in_repo="training_metrics.json",
                repo_id=repo_id,
                repo_type="model",
                commit_message="Upload ScholarSync AI LoRA training metrics",
            )
            uploaded_extras.append("training_metrics.json")
        except Exception as exc:
            _raise_hf_auth_error(exc, repo_id=repo_id, action="upload training_metrics.json")

    return {
        "success": True,
        "username": username,
        "repo_id": repo_id,
        "repo_url": f"https://huggingface.co/{repo_id}",
        "adapter_dir": str(adapter_path),
        "uploaded_extras": uploaded_extras,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Push ScholarSync AI LoRA adapter to Hugging Face Hub.")
    parser.add_argument("--repo-id", default=None, help="Target HF repo ID (defaults to <username>/scholarsync-qwen-lora).")
    parser.add_argument("--adapter-dir", default=str(DEFAULT_ADAPTER_DIR), help="Path to local PEFT adapter directory.")
    parser.add_argument("--loss-curve", default=str(DEFAULT_LOSS_CURVE), help="Path to training loss_curve.png.")
    parser.add_argument("--metrics-json", default=str(DEFAULT_METRICS_JSON), help="Path to training_metrics.json.")
    parser.add_argument("--private", action="store_true", help="Create the Hugging Face repository as private.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = push_adapter_to_hf(
        repo_id=args.repo_id,
        adapter_dir=args.adapter_dir,
        loss_curve_path=args.loss_curve,
        metrics_json_path=args.metrics_json,
        private=args.private,
    )
    print(json.dumps(result, indent=2))
