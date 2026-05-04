"""
Hugging Face token resolution, validation, and model-access checking.

Supports three token sources (checked in order):
  1. ``HF_TOKEN`` environment variable
  2. Cached token from ``huggingface-cli login``
  3. Explicit ``--hf_token`` CLI argument (handled by caller)
"""

import logging
import os
from typing import Optional

from huggingface_hub import login, whoami
from huggingface_hub.errors import HTTPError

logger = logging.getLogger(__name__)


def get_hf_token() -> Optional[str]:
    """
    Resolve a Hugging Face token from the environment or local cache.

    Returns:
        The token string, or ``None`` if no token is available.
    """
    token = os.getenv("HF_TOKEN")
    if token:
        return token

    # Fall back to the token cached by `huggingface-cli login`
    try:
        from huggingface_hub import get_token
        cached_token = get_token()
        if cached_token:
            return cached_token
    except Exception as exc:
        logger.debug("Could not retrieve cached HF token: %s", exc)

    return None


def validate_hf_token(token: Optional[str] = None) -> bool:
    """
    Validate a Hugging Face token by calling the ``/whoami`` endpoint.

    Args:
        token: Explicit token to validate. If ``None``, falls back to the
               token cached by ``huggingface-cli login``.

    Returns:
        ``True`` if the token (or cached credentials) are valid.

    Raises:
        HTTPError: If an explicit *token* is provided and is invalid.
    """
    try:
        kwargs = {}
        if token:
            login(token=token, add_to_git_credential=False)
            kwargs["token"] = token
            
        user_info = whoami(**kwargs)
        username = user_info.get("name", user_info.get("fullname", "unknown"))
        logger.info("Authenticated as: %s", username)
        return True
    except HTTPError as exc:
        if token:
            logger.error("Invalid Hugging Face token: %s", exc)
            raise
        logger.warning("No Hugging Face authentication found: %s", exc)
        return False
    except Exception as exc:
        logger.warning("Hugging Face authentication check failed: %s", exc)
        return False


def check_model_access(model_name: str, token: Optional[str] = None) -> bool:
    """
    Probe whether the current credentials can access *model_name*.

    Attempts to download the model's config file via ``AutoConfig``.
    This is a lightweight check that avoids downloading full model weights.

    Args:
        model_name: HuggingFace model identifier.
        token: Optional API token to use for the request.

    Returns:
        ``True`` if the model is accessible, ``False`` otherwise.
    """
    try:
        from transformers import AutoConfig
        AutoConfig.from_pretrained(model_name, token=token)
        logger.info("Model %s is accessible", model_name)
        return True
    except HTTPError as exc:
        # Safely access response attributes — e.response may be None or missing
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None) if response is not None else None
        if status_code == 401:
            logger.error("Access denied to %s. Check your HF_TOKEN.", model_name)
        elif status_code == 404:
            logger.error("Model %s not found.", model_name)
        else:
            logger.error("HTTP error accessing %s (status=%s): %s", model_name, status_code, exc)
        return False
    except Exception as exc:
        logger.error("Error checking access to %s: %s", model_name, exc)
        return False
