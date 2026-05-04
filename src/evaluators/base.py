"""
Shared evaluation logic for all benchmark evaluators.

This module eliminates code duplication by centralizing the model-argument
construction, device selection, and lm_eval.simple_evaluate() invocation
that was previously copied across each evaluator file.
"""

import logging
from typing import Any, Dict, List, Optional

import lm_eval
import torch

logger = logging.getLogger(__name__)


def build_model_args(model_name: str, extra_args: Optional[str] = None) -> str:
    """
    Build the ``model_args`` string expected by lm_eval's HuggingFace backend.

    Args:
        model_name: HuggingFace model identifier (e.g. ``google/flan-t5-small``).
        extra_args: Optional comma-separated key=value pairs to append.

    Returns:
        Formatted model_args string for ``lm_eval.simple_evaluate()``.
    """
    base_args = f"pretrained={model_name},max_length=4096"
    if extra_args:
        return f"{base_args},{extra_args}"
    return base_args


def get_device() -> str:
    """Return ``'cuda'`` if a GPU is available, otherwise ``'cpu'``."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_evaluation(
    model_name: str,
    tasks: List[str],
    model_args: Optional[str] = None,
    num_fewshot: int = 5,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Run ``lm_eval.simple_evaluate()`` with standardised configuration.

    This is the single source of truth for how evaluations are dispatched.
    Individual evaluator modules delegate here after applying any
    benchmark-specific pre-conditions (e.g. HumanEval's code-execution gate).

    Args:
        model_name: HuggingFace model identifier.
        tasks: List of lm-eval task names to evaluate.
        model_args: Additional comma-separated model arguments.
        num_fewshot: Number of few-shot examples (default: 5).
        **kwargs: Forwarded to ``lm_eval.simple_evaluate()``
                  (e.g. ``limit``).

    Returns:
        Evaluation results dictionary from lm_eval.
    """
    full_model_args = build_model_args(model_name, model_args)
    device = get_device()

    # lm_eval.simple_evaluate does not accept allow_code_execution, set env var instead
    allow_code_execution = kwargs.pop("allow_code_execution", False)
    if allow_code_execution:
        import os
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"

    logger.info(
        "Running evaluation: tasks=%s, num_fewshot=%d, device=%s",
        tasks, num_fewshot, device,
    )

    return lm_eval.simple_evaluate(
        model="hf",
        model_args=full_model_args,
        tasks=tasks,
        num_fewshot=num_fewshot,
        batch_size="auto",
        device=device,
        **kwargs,
    )
