"""
Configuration for the SLM benchmark evaluation harness.

``DATASETS`` is the central registry: adding a new benchmark is a one-line
dict entry here plus a corresponding evaluator module in ``evaluators/``.
"""

from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------
# Each key is the CLI name (used with --datasets); the value carries all
# metadata needed to dispatch the evaluation.
#
# To add a new benchmark:
#   1. Add an entry here with the lm-eval task name and few-shot count.
#   2. Create ``evaluators/<name>.py`` with an ``evaluate_<name>()`` function
#      that delegates to ``evaluators.base.run_evaluation()``.
#   3. Register the function in ``main.py``'s ``EVALUATOR_REGISTRY``.

DATASETS: Dict[str, Dict[str, Any]] = {
    "medqa": {
        "task": "medqa_4options",
        "num_fewshot": 5,
        "requires_code_execution": False,
    },
    "gsm8k": {
        "task": "gsm8k",
        "num_fewshot": 5,
        "requires_code_execution": False,
    },
    "humaneval": {
        "task": "humaneval",
        "num_fewshot": 0,
        "requires_code_execution": True,
    },
    "mmlu_pro": {
        "task": "mmlu_pro",
        "num_fewshot": 5,
        "requires_code_execution": False,
    },
}

# ---------------------------------------------------------------------------
# Model catalogues (reference only — not enforced at runtime)
# ---------------------------------------------------------------------------

# Public SLMs (< 10B params, open-weight, no gating)
PUBLIC_MODELS: List[str] = [
    # Google Gemma family
    "google/gemma-3-1b-it",
    "google/gemma-3-4b-it",
    # Microsoft Phi family
    "microsoft/phi-3-mini-4k-instruct",
    "microsoft/Phi-4-mini-instruct",
    # Qwen family
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    # Google Flan-T5 (lightweight baselines)
    "google/flan-t5-small",
    "google/flan-t5-base",
]

# Gated Models (require HF_TOKEN and license acceptance)
# To use these: accept the license on the model's HF page, then
# set HF_TOKEN in your .env or pass --hf_token on the CLI.
GATED_MODELS: List[str] = [
    # Google Gemma 4 (requires transformers >= 5.5.0)
    "google/gemma-4-E2B-it",
    # Meta Llama family
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    # Mistral family
    "mistralai/Mistral-7B-Instruct-v0.3",
]

# Token configuration is handled via CLI flags in main.py:
#   --check_access    Check model access before evaluation
#   --hf_token        Pass HF API token directly
# Tokens can also be set via HF_TOKEN env var or .env file.