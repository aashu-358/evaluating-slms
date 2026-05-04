"""
Main entry point for the SLM benchmark evaluation harness.

Usage:
    python src/main.py --model google/flan-t5-small --datasets all
    python src/main.py --model meta-llama/Llama-2-7b-hf --datasets medqa gsm8k \\
                       --hf_token <token> --check_access --limit 100
"""

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from dotenv import load_dotenv

# Add src to path so that config / evaluators / token_utils are importable
# both when running as ``python src/main.py`` and via PYTHONPATH.
sys.path.append(str(Path(__file__).parent))

from config import DATASETS
from evaluators.base import run_evaluation
from token_utils import get_hf_token, validate_hf_token, check_model_access

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).parent.parent

EVALUATOR_REGISTRY = list(DATASETS.keys())


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def sanitize_model_name(model_name: str) -> str:
    """
    Convert a HuggingFace model identifier into a filesystem-safe string.

    ``meta-llama/Llama-2-7b-hf`` → ``meta-llama_Llama-2-7b-hf``
    """
    safe_name = model_name.replace("/", "_").replace("\\", "_")
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", safe_name)
    return safe_name.strip(".") or "unknown_model"


class CustomJSONEncoder(json.JSONEncoder):
    """Encoder that handles numpy types, ``Path`` objects, and ``to_dict()``."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        if isinstance(obj, Path):
            return str(obj)
        try:
            return super().default(obj)
        except TypeError:
            logger.warning("Object of type %s is not JSON serializable. Falling back to str().", type(obj).__name__)
            return str(obj)


# ---------------------------------------------------------------------------
# Logging & persistence
# ---------------------------------------------------------------------------

def setup_logging(model_name: str) -> None:
    """
    Configure root logger with a per-model log file and console output.

    Uses ``force=True`` so that handlers installed by third-party libraries
    (transformers, lm_eval) during import are replaced with our configuration.
    """
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"{sanitize_model_name(model_name)}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
        force=True,
    )


def save_results(
    results: Dict[str, Any],
    model_name: str,
    dataset: str,
) -> None:
    """
    Persist evaluation results as JSON.

    On serialization failure, writes a ``repr()`` fallback to
    ``<dataset>.raw.txt`` so that results from expensive GPU runs
    are never silently lost.
    """
    safe_model_name = sanitize_model_name(model_name)
    results_dir = PROJECT_ROOT / "results" / safe_model_name
    results_dir.mkdir(parents=True, exist_ok=True)
    result_file = results_dir / f"{dataset}.json"

    try:
        with open(result_file, "w") as fh:
            json.dump(results, fh, indent=2, cls=CustomJSONEncoder)
        logger.info("Results saved to %s", result_file)
    except (TypeError, ValueError, OSError) as exc:
        fallback_file = results_dir / f"{dataset}.raw.txt"
        logger.exception(
            "JSON serialization failed for %s. Writing raw fallback to %s",
            dataset, fallback_file,
        )
        try:
            with open(fallback_file, "w") as fh:
                fh.write(repr(results))
        except OSError as fallback_exc:
            logger.critical("Failed to write fallback file: %s", fallback_exc)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate SLM on benchmark datasets",
    )
    parser.add_argument(
        "--model", required=True,
        help="Hugging Face model name",
    )
    parser.add_argument(
        "--datasets", nargs="+", default=["all"],
        help=(
            f"Datasets to evaluate. Use 'all' for every registered dataset. "
            f"Available: {', '.join(EVALUATOR_REGISTRY)}"
        ),
    )
    parser.add_argument(
        "--model_args", default="",
        help="Additional comma-separated model arguments",
    )
    parser.add_argument(
        "--hf_token", default=None,
        help="Hugging Face API token (falls back to HF_TOKEN env var)",
    )
    parser.add_argument(
        "--check_access", action="store_true",
        help="Verify model access before starting evaluation",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit number of samples per dataset (useful for debugging)",
    )
    parser.add_argument(
        "--allow_code_execution", action="store_true",
        help="Allow execution of model-generated code (required for HumanEval)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Environment & authentication setup
# ---------------------------------------------------------------------------

def check_cuda_status() -> None:
    """Log CUDA availability and device information."""
    import torch
    if torch.cuda.is_available():
        logger.info("CUDA available: device=%s", torch.cuda.get_device_name(0))
    else:
        logger.warning(
            "CUDA is not available. Evaluation will run on CPU "
            "which might be extremely slow."
        )


def authenticate_huggingface(hf_token: Optional[str]) -> None:
    """Validate token and set environment variable if valid."""
    if not hf_token:
        logger.info("No Hugging Face token provided. Public models only.")
        return

    logger.info("Hugging Face token found. Validating...")
    try:
        validate_hf_token(hf_token)
        os.environ["HF_TOKEN"] = hf_token
    except Exception as exc:
        logger.exception("Token validation failed: %s", exc)
        sys.exit(1)


def verify_model_access(model_name: str, hf_token: Optional[str]) -> None:
    """Ensure the environment has access to the requested model."""
    logger.info("Checking access to %s...", model_name)
    if not check_model_access(model_name, token=hf_token):
        logger.error("Cannot access model %s. Aborting.", model_name)
        sys.exit(1)


def setup_environment(args: argparse.Namespace) -> Optional[str]:
    """
    Load ``.env``, resolve the HF token, validate it, and log CUDA status.

    Returns:
        The resolved HF token, or ``None`` if unavailable.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    hf_token: Optional[str] = args.hf_token or get_hf_token()

    check_cuda_status()
    authenticate_huggingface(hf_token)

    if args.check_access:
        verify_model_access(args.model, hf_token)

    return hf_token


# ---------------------------------------------------------------------------
# Dataset resolution
# ---------------------------------------------------------------------------

def resolve_datasets(requested: List[str]) -> List[str]:
    """
    Map the user's ``--datasets`` input to a validated list of dataset names.

    Args:
        requested: Raw list from argparse (may contain ``'all'``).

    Returns:
        List of dataset keys present in ``EVALUATOR_REGISTRY``.
    """
    if "all" in requested:
        return list(EVALUATOR_REGISTRY)

    valid: List[str] = []
    for name in requested:
        if name in EVALUATOR_REGISTRY:
            valid.append(name)
        else:
            logger.error(
                "Unknown dataset: '%s'. Available: %s",
                name, ", ".join(EVALUATOR_REGISTRY),
            )
    return valid


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def run_evaluations(
    model_name: str,
    datasets: List[str],
    model_args: Optional[str],
    *,
    limit: Optional[int],
    allow_code_execution: bool,
) -> None:
    """
    Group datasets by their configuration, evaluate grouped tasks, and save results.

    Fatal errors (OOM) terminate immediately; recoverable errors
    are logged and the loop continues to the next dataset group.
    """
    import collections
    import gc
    import torch

    # Group datasets by (num_fewshot, requires_code_execution)
    groups = collections.defaultdict(list)
    for dataset in datasets:
        cfg = DATASETS[dataset]
        groups[(cfg.get("num_fewshot", 5), cfg.get("requires_code_execution", False))].append(dataset)

    for (num_fewshot, req_code), group_datasets in groups.items():
        if req_code and not allow_code_execution:
            logger.error(
                "Datasets %s require code execution but --allow_code_execution is False. Skipping.",
                group_datasets
            )
            continue

        tasks = [DATASETS[d]["task"] for d in group_datasets]
        combined_name = "_".join(group_datasets)
        logger.info("Evaluating %s on grouped tasks: %s", model_name, tasks)

        try:
            results = run_evaluation(
                model_name,
                tasks=tasks,
                model_args=model_args,
                num_fewshot=num_fewshot,
                limit=limit,
                allow_code_execution=allow_code_execution,
            )
            save_results(results, model_name, combined_name)
            logger.info("Evaluation completed for grouped datasets: %s", combined_name)

            # Explicitly free memory before loading the next benchmark
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except torch.cuda.OutOfMemoryError:
            logger.critical(
                "CUDA Out of Memory while evaluating %s. "
                "Terminating to prevent resource waste.",
                combined_name,
            )
            sys.exit(1)

        except (ValueError, RuntimeError, ConnectionError) as exc:
            logger.exception("Error evaluating %s: %s", combined_name, exc)

        except Exception as exc:
            logger.exception("Unexpected error evaluating %s: %s", combined_name, exc)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry point: parse args → setup → resolve datasets → evaluate."""
    args = parse_args()
    setup_logging(args.model)
    setup_environment(args)

    datasets = resolve_datasets(args.datasets)
    if not datasets:
        logger.error("No valid datasets to evaluate. Exiting.")
        sys.exit(1)

    run_evaluations(
        model_name=args.model,
        datasets=datasets,
        model_args=args.model_args or None,
        limit=args.limit,
        allow_code_execution=args.allow_code_execution,
    )


if __name__ == "__main__":
    main()