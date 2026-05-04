#!/bin/bash
#SBATCH --job-name=slm_benchmark
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=48GB
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# Load modules if needed (adjust for your cluster)
# module load cuda/11.8
# module load python/3.10

# Activate conda environment (adjust name)
# conda activate slm_env

# Or activate venv
# Use SLURM_SUBMIT_DIR if available, otherwise use relative path logic
if [ -n "$SLURM_SUBMIT_DIR" ]; then
    PROJECT_ROOT="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
    PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
fi
source "$PROJECT_ROOT/.venv/bin/activate"

# Ensure the environment is set up before first run:
#   ./setup_env.sh          # auto-detects CUDA and installs everything
#   ./setup_env.sh cu124    # or specify CUDA version explicitly

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$PYTHONPATH:$PROJECT_ROOT/src

cd "$PROJECT_ROOT"

# Parse arguments
MODEL_NAME=$1
shift # Remove model name from arguments list

if [ -z "$MODEL_NAME" ]; then
    echo "Usage: sbatch run_benchmark.sh <model_name> [additional_args...]"
    echo "Note: Set HF_TOKEN in .env file or environment for gated models."
    exit 1
fi

# Run the evaluation
# We always check access if HF_TOKEN is provided (handled in main.py)
# "$@" passes through any remaining arguments (e.g., --allow_code_execution)
python src/main.py --model "$MODEL_NAME" --datasets all --check_access "$@"