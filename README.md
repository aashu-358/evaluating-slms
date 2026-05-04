# SLM Benchmark

This project evaluates Small Language Models (SLMs) with less than 10B parameters on four benchmark datasets: MedQA, GSM8K, HumanEval, and MMLU-Pro.

## Target Models

| Model | Params | Gated | Notes |
|-------|--------|-------|-------|
| `google/gemma-4-E2B-it` | ~2B | Yes | Requires `transformers >= 5.5.0` |
| `google/gemma-3-1b-it` | 1B | No | |
| `google/gemma-3-4b-it` | 4B | No | |
| `meta-llama/Llama-3.2-3B-Instruct` | 3B | Yes | |
| `meta-llama/Llama-3.1-8B-Instruct` | 8B | Yes | |
| `microsoft/Phi-4-mini-instruct` | 3.8B | No | |
| `Qwen/Qwen2.5-7B-Instruct` | 7B | No | |
| `mistralai/Mistral-7B-Instruct-v0.3` | 7B | Yes | |

## Datasets

- **MedQA**: Medical question answering (4-option, 5-shot).
- **GSM8K**: Grade school math problems (5-shot).
- **HumanEval**: Code generation benchmark (0-shot, requires `--allow_code_execution`).
- **MMLU-Pro**: Advanced multi-task language understanding (5-shot).

## Setup

### Automated (recommended)

```bash
# Auto-detects your CUDA version and installs everything
./setup_env.sh

# Or specify a CUDA version explicitly
./setup_env.sh cu124    # CUDA 12.4
./setup_env.sh cu126    # CUDA 12.6
./setup_env.sh cpu      # CPU only
```

### Manual

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Running Locally

```bash
source .venv/bin/activate

# Public model (no token needed)
python src/main.py --model google/gemma-3-1b-it --datasets all --limit 100

# Gated model (requires HF_TOKEN)
export HF_TOKEN=your_token_here
python src/main.py --model google/gemma-4-E2B-it --datasets all --check_access

# Specific datasets with code execution
python src/main.py --model microsoft/Phi-4-mini-instruct --datasets humaneval gsm8k \
                   --allow_code_execution --limit 50
```

## Running on SLURM Cluster

```bash
# Public models
sbatch slurm/run_benchmark.sh google/gemma-3-1b-it

# Gated models (set HF_TOKEN in .env or environment first)
export HF_TOKEN=your_token_here
sbatch slurm/run_benchmark.sh google/gemma-4-E2B-it --allow_code_execution

# Using sbatch directly
sbatch --partition=gpu --gres=gpu:1 slurm/run_benchmark.sh google/gemma-4-E2B-it --allow_code_execution
```

## Hugging Face Gated Models

For models like `gemma-4-E2B-it` or `meta-llama/Llama-3.2-3B-Instruct`, you need a Hugging Face API token:

1. Get your token at https://huggingface.co/settings/tokens
2. Accept the model's license on its Hugging Face page
3. Pass token to the script: `--hf_token <token>` or set `export HF_TOKEN=<token>`

See the **Hugging Face Token & Gated Models Setup** section below for detailed setup and best practices.

## Output

- Logs are saved in `logs/`
- Results are saved in `results/` as JSON files.

## Project Structure

- `src/`: Source code
  - `main.py`: Main evaluation script (CLI entry point)
  - `config.py`: Dataset registry and model catalogues
  - `token_utils.py`: HF token resolution and validation
  - `evaluators/`: Submodule for evaluation logic
    - `base.py`: Shared evaluation logic
- `slurm/`: SLURM batch scripts
- `setup_env.sh`: Automated environment setup
- `logs/`: Log files
- `results/`: Evaluation results# Hugging Face Token & Gated Models Setup

## Quick Start

### For Public Models (No Token Required)
```bash
python src/main.py --model google/flan-t5-small --datasets all
```

### For Gated Models (Requires HF Token)

#### Option 1: Set Environment Variable
```bash
export HF_TOKEN=your_token_here
python src/main.py --model meta-llama/Llama-2-7b-hf --datasets all --check_access
```

#### Option 2: Pass Token as Argument
```bash
python src/main.py --model meta-llama/Llama-2-7b-hf --datasets all --hf_token your_token_here --check_access
```

#### Option 3: Use .env File
1. Copy `.env.example` to `.env`
2. Add your token: `HF_TOKEN=your_token_here`
3. Run the job (token will be loaded automatically)

## SLURM Cluster Usage

### For Public Models
```bash
sbatch slurm/run_benchmark.sh google/flan-t5-small
```

### For Gated Models
```bash
# Option 1: Set HF_TOKEN in environment, then submit
export HF_TOKEN=your_token_here
sbatch slurm/run_benchmark.sh meta-llama/Llama-2-7b-hf

# Option 2: Use sbatch directly (token via env or .env file)
export HF_TOKEN=your_token_here
sbatch --partition=gpu --gres=gpu:1 slurm/run_benchmark.sh meta-llama/Llama-2-7b-hf
```

## Getting Your Hugging Face Token

1. Go to https://huggingface.co/settings/tokens
2. Create a new token (read access is sufficient for inference)
3. Accept the gated model's license at https://huggingface.co/meta-llama/Llama-2-7b-hf (or your chosen model)
4. Copy the token

## Token Security Best Practices

### ⚠️ Do NOT
- Commit `.env` file to version control
- Paste tokens in scripts
- Log tokens to console
- Share tokens via email or chat

### ✅ Do
- Use `.env` files for local development
- Pass tokens via command-line arguments for SLURM jobs
- Use environment variables
- Rotate tokens regularly
- Use tokens with minimal required permissions

## Checking Model Access

The `--check_access` flag validates that you have proper access to a gated model before starting evaluation:

```bash
python src/main.py --model meta-llama/Llama-2-7b-hf --check_access --hf_token your_token_here
```

If access check fails, it will:
- Report if the token is invalid (401 error)
- Report if the model doesn't exist (404 error)
- Suggest checking the model's license agreement

## Common Issues

### Issue: "Access denied to model"
**Solution**: 
1. Verify token is correct
2. Accept the model's license at huggingface.co
3. Check token has "read" access level

### Issue: "Model not found"
**Solution**: 
1. Verify model name is correct (e.g., `meta-llama/Llama-2-7b-hf`)
2. Check it's a real model on huggingface.co

### Issue: "Token not recognized"
**Solution**:
1. Regenerate token from https://huggingface.co/settings/tokens
2. Verify no extra whitespace in token
3. Ensure token starts with `hf_`

## Environment Variables

| Variable | Purpose | Required |
|----------|---------|----------|
| `HF_TOKEN` | Hugging Face API token for gated models | No (only for gated models) |
| `CUDA_VISIBLE_DEVICES` | GPU device selection (in SLURM script) | No |
| `PYTHONPATH` | Python module path | No |

## Testing Token Setup

```bash
# Test if token is valid
python -c "from huggingface_hub import whoami; print(whoami())"

# Test model access
python -c "from transformers import AutoConfig; AutoConfig.from_pretrained('meta-llama/Llama-2-7b-hf')"
```