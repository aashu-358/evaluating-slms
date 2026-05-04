#!/bin/bash
# =============================================================================
# SLM Benchmark — Environment Setup
# =============================================================================
# Creates (or recreates) a clean virtual environment with all dependencies.
#
# Usage:
#   ./setup_env.sh              # Auto-detect CUDA version
#   ./setup_env.sh cu124        # Force CUDA 12.4 torch build
#   ./setup_env.sh cu126        # Force CUDA 12.6 torch build
#   ./setup_env.sh cpu          # CPU-only (no GPU)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
VENV_DIR="$SCRIPT_DIR/.venv"
PYTHON="${PYTHON:-python3}"
CUDA_TAG="${1:-auto}"

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ---------------------------------------------------------------------------
# 1. Check Python version
# ---------------------------------------------------------------------------
PY_VERSION=$($PYTHON --version 2>&1 | grep -oP '\d+\.\d+')
PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]; }; then
    error "Python 3.10+ is required (found $PY_VERSION)"
fi
info "Python $PY_VERSION detected"

# ---------------------------------------------------------------------------
# 2. Auto-detect CUDA version if needed
# ---------------------------------------------------------------------------
if [ "$CUDA_TAG" = "auto" ]; then
    if command -v nvidia-smi &>/dev/null; then
        CUDA_VERSION=$(nvidia-smi | grep -oP 'CUDA Version: \K[\d.]+' | head -1)
        CUDA_MAJOR=$(echo "$CUDA_VERSION" | cut -d. -f1)
        CUDA_MINOR=$(echo "$CUDA_VERSION" | cut -d. -f2)
        info "Detected CUDA $CUDA_VERSION"

        # Map to the closest supported torch CUDA tag
        if [ "$CUDA_MAJOR" -ge 13 ]; then
            CUDA_TAG="cu126"  # Latest stable for CUDA 13.x drivers
        elif [ "$CUDA_MINOR" -ge 6 ]; then
            CUDA_TAG="cu126"
        elif [ "$CUDA_MINOR" -ge 4 ]; then
            CUDA_TAG="cu124"
        else
            CUDA_TAG="cu121"
        fi
        info "Selected torch build: $CUDA_TAG"
    else
        warn "No NVIDIA GPU detected — installing CPU-only torch"
        CUDA_TAG="cpu"
    fi
fi

# Map CUDA tag to PyTorch index URL
case "$CUDA_TAG" in
    cu121) TORCH_INDEX="https://download.pytorch.org/whl/cu121" ;;
    cu124) TORCH_INDEX="https://download.pytorch.org/whl/cu124" ;;
    cu126) TORCH_INDEX="https://download.pytorch.org/whl/cu126" ;;
    cpu)   TORCH_INDEX="https://download.pytorch.org/whl/cpu" ;;
    *)     error "Unknown CUDA tag: $CUDA_TAG. Use cu121, cu124, cu126, or cpu." ;;
esac

# ---------------------------------------------------------------------------
# 3. Create / recreate virtual environment
# ---------------------------------------------------------------------------
if [ -d "$VENV_DIR" ]; then
    warn "Existing .venv found — removing and recreating"
    rm -rf "$VENV_DIR"
fi

info "Creating virtual environment at $VENV_DIR"
# Try standard venv first; fall back to --without-pip (common on HPC)
if $PYTHON -m venv "$VENV_DIR" 2>/dev/null; then
    info "Virtual environment created with pip"
else
    warn "ensurepip unavailable — creating venv without pip"
    $PYTHON -m venv --without-pip "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

# Ensure pip is available inside the venv
if ! command -v pip &>/dev/null; then
    info "Bootstrapping pip via get-pip.py"
    if command -v curl &>/dev/null; then
        curl -sS https://bootstrap.pypa.io/get-pip.py | python
    elif command -v wget &>/dev/null; then
        wget -qO- https://bootstrap.pypa.io/get-pip.py | python
    else
        error "Cannot bootstrap pip — install python3-venv or ensure curl/wget is available"
    fi
fi

info "Upgrading pip, setuptools, wheel"
pip install --upgrade pip setuptools wheel --quiet

# ---------------------------------------------------------------------------
# 4. Install PyTorch first (other packages depend on it)
# ---------------------------------------------------------------------------
info "Installing PyTorch ($CUDA_TAG) from $TORCH_INDEX"
if ! pip install torch --index-url "$TORCH_INDEX" --quiet 2>/dev/null; then
    echo ""
    error "Failed to install torch. If this node has no internet access,\n" \
          "       run this script from a login node with network access,\n" \
          "       or pre-download wheels with:\n" \
          "         pip download torch --index-url $TORCH_INDEX -d ./wheels/\n" \
          "         pip install --no-index --find-links=./wheels/ torch"
fi

# Verify torch installed correctly
TORCH_VER=$(python -c "import torch; print(torch.__version__)")
TORCH_CUDA=$(python -c "import torch; print(torch.version.cuda or 'cpu')")
info "Installed torch $TORCH_VER (CUDA: $TORCH_CUDA)"

# ---------------------------------------------------------------------------
# 5. Install remaining dependencies
# ---------------------------------------------------------------------------
info "Installing project dependencies from requirements.txt"
pip install -r "$SCRIPT_DIR/requirements.txt" --quiet

# ---------------------------------------------------------------------------
# 6. Verify critical imports
# ---------------------------------------------------------------------------
info "Verifying critical imports..."
FAILURES=0

for pkg in torch transformers accelerate lm_eval datasets huggingface_hub; do
    if python -c "import $pkg; print(f'  ✅ $pkg {getattr($pkg, \"__version__\", \"OK\")}')" 2>/dev/null; then
        :
    else
        echo -e "  ${RED}❌ $pkg failed to import${NC}"
        FAILURES=$((FAILURES + 1))
    fi
done

# ---------------------------------------------------------------------------
# 7. GPU check
# ---------------------------------------------------------------------------
if [ "$CUDA_TAG" != "cpu" ]; then
    if python -c "import torch; assert torch.cuda.is_available(), 'no GPU'" 2>/dev/null; then
        GPU_NAME=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
        info "GPU available: $GPU_NAME"
    else
        warn "torch.cuda.is_available() returned False — GPU may not be accessible from this node"
    fi
fi

# ---------------------------------------------------------------------------
# 8. Summary
# ---------------------------------------------------------------------------
echo ""
if [ $FAILURES -eq 0 ]; then
    echo -e "${GREEN}============================================${NC}"
    echo -e "${GREEN}  Environment setup complete!${NC}"
    echo -e "${GREEN}============================================${NC}"
    echo ""
    echo "  Activate with:  source .venv/bin/activate"
    echo "  Quick test:     python src/main.py --help"
    echo "  Run eval:       python src/main.py --model google/gemma-3-1b-it --datasets gsm8k --limit 5"
    echo ""
else
    echo -e "${RED}============================================${NC}"
    echo -e "${RED}  Setup completed with $FAILURES import failure(s)${NC}"
    echo -e "${RED}============================================${NC}"
    echo "  Check the errors above and re-run after fixing."
    exit 1
fi
