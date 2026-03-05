#!/bin/bash
#SBATCH --job-name=cosmos_pipeline
#SBATCH --output=/sc/home/matin.mahmood/cosmos_pipeline/logs/cosmos_%j.out
#SBATCH --error=/sc/home/matin.mahmood/cosmos_pipeline/logs/cosmos_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:h100:1

# ============================================================
# submit_pipeline.sbatch - SLURM job script for Cosmos pipeline
# Expects env vars set by deploy_pipeline.sh
# ============================================================

set -euo pipefail

echo "============================================"
echo "  Cosmos Pipeline Job Started"
echo "============================================"
echo "Job ID:        ${SLURM_JOB_ID:-unknown}"
echo "Node:          $(hostname)"
echo "Start time:    $(date)"
echo "Working dir:   $(pwd)"
echo ""

# ---- Required env vars from deploy_pipeline.sh ----
COSMOS_INPUT_DIR="${COSMOS_INPUT_DIR:-}"
COSMOS_OUTPUT_DIR="${COSMOS_OUTPUT_DIR:-}"
COSMOS_REASON2_MODEL="${COSMOS_REASON2_MODEL:-nvidia/Cosmos-Reason2-8B}"
COSMOS_EMBED_MODEL="${COSMOS_EMBED_MODEL:-nvidia/Cosmos-Embed1-448p}"
COSMOS_CLIP_LIMIT="${COSMOS_CLIP_LIMIT:-0}"
COSMOS_CAPTION_FPS="${COSMOS_CAPTION_FPS:-4}"
COSMOS_MAX_CAPTION_TOKENS="${COSMOS_MAX_CAPTION_TOKENS:-512}"

if [[ -z "${COSMOS_INPUT_DIR}" || -z "${COSMOS_OUTPUT_DIR}" ]]; then
    echo "ERROR: COSMOS_INPUT_DIR and COSMOS_OUTPUT_DIR must be set." >&2
    exit 1
fi

echo "Input dir:     ${COSMOS_INPUT_DIR}"
echo "Output dir:    ${COSMOS_OUTPUT_DIR}"
echo "Reason2 model: ${COSMOS_REASON2_MODEL}"
echo "Embed model:   ${COSMOS_EMBED_MODEL}"
echo "Clip limit:    ${COSMOS_CLIP_LIMIT}"
echo ""

# ---- Ensure output structure ----
mkdir -p "${COSMOS_OUTPUT_DIR}"
mkdir -p "$(dirname "${SLURM_OUTPUT}")" "$(dirname "${SLURM_ERROR}")"

# ---- Environment setup ----
echo "[1/3] Loading environment..."
module purge || true
module load cuda || true

# Prefer uv if available; otherwise fallback to local venv
if command -v uv >/dev/null 2>&1; then
    echo "Using uv environment"
    RUN_PREFIX=(uv run)
else
    echo "uv not found, creating fallback venv"
    VENV_DIR="${HOME}/.venvs/cosmos_pipeline"
    python3 -m venv "${VENV_DIR}"
    # shellcheck disable=SC1090
    source "${VENV_DIR}/bin/activate"
    python -m pip install --upgrade pip
    python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    python -m pip install transformers decord av pillow numpy pyarrow huggingface_hub sentencepiece
    RUN_PREFIX=()
fi

# ---- Diagnostics ----
echo ""
echo "[2/3] Diagnostics"
nvidia-smi || true
python3 --version || true

if [[ ${#RUN_PREFIX[@]} -gt 0 ]]; then
    "${RUN_PREFIX[@]}" python - <<'PY'
import torch
print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)}")
PY
else
    python - <<'PY'
import torch
print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)}")
PY
fi

# ---- Run pipeline ----
echo ""
echo "[3/3] Running pipeline"
CMD=(python scripts/run_pipeline.py
    --input-dir "${COSMOS_INPUT_DIR}"
    --output-dir "${COSMOS_OUTPUT_DIR}"
    --reason2-model "${COSMOS_REASON2_MODEL}"
    --embed-model "${COSMOS_EMBED_MODEL}"
    --caption-fps "${COSMOS_CAPTION_FPS}"
    --max-caption-tokens "${COSMOS_MAX_CAPTION_TOKENS}")

if [[ "${COSMOS_CLIP_LIMIT}" != "0" ]]; then
    CMD+=(--limit "${COSMOS_CLIP_LIMIT}")
fi

echo "Command: ${CMD[*]}"

if [[ ${#RUN_PREFIX[@]} -gt 0 ]]; then
    "${RUN_PREFIX[@]}" "${CMD[@]}"
else
    "${CMD[@]}"
fi

EXIT_CODE=$?

echo ""
echo "============================================"
echo "  Cosmos Pipeline Job Finished"
echo "============================================"
echo "End time:      $(date)"
echo "Exit code:     ${EXIT_CODE}"
echo "Output root:   ${COSMOS_OUTPUT_DIR}"
echo ""

# Basic output summary
if [[ -d "${COSMOS_OUTPUT_DIR}/split_output" ]]; then
    echo "Produced files:"
    find "${COSMOS_OUTPUT_DIR}/split_output" -type f | wc -l | awk '{print "  total files:", $1}'
    [[ -f "${COSMOS_OUTPUT_DIR}/split_output/summary.json" ]] && \
        echo "  summary: ${COSMOS_OUTPUT_DIR}/split_output/summary.json"
fi

exit ${EXIT_CODE}
