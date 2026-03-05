#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# deploy_pipeline.sh - Upload data & scripts, submit SLURM job
# Run from your local machine (not the cluster login node).
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# ---- Cluster connection ----
LOGIN_NODE="${LOGIN_NODE:-hpi-cluster}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-aisc}"
SLURM_PARTITION="${SLURM_PARTITION:-aisc-batch}"

# ---- Remote paths ----
REMOTE_WORKSPACE="${REMOTE_WORKSPACE:-$HOME/cosmos_pipeline}"

# ---- Local data source ----
LOCAL_CLIPS_DIR="${LOCAL_CLIPS_DIR:-${PROJECT_ROOT}/artifacts/nuscenes_fixture/source_clips}"

# ---- Pipeline config ----
REASON2_MODEL="${REASON2_MODEL:-nvidia/Cosmos-Reason2-8B}"
EMBED_MODEL="${EMBED_MODEL:-nvidia/Cosmos-Embed1-448p}"
CLIP_LIMIT="${CLIP_LIMIT:-0}"
CAPTION_FPS="${CAPTION_FPS:-4}"
MAX_CAPTION_TOKENS="${MAX_CAPTION_TOKENS:-512}"
SLURM_TIME="${SLURM_TIME:-06:00:00}"
SLURM_GRES="${SLURM_GRES:-gpu:h100:1}"

# ---- Safety: refuse to run on login node ----
host_name="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo "")"
if [[ "${host_name}" =~ ^lx[0-9]+$ ]] || [[ "${host_name}" =~ ^login[0-9]*$ ]]; then
    echo "ERROR: Refusing to run on SLURM login node (${host_name})." >&2
    echo "Run this script from your local machine." >&2
    exit 2
fi

echo "============================================"
echo "  Cosmos Pipeline - Deploy & Submit"
echo "============================================"
echo ""
echo "Cluster:    ${LOGIN_NODE}"
echo "Account:    ${SLURM_ACCOUNT}"
echo "Partition:  ${SLURM_PARTITION}"
echo "GPU:        ${SLURM_GRES}"
echo "Time limit: ${SLURM_TIME}"
echo "Reason2:    ${REASON2_MODEL}"
echo "Embed:      ${EMBED_MODEL}"
echo "Clip limit: ${CLIP_LIMIT:-all}"
echo "Local data: ${LOCAL_CLIPS_DIR}"
echo ""

# ---- Validate local data ----
if [[ ! -d "${LOCAL_CLIPS_DIR}" ]]; then
    echo "ERROR: Local clips directory not found: ${LOCAL_CLIPS_DIR}" >&2
    echo "Set LOCAL_CLIPS_DIR to a directory with .mp4 files." >&2
    exit 1
fi

n_clips=$(find "${LOCAL_CLIPS_DIR}" -name '*.mp4' -o -name '*.avi' -o -name '*.mov' | wc -l | tr -d ' ')
if [[ "$n_clips" -eq 0 ]]; then
    echo "ERROR: No video files found in ${LOCAL_CLIPS_DIR}" >&2
    exit 1
fi
echo "Found ${n_clips} video clip(s) to process."
echo ""

# ---- Create remote workspace ----
echo "[1/4] Creating remote workspace..."
ssh "${LOGIN_NODE}" "mkdir -p ${REMOTE_WORKSPACE}/{raw_videos,output,scripts,logs}"
echo "  Done: ${REMOTE_WORKSPACE}"

# ---- Upload video clips ----
echo ""
echo "[2/4] Uploading video clips..."
rsync -avz --progress \
    "${LOCAL_CLIPS_DIR}/" \
    "${LOGIN_NODE}:${REMOTE_WORKSPACE}/raw_videos/"
echo "  Uploaded ${n_clips} clips."

# ---- Upload scripts ----
echo ""
echo "[3/4] Uploading pipeline scripts..."
rsync -avz \
    "${SCRIPT_DIR}/run_pipeline.py" \
    "${SCRIPT_DIR}/submit_pipeline.sbatch" \
    "${LOGIN_NODE}:${REMOTE_WORKSPACE}/scripts/"
echo "  Scripts uploaded."

# ---- Submit SLURM job ----
echo ""
echo "[4/4] Submitting SLURM job..."

JOB_ID=$(ssh "${LOGIN_NODE}" "
    cd ${REMOTE_WORKSPACE} && \
    export COSMOS_INPUT_DIR=${REMOTE_WORKSPACE}/raw_videos && \
    export COSMOS_OUTPUT_DIR=${REMOTE_WORKSPACE}/output && \
    export COSMOS_REASON2_MODEL=${REASON2_MODEL} && \
    export COSMOS_EMBED_MODEL=${EMBED_MODEL} && \
    export COSMOS_CLIP_LIMIT=${CLIP_LIMIT} && \
    export COSMOS_CAPTION_FPS=${CAPTION_FPS} && \
    export COSMOS_MAX_CAPTION_TOKENS=${MAX_CAPTION_TOKENS} && \
    sbatch --parsable \
        --account=${SLURM_ACCOUNT} \
        --partition=${SLURM_PARTITION} \
        --gres=${SLURM_GRES} \
        --time=${SLURM_TIME} \
        --export=ALL \
        scripts/submit_pipeline.sbatch
")

echo ""
echo "============================================"
echo "  SLURM Job Submitted: ${JOB_ID}"
echo "============================================"
echo ""
echo "Monitor:"
echo "  ssh ${LOGIN_NODE} \"squeue -j ${JOB_ID} -h -o '%T %M %R'\""
echo ""
echo "Logs:"

# Wait a moment for SLURM to register the job, then get log paths
sleep 2
ssh "${LOGIN_NODE}" "scontrol show job ${JOB_ID} -o 2>/dev/null | tr ' ' '\n' | grep -E 'StdOut=|StdErr='" || \
    echo "  (will be at ${REMOTE_WORKSPACE}/logs/cosmos_${JOB_ID}.{out,err})"

echo ""
echo "When complete, sync results locally:"
echo "  rsync -avz ${LOGIN_NODE}:${REMOTE_WORKSPACE}/output/ ~/cosmos_curate_local_workspace/cookoff/"
echo ""
echo "Then view in HyperView:"
echo "  uv run python scripts/load_cosmos_curate.py \
    --split-output-path ~/cosmos_curate_local_workspace/cookoff/split_output \
    --dataset-name cosmos_outputs \
    --no-persist --port 6263"
