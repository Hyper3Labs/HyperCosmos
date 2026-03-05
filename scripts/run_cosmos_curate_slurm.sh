#!/usr/bin/env bash
set -euo pipefail

host_name="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo "")"
if [[ "${host_name}" =~ ^lx[0-9]+$ ]] || [[ "${host_name}" =~ ^login[0-9]*$ ]]; then
  echo "ERROR: Refusing to run on SLURM login node (${host_name})." >&2
  echo "Run this script from your local machine; it submits jobs remotely via ssh ${LOGIN_NODE:-hpi-cluster}." >&2
  exit 2
fi

# User-editable cluster settings
LOGIN_NODE="${LOGIN_NODE:-hpi-cluster}"
SLURM_USERNAME="${SLURM_USERNAME:-$USER}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-aisc}"
SLURM_PARTITION="${SLURM_PARTITION:-aisc-batch}"
SLURM_GRES="${SLURM_GRES:-gpu:h100:1}"
SLURM_NUM_NODES="${SLURM_NUM_NODES:-1}"
SLURM_TIME="${SLURM_TIME:-08:00:00}"

# Cluster paths
SLURM_USER_DIR="${SLURM_USER_DIR:-/home/${SLURM_USERNAME}}"
REMOTE_WORKSPACE="${REMOTE_WORKSPACE:-${SLURM_USER_DIR}/cosmos_curate_local_workspace}"
REMOTE_FILES_PATH="${REMOTE_FILES_PATH:-${SLURM_USER_DIR}/job_info}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${SLURM_USER_DIR}/container_images/cosmos-curate_1.0.0.sqsh}"

# Data pipeline configuration
RAW_VIDEOS_DIR="${RAW_VIDEOS_DIR:-/config/cookoff/raw_videos/}"
SPLIT_OUTPUT_DIR="${SPLIT_OUTPUT_DIR:-/config/cookoff/split_output/}"
DEDUP_OUTPUT_DIR="${DEDUP_OUTPUT_DIR:-/config/cookoff/dedup_output/}"
CAPTIONING_ALGORITHM="${CAPTIONING_ALGORITHM:-cosmos_r2}"
EMBEDDING_ALGORITHM="${EMBEDDING_ALGORITHM:-cosmos-embed1-448p}"
SPLITTING_ALGORITHM="${SPLITTING_ALGORITHM:-transnetv2}"
TRANSNETV2_THRESHOLD="${TRANSNETV2_THRESHOLD:-0.4}"
TRANSNETV2_MIN_LENGTH_S="${TRANSNETV2_MIN_LENGTH_S:-2.0}"
TRANSNETV2_MAX_LENGTH_S="${TRANSNETV2_MAX_LENGTH_S:-60.0}"
MOTION_FILTER="${MOTION_FILTER:-disable}"
QWEN_FILTER="${QWEN_FILTER:-disable}"
CAPTIONING_MAX_OUTPUT_TOKENS="${CAPTIONING_MAX_OUTPUT_TOKENS:-512}"
GENERATE_PREVIEWS="${GENERATE_PREVIEWS:-1}"
SPLIT_LIMIT="${SPLIT_LIMIT:-0}"
DEDUP_EPS="${DEDUP_EPS:-0.01}"
DEDUP_CLUSTERS="${DEDUP_CLUSTERS:-64}"
SPLIT_EXTRA_ARGS="${SPLIT_EXTRA_ARGS:-}"
DEDUP_EXTRA_ARGS="${DEDUP_EXTRA_ARGS:-}"

# Runtime behavior
JOB_NAME="${JOB_NAME:-cookoff-split-dedup}"
WAIT_FOR_COMPLETION="${WAIT_FOR_COMPLETION:-0}"

# Minimal mounts for local/shared-filesystem workflows.
CONTAINER_MOUNTS="${CONTAINER_MOUNTS:-${SLURM_USER_DIR}/.config/cosmos_curate/config.yaml:/cosmos_curate/config/cosmos_curate.yaml,${REMOTE_WORKSPACE}:/config}"

if [[ -z "${CONTAINER_IMAGE}" ]]; then
  echo "Error: CONTAINER_IMAGE is required (absolute path on cluster)." >&2
  echo "Example: export CONTAINER_IMAGE=/home/${SLURM_USERNAME}/container_images/cosmos-curate_1.0.0.sqsh" >&2
  exit 1
fi

if command -v cosmos-curate >/dev/null 2>&1; then
  CURATE_CMD=(cosmos-curate)
elif command -v pixi >/dev/null 2>&1; then
  CURATE_CMD=(pixi run cosmos-curate)
elif command -v uv >/dev/null 2>&1; then
  # Use local workspace package entrypoint without requiring a global install.
  CURATE_CMD=(uv run cosmos-curate)
else
  echo "Error: could not find 'cosmos-curate', 'pixi', or 'uv' in PATH." >&2
  exit 1
fi

submit_output="$(
  cd "$(dirname "$0")/../cosmos-curate"
  "${CURATE_CMD[@]}" slurm submit \
    --login-node "${LOGIN_NODE}" \
    --username "${SLURM_USERNAME}" \
    --account "${SLURM_ACCOUNT}" \
    --partition "${SLURM_PARTITION}" \
    --gres "${SLURM_GRES}" \
    --num-nodes "${SLURM_NUM_NODES}" \
    --time "${SLURM_TIME}" \
    --job-name "${JOB_NAME}" \
    --remote-files-path "${REMOTE_FILES_PATH}" \
    --container-image "${CONTAINER_IMAGE}" \
    --container-mounts "${CONTAINER_MOUNTS}" \
    -- bash -lc "python -m cosmos_curate.pipelines.video.run_pipeline split --input-video-path '${RAW_VIDEOS_DIR}' --output-clip-path '${SPLIT_OUTPUT_DIR}' --captioning-algorithm '${CAPTIONING_ALGORITHM}' --embedding-algorithm '${EMBEDDING_ALGORITHM}' --splitting-algorithm '${SPLITTING_ALGORITHM}' --transnetv2-threshold '${TRANSNETV2_THRESHOLD}' --transnetv2-min-length-s '${TRANSNETV2_MIN_LENGTH_S}' --transnetv2-max-length-s '${TRANSNETV2_MAX_LENGTH_S}' --motion-filter '${MOTION_FILTER}' --qwen-filter '${QWEN_FILTER}' --captioning-max-output-tokens '${CAPTIONING_MAX_OUTPUT_TOKENS}' $( [[ ${GENERATE_PREVIEWS} -eq 1 ]] && echo --generate-previews ) $( [[ ${SPLIT_LIMIT} -gt 0 ]] && echo --limit ${SPLIT_LIMIT} ) ${SPLIT_EXTRA_ARGS} && python -m cosmos_curate.pipelines.video.run_pipeline dedup --input-embeddings-path '${SPLIT_OUTPUT_DIR}' --output-path '${DEDUP_OUTPUT_DIR}' --n-clusters '${DEDUP_CLUSTERS}' --eps-to-extract '${DEDUP_EPS}' ${DEDUP_EXTRA_ARGS}"
)"

echo "${submit_output}"

job_id="$(printf '%s\n' "${submit_output}" | sed -n 's/.*Job submitted with ID:[[:space:]]*\([0-9][0-9]*\).*/\1/p' | tail -n 1)"

if [[ -z "${job_id}" ]]; then
  echo "Error: could not parse job id from submission output." >&2
  exit 1
fi

echo "Submitted SLURM job: ${job_id}"
echo "Monitor logs with:"
echo "  cd cosmos-curate && ${CURATE_CMD[*]} slurm job-log --login-node ${LOGIN_NODE} --username ${SLURM_USERNAME} --job-id ${job_id}"
echo ""
echo "HPI-style status snapshots:"
echo "  ssh ${LOGIN_NODE} \"squeue -j ${job_id} -h -o '%T %M %R'\""
echo "  ssh ${LOGIN_NODE} \"sacct -j ${job_id} --format=State,Elapsed,ExitCode,MaxRSS,NodeList -n --parsable2\""

echo ""
echo "Resolving actual StdOut/StdErr log paths from SLURM..."
ssh "${LOGIN_NODE}" "scontrol show job ${job_id} -o | tr ' ' '\n' | grep -E 'StdOut=|StdErr='" || true

if [[ "${WAIT_FOR_COMPLETION}" != "1" ]]; then
  exit 0
fi

echo "Waiting for job ${job_id} to finish..."
while ssh "${LOGIN_NODE}" "squeue -h -j ${job_id}" | grep -q .; do
  ssh "${LOGIN_NODE}" "squeue -j ${job_id} -h -o '%T %M %R'" || true
  sleep 30
done

final_state="$(ssh "${LOGIN_NODE}" "sacct -n -X -j ${job_id} --format=State | head -n 1 | awk '{print \$1}'" || true)"
if [[ -z "${final_state}" ]]; then
  echo "Job ${job_id} is no longer in queue. Could not fetch final state via sacct." >&2
  exit 1
fi

echo "Job ${job_id} final state: ${final_state}"
if [[ "${final_state}" != COMPLETED* ]]; then
  exit 1
fi