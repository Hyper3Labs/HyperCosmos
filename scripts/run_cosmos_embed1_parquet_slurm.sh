#!/usr/bin/env bash
set -euo pipefail

# Submit a split-only Cosmos-Curate job that generates Cosmos-Embed1 embeddings
# and writes parquet clip-info outputs (without caption generation).
#
# Runs from your local machine and submits remotely via cosmos-curate slurm.
# Configure everything through environment variables.

host_name="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo "")"
if [[ "${host_name}" =~ ^lx[0-9]+$ ]] || [[ "${host_name}" =~ ^login[0-9]*$ ]]; then
  echo "ERROR: Refusing to run on SLURM login node (${host_name})." >&2
  echo "Run this script from your local machine; it submits jobs remotely via ssh ${LOGIN_NODE:-hpi-cluster}." >&2
  exit 2
fi

# Cluster configuration
LOGIN_NODE="${LOGIN_NODE:-hpi-cluster}"
SLURM_USERNAME="${SLURM_USERNAME:-$USER}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-aisc}"
SLURM_PARTITION="${SLURM_PARTITION:-aisc-batch}"
SLURM_GRES="${SLURM_GRES:-gpu:h100:1}"
SLURM_NUM_NODES="${SLURM_NUM_NODES:-1}"
SLURM_TIME="${SLURM_TIME:-06:00:00}"

# Cluster paths
SLURM_USER_DIR="${SLURM_USER_DIR:-/home/${SLURM_USERNAME}}"
REMOTE_WORKSPACE="${REMOTE_WORKSPACE:-${SLURM_USER_DIR}/cosmos_curate_local_workspace}"
REMOTE_FILES_PATH="${REMOTE_FILES_PATH:-${SLURM_USER_DIR}/job_info}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${SLURM_USER_DIR}/container_images/cosmos-curate_1.0.0.sqsh}"
CONTAINER_MOUNTS="${CONTAINER_MOUNTS:-${SLURM_USER_DIR}/.config/cosmos_curate/config.yaml:/cosmos_curate/config/cosmos_curate.yaml,${REMOTE_WORKSPACE}:/config}"

# Pipeline inputs/outputs
RAW_VIDEOS_DIR="${RAW_VIDEOS_DIR:-/config/cookoff/raw_videos/}"
SPLIT_OUTPUT_DIR="${SPLIT_OUTPUT_DIR:-/config/cookoff/split_output/}"

# Pipeline behavior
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
NO_UPLOAD_CLIPS="${NO_UPLOAD_CLIPS:-0}"
UPLOAD_CLIP_INFO_IN_CHUNKS="${UPLOAD_CLIP_INFO_IN_CHUNKS:-1}"
UPLOAD_CDS_PARQUET="${UPLOAD_CDS_PARQUET:-1}"
SPLIT_EXTRA_ARGS="${SPLIT_EXTRA_ARGS:-}"

JOB_NAME="${JOB_NAME:-cosmos-embed1-parquet}"
WAIT_FOR_COMPLETION="${WAIT_FOR_COMPLETION:-0}"

if [[ -z "${CONTAINER_IMAGE}" ]]; then
  echo "Error: CONTAINER_IMAGE is required (absolute path on cluster)." >&2
  exit 1
fi

if command -v cosmos-curate >/dev/null 2>&1; then
  CURATE_CMD=(cosmos-curate)
elif command -v pixi >/dev/null 2>&1; then
  CURATE_CMD=(pixi run cosmos-curate)
elif command -v uv >/dev/null 2>&1; then
  CURATE_CMD=(uv run cosmos-curate)
else
  echo "Error: could not find 'cosmos-curate', 'pixi', or 'uv' in PATH." >&2
  exit 1
fi

q() {
  printf "%q" "$1"
}

split_flags="--no-generate-captions"
if [[ "${GENERATE_PREVIEWS}" == "1" ]]; then
  split_flags+=" --generate-previews"
fi
if [[ "${SPLIT_LIMIT}" != "0" ]]; then
  split_flags+=" --limit-clips ${SPLIT_LIMIT}"
fi
if [[ "${NO_UPLOAD_CLIPS}" == "1" ]]; then
  split_flags+=" --no-upload-clips"
fi
if [[ "${UPLOAD_CLIP_INFO_IN_CHUNKS}" == "1" ]]; then
  split_flags+=" --upload-clip-info-in-chunks"
fi
if [[ "${UPLOAD_CDS_PARQUET}" == "1" ]]; then
  split_flags+=" --upload-cvds-parquet"
fi
if [[ -n "${SPLIT_EXTRA_ARGS}" ]]; then
  split_flags+=" ${SPLIT_EXTRA_ARGS}"
fi

remote_cmd="python -m cosmos_curate.pipelines.video.run_pipeline split \
  --input-video-path $(q "${RAW_VIDEOS_DIR}") \
  --output-clip-path $(q "${SPLIT_OUTPUT_DIR}") \
  --embedding-algorithm $(q "${EMBEDDING_ALGORITHM}") \
  --splitting-algorithm $(q "${SPLITTING_ALGORITHM}") \
  --transnetv2-threshold ${TRANSNETV2_THRESHOLD} \
  --transnetv2-min-length-s ${TRANSNETV2_MIN_LENGTH_S} \
  --transnetv2-max-length-s ${TRANSNETV2_MAX_LENGTH_S} \
  --motion-filter $(q "${MOTION_FILTER}") \
  --qwen-filter $(q "${QWEN_FILTER}") \
  --captioning-max-output-tokens ${CAPTIONING_MAX_OUTPUT_TOKENS} \
  ${split_flags}"

submit_output="$({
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
    -- bash -lc "${remote_cmd}"
})"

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
