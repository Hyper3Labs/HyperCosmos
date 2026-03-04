#!/usr/bin/env bash
set -euo pipefail

host_name="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo "")"
if [[ "${host_name}" =~ ^lx[0-9]+$ ]] || [[ "${host_name}" =~ ^login[0-9]*$ ]]; then
	echo "ERROR: Refusing to run on SLURM login node (${host_name})." >&2
	echo "Run this script from your local machine; it syncs files over ssh." >&2
	exit 2
fi

LOGIN_NODE="${LOGIN_NODE:-hpi-cluster}"
SLURM_USERNAME="${SLURM_USERNAME:-$USER}"

SLURM_USER_DIR="${SLURM_USER_DIR:-/home/${SLURM_USERNAME}}"
REMOTE_WORKSPACE="${REMOTE_WORKSPACE:-${SLURM_USER_DIR}/cosmos_curate_local_workspace}"
LOCAL_WORKSPACE="${LOCAL_WORKSPACE:-$HOME/cosmos_curate_local_workspace}"

REMOTE_SPLIT_DIR="${REMOTE_SPLIT_DIR:-${REMOTE_WORKSPACE}/cookoff/split_output/}"
REMOTE_DEDUP_DIR="${REMOTE_DEDUP_DIR:-${REMOTE_WORKSPACE}/cookoff/dedup_output/}"
LOCAL_SPLIT_DIR="${LOCAL_SPLIT_DIR:-${LOCAL_WORKSPACE}/cookoff/split_output/}"
LOCAL_DEDUP_DIR="${LOCAL_DEDUP_DIR:-${LOCAL_WORKSPACE}/cookoff/dedup_output/}"

mkdir -p "${LOCAL_SPLIT_DIR}" "${LOCAL_DEDUP_DIR}"

echo "Syncing split output from ${LOGIN_NODE}:${REMOTE_SPLIT_DIR}"
rsync -avh --progress "${LOGIN_NODE}:${REMOTE_SPLIT_DIR}" "${LOCAL_SPLIT_DIR}"

echo "Syncing dedup output from ${LOGIN_NODE}:${REMOTE_DEDUP_DIR}"
rsync -avh --progress "${LOGIN_NODE}:${REMOTE_DEDUP_DIR}" "${LOCAL_DEDUP_DIR}"

echo "Sync complete."
echo "Local split output: ${LOCAL_SPLIT_DIR}"
echo "Local dedup output: ${LOCAL_DEDUP_DIR}"