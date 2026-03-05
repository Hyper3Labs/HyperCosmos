# HyperView × Cosmos (nuScenes)

Interactive dataset curation for nuScenes using Cosmos Reason 2, Cosmos Curate, and Cosmos-Embed.

## Quickstart

This repo ships a precomputed nuScenes bundle at `artifacts/nuscenes_r2_e1`.
Use this path for the default local run.

1. Clone and enter the repo.

```bash
git clone https://github.com/Hyper3Labs/nvidia-hyper.git
cd nvidia-hyper
```

2. Install dependencies.

```bash
uv sync
cd frontend && npm install && cd ..
```

3. Start backend on the fixed port (`6263`).

```bash
uv run python scripts/load_cosmos_curate.py \
	--split-output-path ./artifacts/nuscenes_r2_e1/split_output \
	--dataset-name nuscenes_r2_e1 \
	--no-persist \
	--no-browser \
	--port 6263
```

4. Start frontend on the fixed port (`3001`).

```bash
cd frontend
PORT=3001 npm run dev
```

5. Open `http://127.0.0.1:3001`.

## Recompute nuScenes Annotations And Embeddings

We currently include pre-computed annotation (Cosmos-Reason-2-8B) and embeddings (Cosmos-Embed1) under artifacts/nuscenes_r2_e1

Use this when you want to regenerate Cosmos-Curate outputs (captions + embeddings) from source videos.

1. Ensure your raw videos are available for the SLURM workflow at:
`~/cosmos_curate_local_workspace/cookoff/raw_videos/` (cluster side).

2. Submit split+dedup on SLURM:

```bash
bash scripts/run_cosmos_curate_slurm.sh
```

3. Sync results back locally:

```bash
bash scripts/sync_cosmos_curate_outputs_from_slurm.sh
```

4. Refresh the shipped bundle from synced outputs:

```bash
mkdir -p artifacts/nuscenes_r2_e1/split_output
rsync -av --delete \
	"$HOME/cosmos_curate_local_workspace/cookoff/split_output/" \
	"artifacts/nuscenes_r2_e1/split_output/"
```

5. Reload backend from `artifacts/nuscenes_r2_e1/split_output` (same command as quickstart).

## Dedicated SLURM Helpers (Single Stage)

These scripts are cluster-agnostic wrappers around `cosmos-curate slurm submit`.
Run them from your local machine and configure via env vars.

- Required on most clusters: `CONTAINER_IMAGE` (absolute path on cluster).
- Common overrides: `LOGIN_NODE`, `SLURM_USERNAME`, `SLURM_ACCOUNT`, `SLURM_PARTITION`, `SLURM_GRES`, `SLURM_TIME`, `RAW_VIDEOS_DIR`, `SPLIT_OUTPUT_DIR`.

### Cosmos-Embed1 embeddings -> parquet (no captions)

```bash
CONTAINER_IMAGE=/path/on/cluster/cosmos-curate_1.0.0.sqsh \
RAW_VIDEOS_DIR=/config/cookoff/raw_videos/ \
SPLIT_OUTPUT_DIR=/config/cookoff/split_output/ \
EMBEDDING_ALGORITHM=cosmos-embed1-448p \
bash scripts/run_cosmos_embed1_parquet_slurm.sh
```

### Cosmos-Reason2 annotations only (no embeddings)

```bash
CONTAINER_IMAGE=/path/on/cluster/cosmos-curate_1.0.0.sqsh \
RAW_VIDEOS_DIR=/config/cookoff/raw_videos/ \
SPLIT_OUTPUT_DIR=/config/cookoff/split_output/ \
CAPTIONING_ALGORITHM=cosmos_r2 \
bash scripts/run_cosmos_reason2_annotations_slurm.sh
```

## Fixture Workflow (Testing/Development Only)

Use fixture mode only for smoke tests and UI iteration. We used the fixtures for quick iteration on the UI

```bash
# Optional: fetch sample nuScenes frames when no local frames are available.
uv run python scripts/download_nuscenes_hf.py

# Build fixture artifacts.
uv run python scripts/create_nuscenes_fixture.py

# Serve fixture dataset.
uv run python scripts/load_cosmos_curate.py \
	--split-output-path ./artifacts/nuscenes_fixture/split_output \
	--dataset-name nuscenes_fixture_live \
	--no-persist \
	--no-browser \
	--port 6263
```

## License

MIT. See [LICENSE](LICENSE).
