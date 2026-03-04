# HyperView × Cosmos (nuScenes)

Interactive dataset curation for **nuScenes** using **Cosmos Reason 2**, **Cosmos Curate**, and **Cosmos-Embed**.

## TODO (Top-Level Hackathon Focus)

- [x] Dataset is **nuScenes**
- [x] Use **Cosmos Reason 2** wiring (`cosmos_r2`) to filter/label/annotate clips
- [x] Have a dedicated **Cosmos Curate** panel in the UI (renamed from generic curation wording)
- [x] Use **Cosmos-Embed** embeddings for visual exploration (Euclidean + Hyperbolic)
- [x] Keep a local fixture mode that mimics Cosmos Curate + Cosmos Reason 2 outputs for fast iteration
- [ ] Car tracking layer on top, inspired by FiftyOne’s nuScenes flow
  - Already done: baseline track enrichment, per-clip track metadata, bbox overlay in video panel, track sequence viewer
  - Next: polish into a stronger track-first review workflow (better track filtering/analytics/QA UX)

## What Is Already Done

- End-to-end ingest from `cosmos-curate` split + dedup outputs into HyperView
- Cosmos Reason 2 caption parsing (`<think>` + `<answer>`) and annotation display
- Cosmos-Embed import and 2D layouts for both Euclidean and Poincaré views
- Video-centric review workflow: clip previews, video playback, timeline controls, metadata overlays
- **Cosmos Curate panel** with:
  - curation stats
  - filtering by caption, motion, aesthetic, dedup status
  - tag mutation and tag-based filtering
- Backend APIs for video, preview, annotations, curation stats/filter, tags, and track sequences
- SLURM helper scripts for real H100 runs plus local sync workflow

## What Is In Progress

- Car tracking UX refinement to match a stronger nuScenes object-track triage experience
- Submission polish (final metrics/reporting and demo narrative packaging)

## Main Entry Points

- [scripts/load_cosmos_curate.py](scripts/load_cosmos_curate.py) — Load Cosmos Curate outputs into HyperView
- [src/hyperview/server/app.py](src/hyperview/server/app.py) — FastAPI endpoints for dataset/video/curation/tags/tracks
- [frontend/src/components](frontend/src/components) — UI panels (including **Cosmos Curate** panel)
- [scripts/run_cosmos_curate_slurm_real.sh](scripts/run_cosmos_curate_slurm_real.sh) — Submit real split+dedup on SLURM
- [scripts/sync_cosmos_curate_outputs_from_slurm.sh](scripts/sync_cosmos_curate_outputs_from_slurm.sh) — Sync SLURM outputs locally

## Panels in the App

- Clip Previews
- Video
- **Cosmos Curate**
- Euclidean
- Hyperbolic
- Timeline
- Explorer

## Quick Run (Fixed Ports)

- Backend: `6263`
- Frontend: `3001`

### From fixture (fast local iteration)

```bash
uv run python scripts/load_cosmos_curate.py \
  --split-output-path /private/tmp/nuscenes_fixture_real/split_output \
  --dataset-name nuscenes_fixture_live \
  --persist \
  --no-browser \
  --port 6263
```

```bash
cd frontend
PORT=3001 npm run dev -- --webpack
```

Open `http://127.0.0.1:3001`.

### From real Cosmos Curate outputs

```bash
uv run python scripts/load_cosmos_curate.py \
  --split-output-path ~/cosmos_curate_local_workspace/cookoff/split_output \
  --dedup-output-path ~/cosmos_curate_local_workspace/cookoff/dedup_output \
  --dedup-eps 0.01 \
  --dataset-name cosmos_cookoff_submission \
  --label-mode dedup-status \
  --persist \
  --no-browser \
  --port 6263
```

## Cosmos Curate Pipeline Notes

- Captioning algorithm: `cosmos_r2`
- Embedding algorithm: `cosmos-embed1-448p` (or another Cosmos-Embed variant)
- Dedup: semantic dedup tables + summary ingested into HyperView

For real cluster runs, use:

- `bash scripts/run_cosmos_curate_slurm_real.sh`
- `bash scripts/sync_cosmos_curate_outputs_from_slurm.sh`

These scripts are login-node safe and aligned with this repo’s fixed-port/dev workflow.

## Scope

This repository is the Cosmos-focused HyperView fork for the cookoff.
The local [cosmos-curate](cosmos-curate) clone is kept as a reference/integration dependency.

## License

MIT. See [LICENSE](LICENSE).
