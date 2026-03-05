"""Convert per-clip pickle embeddings into per-clip parquet files.

This utility reads ``*.pickle`` embeddings from an input directory and writes
``*.parquet`` files with columns ``id`` and ``embedding`` into an output
directory.

Usage:
    uv run python scripts/cluster/convert_pickle_embeddings_to_parquet.py \
        --input-dir artifacts/nuscenes_r2_e1/split_output/ce1_embd \
        --output-dir artifacts/nuscenes_r2_e1/split_output/ce1_embd_parquet
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _payload_to_vector(payload: object) -> np.ndarray:
    if isinstance(payload, np.ndarray):
        vec = payload.astype(np.float32)
    elif isinstance(payload, (list, tuple)):
        vec = np.asarray(payload, dtype=np.float32)
    elif isinstance(payload, dict):
        vec = None
        for key in ("embedding", "vector", "emb", "embd"):
            if key in payload:
                vec = np.asarray(payload[key], dtype=np.float32)
                break
        if vec is None:
            raise ValueError("dict payload has no supported embedding key")
    else:
        raise ValueError(f"unsupported payload type: {type(payload)}")

    if vec.ndim != 1 or vec.size == 0 or np.any(~np.isfinite(vec)):
        raise ValueError(f"invalid embedding vector shape/values: shape={vec.shape}")
    return vec


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert pickle embeddings to parquet")
    parser.add_argument("--input-dir", required=True, help="Directory with *.pickle files")
    parser.add_argument("--output-dir", required=True, help="Directory to write *.parquet files")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("*.pickle"))
    if not files:
        raise RuntimeError(f"No pickle embeddings found in {input_dir}")

    converted = 0
    for pickle_path in files:
        clip_id = pickle_path.stem
        out_path = output_dir / f"{clip_id}.parquet"

        with pickle_path.open("rb") as f:
            payload = pickle.load(f)

        vec = _payload_to_vector(payload)
        table = pa.table(
            {
                "id": pa.array([clip_id], type=pa.string()),
                "embedding": pa.array([vec.tolist()], type=pa.list_(pa.float32())),
            }
        )
        pq.write_table(table, out_path)
        converted += 1

    print(f"converted={converted}")
    print(f"parquet_total={len(list(output_dir.glob('*.parquet')))}")


if __name__ == "__main__":
    main()
