"""Compute submission KPIs from Cosmos-Curate outputs.

This script aggregates split + dedup artifacts into metrics used in the hackathon
submission and demo narrative.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def _normalize_path(path_str: str) -> Path:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _dedup_summary_path(dedup_output_path: Path, dedup_eps: float) -> Path:
    tag = f"{dedup_eps:.6g}".rstrip("0").rstrip(".")
    return dedup_output_path / "extraction" / f"dedup_summary_{tag}.csv"


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _load_split_metrics(split_output_path: Path) -> dict[str, Any]:
    summary_path = split_output_path / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing split summary file: {summary_path}")

    summary = _read_json(summary_path)
    clips_passed = int(summary.get("total_num_clips_passed", 0))
    clips_with_caption = int(summary.get("total_num_clips_with_caption", 0))
    clips_with_embeddings = int(summary.get("total_num_clips_with_embeddings", 0))
    clips_transcoded = int(summary.get("total_num_clips_transcoded", 0))

    return {
        "embedding_algorithm": summary.get("embedding_algorithm"),
        "num_input_videos": int(summary.get("num_input_videos", 0)),
        "num_processed_videos": int(summary.get("num_processed_videos", 0)),
        "pipeline_run_time_min": float(summary.get("pipeline_run_time", 0.0)),
        "total_video_duration_sec": float(summary.get("total_video_duration", 0.0)),
        "total_clip_duration_sec": float(summary.get("total_clip_duration", 0.0)),
        "clips_passed": clips_passed,
        "clips_transcoded": clips_transcoded,
        "clips_with_caption": clips_with_caption,
        "clips_with_embeddings": clips_with_embeddings,
        "caption_coverage_pct": _safe_div(clips_with_caption, clips_passed) * 100.0,
        "embedding_coverage_pct": _safe_div(clips_with_embeddings, clips_passed) * 100.0,
    }


def _load_dedup_metrics(dedup_output_path: Path, dedup_eps: float) -> dict[str, Any]:
    summary_path = _dedup_summary_path(dedup_output_path, dedup_eps)

    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if rows:
            row = rows[0]
            kept = int(row.get("kept", 0))
            removed = int(row.get("removed", 0))
            total = int(row.get("total", 0))
            reduction_pct = _safe_div(removed, total) * 100.0
            return {
                "eps": float(row.get("eps", dedup_eps)),
                "kept": kept,
                "removed": removed,
                "total": total,
                "reduction_pct": reduction_pct,
            }

    threshold = 1.0 - dedup_eps
    pruning_dir = dedup_output_path / "extraction" / "semdedup_pruning_tables"
    if not pruning_dir.exists():
        return {
            "eps": dedup_eps,
            "kept": 0,
            "removed": 0,
            "total": 0,
            "reduction_pct": 0.0,
        }

    kept = 0
    total = 0
    for parquet_path in sorted(pruning_dir.glob("cluster_*.parquet")):
        table = pq.read_table(parquet_path, columns=["cosine_sim_score"])
        scores = table.column("cosine_sim_score").to_pylist()
        for score in scores:
            if score is None:
                continue
            total += 1
            if float(score) <= threshold:
                kept += 1

    removed = max(total - kept, 0)
    return {
        "eps": dedup_eps,
        "kept": kept,
        "removed": removed,
        "total": total,
        "reduction_pct": _safe_div(removed, total) * 100.0,
    }


def _top_duplicate_pairs(
    dedup_output_path: Path,
    *,
    dedup_eps: float,
    top_k: int,
) -> list[dict[str, Any]]:
    pruning_dir = dedup_output_path / "extraction" / "semdedup_pruning_tables"
    if not pruning_dir.exists() or top_k <= 0:
        return []

    threshold = 1.0 - dedup_eps
    rows: list[dict[str, Any]] = []

    for parquet_path in sorted(pruning_dir.glob("cluster_*.parquet")):
        table = pq.read_table(parquet_path, columns=["id", "max_id", "cosine_sim_score"])
        ids = table.column("id").to_pylist()
        max_ids = table.column("max_id").to_pylist()
        scores = table.column("cosine_sim_score").to_pylist()

        for clip_id, max_id, score in zip(ids, max_ids, scores):
            if clip_id is None or max_id is None or score is None:
                continue
            score_f = float(score)
            if score_f <= threshold:
                continue
            rows.append(
                {
                    "id": str(clip_id),
                    "max_id": str(max_id),
                    "cosine_sim_score": score_f,
                    "cluster_file": parquet_path.name,
                }
            )

    rows.sort(key=lambda x: x["cosine_sim_score"], reverse=True)
    return rows[:top_k]


def _to_markdown(metrics: dict[str, Any]) -> str:
    split_metrics = metrics["split"]
    dedup_metrics = metrics.get("dedup")

    lines = [
        "# Cosmos-Curate Submission Metrics",
        "",
        "## Split Pipeline",
        "",
        f"- Input videos: **{split_metrics['num_input_videos']}**",
        f"- Processed videos: **{split_metrics['num_processed_videos']}**",
        f"- Clips passed: **{split_metrics['clips_passed']}**",
        f"- Caption coverage: **{split_metrics['caption_coverage_pct']:.2f}%**",
        f"- Embedding coverage: **{split_metrics['embedding_coverage_pct']:.2f}%**",
        f"- Embedding algorithm: **{split_metrics['embedding_algorithm']}**",
        f"- Pipeline runtime: **{split_metrics['pipeline_run_time_min']:.2f} min**",
    ]

    if dedup_metrics is not None:
        lines += [
            "",
            "## Semantic Dedup",
            "",
            f"- Epsilon: **{dedup_metrics['eps']}**",
            f"- Total clips considered: **{dedup_metrics['total']}**",
            f"- Kept clips: **{dedup_metrics['kept']}**",
            f"- Removed duplicates: **{dedup_metrics['removed']}**",
            f"- Reduction: **{dedup_metrics['reduction_pct']:.2f}%**",
        ]

    top_pairs = metrics.get("top_duplicate_pairs", [])
    if top_pairs:
        lines += [
            "",
            "## Top Duplicate Pairs",
            "",
            "| id | max_id | cosine_sim_score | cluster_file |",
            "|---|---|---:|---|",
        ]
        for row in top_pairs:
            lines.append(
                f"| {row['id']} | {row['max_id']} | {row['cosine_sim_score']:.6f} | {row['cluster_file']} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute hackathon KPIs from Cosmos-Curate outputs")
    parser.add_argument("--split-output-path", required=True, help="Path to Cosmos-Curate split output")
    parser.add_argument("--dedup-output-path", default=None, help="Path to Cosmos-Curate dedup output")
    parser.add_argument("--dedup-eps", type=float, default=0.01, help="Epsilon used in dedup")
    parser.add_argument("--top-duplicates", type=int, default=20, help="Top duplicate pairs to include")
    parser.add_argument(
        "--output-json",
        default=None,
        help="Output JSON path (default: <split-output>/submission_metrics.json)",
    )
    parser.add_argument(
        "--output-markdown",
        default=None,
        help="Output markdown path (default: <split-output>/submission_metrics.md)",
    )
    args = parser.parse_args()

    split_output_path = _normalize_path(args.split_output_path)
    dedup_output_path = _normalize_path(args.dedup_output_path) if args.dedup_output_path else None

    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else split_output_path / "submission_metrics.json"
    )
    output_markdown = (
        Path(args.output_markdown).expanduser().resolve()
        if args.output_markdown
        else split_output_path / "submission_metrics.md"
    )

    metrics: dict[str, Any] = {
        "split": _load_split_metrics(split_output_path),
    }

    if dedup_output_path is not None:
        metrics["dedup"] = _load_dedup_metrics(dedup_output_path, args.dedup_eps)
        metrics["top_duplicate_pairs"] = _top_duplicate_pairs(
            dedup_output_path,
            dedup_eps=args.dedup_eps,
            top_k=args.top_duplicates,
        )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text(_to_markdown(metrics), encoding="utf-8")

    print(f"Wrote metrics JSON: {output_json}")
    print(f"Wrote metrics markdown: {output_markdown}")


if __name__ == "__main__":
    main()
