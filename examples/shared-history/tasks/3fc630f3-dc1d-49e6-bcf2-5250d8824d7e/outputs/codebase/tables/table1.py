## tables/table1.py
"""Orchestrate generation of the ILSVRC-2010 comparison table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from baselines.sift_fisher_vectors import run_sift_fisher_vectors_evaluation
from baselines.sparse_coding import run_sparse_coding_evaluation
from evaluation.evaluator import evaluate_checkpoint


__all__ = ["generate_table1", "run_table1"]


def _read_json(path: Path) -> dict[str, Any]:
    """Load one JSON artifact and require an object at its root."""
    if not path.is_file():
        raise FileNotFoundError(f"Required Table 1 artifact does not exist: {path}")
    with path.open("r", encoding="utf-8") as input_file:
        payload = json.load(input_file)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Table 1 artifact must contain an object: {path}")
    return dict(payload)


def _artifact_path(config: Mapping[str, Any], name: str) -> Path:
    """Resolve one configured evaluation artifact path."""
    inputs = config.get("inputs", {})
    if not isinstance(inputs, Mapping):
        raise TypeError("config['inputs'] must be a mapping.")
    value = inputs.get(name)
    if value is None:
        raise ValueError(f"Table 1 requires the configured input '{name}'.")
    return Path(str(value)).expanduser().resolve()


def _metric(payload: Mapping[str, Any], name: str) -> float | None:
    """Read a metric from the canonical or nested result schemas."""
    containers: list[Mapping[str, Any]] = [payload]
    for key in ("metrics", "evaluation"):
        value = payload.get(key)
        if isinstance(value, Mapping):
            containers.append(value)
    for container in containers:
        value = container.get(name)
        if value is not None:
            return float(value)
    return None


def _row(model: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one measured model result into the table schema."""
    return {
        "model": model,
        "top1_error": _metric(payload, "top1_error"),
        "top5_error": _metric(payload, "top5_error"),
    }


def _write_artifacts(
    output_dir: Path,
    rows: list[dict[str, Any]],
) -> dict[str, str]:
    """Write the machine-readable and rendered Table 1 artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "table1.json"
    with json_path.open("w", encoding="utf-8") as output_file:
        json.dump({"rows": rows}, output_file, indent=2, sort_keys=True)
        output_file.write("\n")

    csv_path = output_dir / "table1.csv"
    fieldnames = ("model", "top1_error", "top5_error")
    with csv_path.open("w", encoding="utf-8", newline="") as output_file:
        output_file.write("model,top1_error,top5_error\n")
        for row in rows:
            values = [
                "" if row[key] is None else f"{100.0 * row[key]:.1f}%"
                for key in fieldnames[1:]
            ]
            output_file.write(f"{row['model']},{values[0]},{values[1]}\n")

    markdown_path = output_dir / "table1.md"
    with markdown_path.open("w", encoding="utf-8") as output_file:
        output_file.write("| Model | Top-1 error | Top-5 error |\n")
        output_file.write("|---|---:|---:|\n")
        for row in rows:
            top1 = "—" if row["top1_error"] is None else f"{100.0 * row['top1_error']:.1f}%"
            top5 = "—" if row["top5_error"] is None else f"{100.0 * row['top5_error']:.1f}%"
            output_file.write(f"| {row['model']} | {top1} | {top5} |\n")

    return {
        "table": str(markdown_path),
        "data": str(json_path),
        "csv": str(csv_path),
    }


def generate_table1(
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    force: bool = False,
    skip_evaluation: bool = False,
) -> dict[str, Any]:
    """Evaluate configured Table 1 methods and render their measured results.

    Args:
        config: Fully resolved Table 1 experiment configuration.
        output_dir: Directory receiving the table artifacts.
        force: Rerun configured evaluations even when artifacts already exist.
        skip_evaluation: Consume existing evaluation artifacts without running
            configured evaluations.

    Returns:
        A mapping containing table rows and generated artifact paths.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    if not skip_evaluation:
        sparse_output = destination / "sparse_coding"
        sift_output = destination / "sift_fisher_vectors"

        if force or not (sparse_output / "metrics.json").is_file():
            run_sparse_coding_evaluation(config, sparse_output)

        if force or not (sift_output / "metrics.json").is_file():
            run_sift_fisher_vectors_evaluation(config, sift_output)

        checkpoint_value = config.get("checkpoint")
        if checkpoint_value is None:
            paths = config.get("paths", {})
            if isinstance(paths, Mapping):
                checkpoint_value = paths.get("best_checkpoint")
        if checkpoint_value is None:
            raise ValueError(
                "Table 1 requires an explicitly configured CNN checkpoint."
            )
        cnn_output = destination / "cnn"
        evaluate_checkpoint(
            config,
            Path(str(checkpoint_value)).expanduser().resolve(),
            split=str(config.get("evaluation", {}).get("split", "test")),
        )
        if cnn_output.is_dir():
            for artifact in cnn_output.iterdir():
                if artifact.is_file():
                    artifact.unlink()
            cnn_output.rmdir()

    sparse_metrics = _read_json(
        _artifact_path(config, "sparse_coding_metrics")
    )
    sift_metrics = _read_json(
        _artifact_path(config, "sift_fisher_vectors_metrics")
    )
    cnn_metrics = _read_json(_artifact_path(config, "cnn_metrics"))

    rows = [
        _row("Sparse coding", sparse_metrics),
        _row("SIFT + FVs", sift_metrics),
        _row("CNN", cnn_metrics),
    ]

    artifacts = _write_artifacts(destination, rows)
    return {
        "table": "table1",
        "rows": rows,
        "artifacts": artifacts,
    }


def run_table1(
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    force: bool = False,
    skip_evaluation: bool = False,
) -> dict[str, Any]:
    """Compatibility entry point for programmatic Table 1 generation."""
    return generate_table1(
        config,
        output_dir,
        force=force,
        skip_evaluation=skip_evaluation,
    )