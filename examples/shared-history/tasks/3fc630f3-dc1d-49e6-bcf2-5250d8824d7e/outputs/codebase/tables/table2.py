## tables/table2.py
"""Orchestrate generation of the ILSVRC-2012 comparison table."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

from baselines.cnn_ensemble import CNNEnsembleExperiment
from baselines.sift_fisher_vectors_ilsvrc2012 import (
    run_sift_fisher_vectors_ilsvrc2012_evaluation,
)


__all__ = ["generate_table2", "run_table2"]


def _read_json(path: Path) -> dict[str, Any]:
    """Load one JSON artifact and require an object at its root."""
    if not path.is_file():
        raise FileNotFoundError(f"Required Table 2 artifact does not exist: {path}")
    with path.open("r", encoding="utf-8") as input_file:
        payload = json.load(input_file)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Table 2 artifact must contain an object: {path}")
    return dict(payload)


def _artifact_path(config: Mapping[str, Any], name: str) -> Path:
    """Resolve one configured evaluation artifact path."""
    inputs = config.get("inputs", {})
    if not isinstance(inputs, Mapping):
        raise TypeError("config['inputs'] must be a mapping.")
    value = inputs.get(name)
    if value is None:
        raise ValueError(f"Table 2 requires the configured input '{name}'.")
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


def _test_metric(payload: Mapping[str, Any], name: str) -> float | None:
    """Read a test-split metric when the artifact contains one."""
    test = payload.get("test")
    if isinstance(test, Mapping):
        value = test.get(name)
        return None if value is None else float(value)
    return _metric(payload, f"test_{name}")


def _row(
    model: str,
    payload: Mapping[str, Any],
    *,
    validation_top1: bool = True,
    validation_top5: bool = True,
    test_top5: bool = True,
) -> dict[str, Any]:
    """Normalize one measured model result into the table schema."""
    return {
        "model": model,
        "top1_validation": _metric(payload, "top1_error") if validation_top1 else None,
        "top5_validation": _metric(payload, "top5_error") if validation_top5 else None,
        "top5_test": _test_metric(payload, "top5_error") if test_top5 else None,
    }


def _write_artifacts(
    output_dir: Path,
    rows: list[dict[str, Any]],
) -> dict[str, str]:
    """Write the machine-readable and rendered Table 2 artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "table2.json"
    with json_path.open("w", encoding="utf-8") as output_file:
        json.dump({"rows": rows}, output_file, indent=2, sort_keys=True)
        output_file.write("\n")

    csv_path = output_dir / "table2.csv"
    fieldnames = ("model", "top1_validation", "top5_validation", "top5_test")
    with csv_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    markdown_path = output_dir / "table2.md"
    with markdown_path.open("w", encoding="utf-8") as output_file:
        output_file.write("| Model | Top-1 validation | Top-5 validation | Top-5 test |\n")
        output_file.write("|---|---:|---:|---:|\n")
        for row in rows:
            values = []
            for key in fieldnames[1:]:
                value = row[key]
                values.append("—" if value is None else f"{100.0 * value:.1f}%")
            output_file.write(
                f"| {row['model']} | {values[0]} | {values[1]} | {values[2]} |\n"
            )

    return {
        "table": str(markdown_path),
        "data": str(json_path),
        "csv": str(csv_path),
    }


def generate_table2(
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    force: bool = False,
    skip_evaluation: bool = False,
) -> dict[str, Any]:
    """Evaluate configured Table 2 methods and render their measured results.

    Args:
        config: Fully resolved Table 2 experiment configuration.
        output_dir: Directory receiving the table artifacts.
        force: Rerun configured ensemble and baseline evaluations even when
            their artifacts already exist.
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
        ensemble = config.get("ensemble")
        if isinstance(ensemble, Mapping) and ensemble.get("members"):
            ensemble_output = destination / "ensemble"
            ensemble_result = CNNEnsembleExperiment(
                dict(config),
                seed=int(config.get("seed", 0)),
            )
            ensemble_result.run()

        baseline_config = config.get("baseline")
        if isinstance(baseline_config, Mapping):
            baseline_output = destination / "sift_fisher_vectors"
            baseline_result = run_sift_fisher_vectors_ilsvrc2012_evaluation(
                config,
                baseline_output,
            )
            if not isinstance(baseline_result, Mapping):
                raise TypeError(
                    "The SIFT/Fisher-Vector baseline returned an invalid result."
                )

    single = _read_json(_artifact_path(config, "single_metrics"))
    ensemble5 = _read_json(_artifact_path(config, "ensemble5_metrics"))
    pretrained_single = _read_json(
        _artifact_path(config, "pretrained_single_metrics")
    )
    ensemble7 = _read_json(_artifact_path(config, "ensemble7_metrics"))

    rows = [
        _row("SIFT + FVs", {}),
        _row("1 CNN", single),
        _row("5 CNNs", ensemble5),
        _row("1 CNN*", pretrained_single),
        _row("7 CNNs*", ensemble7),
    ]

    baseline_input = config.get("inputs", {}).get("sift_fisher_vectors_metrics")
    if baseline_input is not None:
        baseline = _read_json(Path(str(baseline_input)).expanduser().resolve())
        rows[0] = _row(
            "SIFT + FVs",
            baseline,
            validation_top1=False,
            validation_top5=False,
            test_top5=True,
        )

    artifacts = _write_artifacts(destination, rows)
    return {
        "table": "table2",
        "rows": rows,
        "artifacts": artifacts,
    }


def run_table2(
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    force: bool = False,
    skip_evaluation: bool = False,
) -> dict[str, Any]:
    """Compatibility entry point for programmatic Table 2 generation."""
    return generate_table2(
        config,
        output_dir,
        force=force,
        skip_evaluation=skip_evaluation,
    )