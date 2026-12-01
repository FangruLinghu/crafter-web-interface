## tables/fall2009_table.py
"""Orchestrate generation of the ImageNet Fall 2009 comparison table.

The Fall 2009 experiment evaluates the sixth-convolution CNN on the
deterministic 50/50 train/test split of the 10,184-category release and
compares it against the previously published method cited by the paper.

This module is an orchestrator only.  Model construction, ten-patch
inference, metric computation, and the prior-method baseline all live in
their own modules and are imported here.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from baselines.prior_fall2009 import run_prior_fall2009_evaluation
from evaluation.evaluator import evaluate_checkpoint
from utils.config import resolve_config
from utils.logging import write_json


__all__ = [
    "generate_fall2009_table",
    "run_fall2009_table",
    "main",
]


#: Display names used for the two rows of the Fall 2009 table.
CNN_ROW_NAME = "CNN with sixth convolutional layer"
PRIOR_ROW_NAME = "Prior published method [19]"


def _read_json(path: Path) -> dict[str, Any]:
    """Load one JSON artifact and require an object at its root."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Required Fall 2009 table artifact does not exist: {path}"
        )
    with path.open("r", encoding="utf-8") as input_file:
        payload = json.load(input_file)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Fall 2009 table artifact must contain an object: {path}")
    return dict(payload)


def _artifact_path(config: Mapping[str, Any], name: str) -> Path:
    """Resolve one configured evaluation artifact path."""
    inputs = config.get("inputs", {})
    if not isinstance(inputs, Mapping):
        raise TypeError("config['inputs'] must be a mapping.")
    value = inputs.get(name)
    if value is None:
        raise ValueError(
            f"The Fall 2009 table requires the configured input '{name}'."
        )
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
        "dataset": payload.get("dataset"),
        "top1_error": _metric(payload, "top1_error"),
        "top5_error": _metric(payload, "top5_error"),
    }


def _reference_results(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the configured Fall 2009 reference values, if any."""
    references = config.get("reference_results", {})
    if not isinstance(references, Mapping):
        return {}
    fall2009 = references.get("imagenet_fall2009", {})
    if not isinstance(fall2009, Mapping):
        return {}
    return dict(fall2009)


def _resolve_checkpoint(config: Mapping[str, Any]) -> Path | None:
    """Resolve the configured Fall 2009 CNN checkpoint, when present."""
    candidates: list[Any] = [
        config.get("checkpoint"),
        config.get("checkpoint_path"),
    ]
    paths = config.get("paths", {})
    if isinstance(paths, Mapping):
        candidates.extend(
            [
                paths.get("best_checkpoint"),
                paths.get("latest_checkpoint"),
                paths.get("final_checkpoint"),
            ]
        )
    experiment = config.get("experiment", {})
    if isinstance(experiment, Mapping):
        candidates.extend(
            [
                experiment.get("checkpoint"),
                experiment.get("checkpoint_path"),
            ]
        )
    for candidate in candidates:
        if candidate is not None:
            return Path(str(candidate)).expanduser().resolve()
    return None


def _resolve_split(config: Mapping[str, Any]) -> str:
    """Resolve the configured evaluation split for the Fall 2009 table."""
    evaluation = config.get("evaluation", {})
    if isinstance(evaluation, Mapping):
        value = evaluation.get("split")
        if value is not None:
            return str(value)
    experiment = config.get("experiment", {})
    if isinstance(experiment, Mapping):
        value = experiment.get("evaluation_split")
        if value is not None:
            return str(value)
    return "test"


def _write_artifacts(
    output_dir: Path,
    rows: list[dict[str, Any]],
    references: Mapping[str, Any],
) -> dict[str, str]:
    """Write the machine-readable and rendered Fall 2009 table artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "fall2009.json"
    with json_path.open("w", encoding="utf-8") as output_file:
        json.dump(
            {
                "table": "fall2009",
                "dataset": "ImageNet Fall 2009",
                "split": "deterministic_50_50",
                "rows": rows,
                "paper_reference": dict(references),
            },
            output_file,
            indent=2,
            sort_keys=True,
        )
        output_file.write("\n")

    csv_path = output_dir / "fall2009.csv"
    fieldnames = ("model", "top1_error", "top5_error")
    with csv_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "model": row["model"],
                    "top1_error": (
                        "" if row["top1_error"] is None else f"{row['top1_error']:.6f}"
                    ),
                    "top5_error": (
                        "" if row["top5_error"] is None else f"{row['top5_error']:.6f}"
                    ),
                }
            )

    markdown_path = output_dir / "fall2009.md"
    with markdown_path.open("w", encoding="utf-8") as output_file:
        output_file.write(
            "| Model | Dataset | Top-1 error | Top-5 error |\n"
        )
        output_file.write("|---|---|---:|---:|\n")
        for row in rows:
            top1 = (
                "—"
                if row["top1_error"] is None
                else f"{100.0 * row['top1_error']:.1f}%"
            )
            top5 = (
                "—"
                if row["top5_error"] is None
                else f"{100.0 * row['top5_error']:.1f}%"
            )
            dataset = row.get("dataset") or "ImageNet Fall 2009"
            output_file.write(
                f"| {row['model']} | {dataset} | {top1} | {top5} |\n"
            )

    return {
        "table": str(markdown_path),
        "data": str(json_path),
        "csv": str(csv_path),
    }


def generate_fall2009_table(
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    force: bool = False,
    skip_evaluation: bool = False,
) -> dict[str, Any]:
    """Evaluate the configured Fall 2009 methods and render their results.

    Args:
        config: Fully resolved Fall 2009 table experiment configuration.
        output_dir: Directory receiving the table artifacts.
        force: Rerun the configured evaluations even when artifacts exist.
        skip_evaluation: Consume existing evaluation artifacts without running
            any configured evaluation.

    Returns:
        A mapping containing the table rows, the configured paper reference
        values, and the generated artifact paths.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    if not skip_evaluation:
        checkpoint_path = _resolve_checkpoint(config)
        if checkpoint_path is not None:
            evaluate_checkpoint(
                config,
                checkpoint_path,
                split=_resolve_split(config),
            )

        baseline_output = destination / "prior_fall2009"
        baseline_section = config.get("prior_fall2009", config.get("baseline"))
        if isinstance(baseline_section, Mapping) and baseline_section:
            if force or not (baseline_output / "metrics.json").is_file():
                run_prior_fall2009_evaluation(config, baseline_output)

    cnn_metrics = _read_json(_artifact_path(config, "cnn_metrics"))

    prior_input = config.get("inputs", {}).get("prior_fall2009_metrics")
    if prior_input is not None:
        prior_metrics = _read_json(
            Path(str(prior_input)).expanduser().resolve()
        )
    else:
        prior_metrics = _read_json(destination / "prior_fall2009" / "metrics.json")

    rows = [
        _row(CNN_ROW_NAME, cnn_metrics),
        _row(PRIOR_ROW_NAME, prior_metrics),
    ]

    references = _reference_results(config)
    artifacts = _write_artifacts(destination, rows, references)
    return {
        "table": "fall2009",
        "dataset": "ImageNet Fall 2009",
        "rows": rows,
        "paper_reference": references,
        "artifacts": artifacts,
    }


def run_fall2009_table(
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    force: bool = False,
    skip_evaluation: bool = False,
) -> dict[str, Any]:
    """Compatibility entry point for programmatic Fall 2009 table generation."""
    return generate_fall2009_table(
        config,
        output_dir,
        force=force,
        skip_evaluation=skip_evaluation,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for Fall 2009 table generation."""
    parser = argparse.ArgumentParser(
        description="Render the ImageNet Fall 2009 comparison table."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the resolved YAML configuration.",
    )
    parser.add_argument(
        "--exp",
        "--experiment",
        dest="experiment",
        type=str,
        default=None,
        help="Optional experiment identifier resolved from the configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/tables/fall2009"),
        help="Directory receiving the rendered table artifacts.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun configured evaluations even when artifacts already exist.",
    )
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Consume existing evaluation artifacts without re-running them.",
    )
    args = parser.parse_args(argv)

    config = resolve_config(args.config, args.experiment)
    result = generate_fall2009_table(
        config,
        args.output_dir,
        force=args.force,
        skip_evaluation=args.skip_evaluation,
    )
    write_json(result.get("artifacts", {}), args.output_dir / "fall2009_summary.json")
    print(json.dumps(result.get("artifacts", {}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())