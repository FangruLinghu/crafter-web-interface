## figures/figure1.py
"""Orchestrate generation of the ReLU-versus-tanh CIFAR-10 learning curves."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from utils.config import resolve_config
from utils.logging import write_json


__all__ = ["generate_figure1", "run_figure1", "main"]


def _read_curve(path: Path) -> list[dict[str, float]]:
    """Read one configured training curve and normalize its numeric fields."""
    if not path.is_file():
        raise FileNotFoundError(f"Required Figure 1 curve artifact does not exist: {path}")

    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8", newline="") as input_file:
        for raw_row in csv.DictReader(input_file):
            row: dict[str, float] = {}
            for key, value in raw_row.items():
                if value in (None, ""):
                    continue
                try:
                    row[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue
            rows.append(row)

    if not rows:
        raise ValueError(f"Figure 1 curve artifact is empty: {path}")
    return rows


def _curve_value(
    rows: Sequence[Mapping[str, float]],
    candidates: Sequence[str],
) -> tuple[list[float], list[float]]:
    """Extract an iteration/error pair using the configured column spellings."""
    iteration_key = next(
        (key for key in candidates if key in rows[0]),
        None,
    )
    error_key = next(
        (
            key
            for key in (
                "train_error",
                "training_error",
                "training_top1_error",
                "top1_error",
            )
            if key in rows[0]
        ),
        None,
    )
    if iteration_key is None or error_key is None:
        raise ValueError(
            "Figure 1 curves must contain an iteration column and a training-error "
            "column."
        )

    iterations = [float(row[iteration_key]) for row in rows]
    errors = [float(row[error_key]) for row in rows]
    return iterations, errors


def _configured_curve_path(config: Mapping[str, Any], name: str) -> Path:
    """Resolve one configured ReLU or tanh curve artifact."""
    inputs = config.get("inputs", {})
    if not isinstance(inputs, Mapping):
        raise TypeError("Figure 1 configuration must contain an inputs mapping.")

    value = inputs.get(name)
    if value is None:
        experiment = config.get("experiment", {})
        if isinstance(experiment, Mapping):
            value = experiment.get(name)
    if value is None:
        raise ValueError(f"Figure 1 requires the configured '{name}' input.")

    path = Path(str(value)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Required Figure 1 curve artifact does not exist: {path}")
    return path


def generate_figure1(
    config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Render Figure 1 from the configured ReLU and tanh training curves."""
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    relu_path = _configured_curve_path(config, "relu_curves")
    tanh_path = _configured_curve_path(config, "tanh_curves")
    relu_rows = _read_curve(relu_path)
    tanh_rows = _read_curve(tanh_path)

    relu_iterations, relu_errors = _curve_value(
        relu_rows,
        ("iteration", "iterations", "step", "global_step"),
    )
    tanh_iterations, tanh_errors = _curve_value(
        tanh_rows,
        ("iteration", "iterations", "step", "global_step"),
    )

    target_error = 0.25
    training = config.get("training", {})
    if isinstance(training, Mapping):
        configured_target = training.get("target_training_error")
        if configured_target is not None:
            target_error = float(configured_target)
    else:
        experiment = config.get("experiment", {})
        if isinstance(experiment, Mapping):
            configured_target = experiment.get("target_training_error")
            if configured_target is not None:
                target_error = float(configured_target)

    figure, axis = plt.subplots(figsize=(8.0, 5.0))
    axis.plot(relu_iterations, relu_errors, color="#1f77b4", linewidth=2.0, label="ReLU")
    axis.plot(
        tanh_iterations,
        tanh_errors,
        color="#d62728",
        linewidth=2.0,
        linestyle="--",
        label="tanh",
    )
    axis.axhline(
        target_error,
        color="#333333",
        linewidth=1.2,
        linestyle=":",
        label=f"{100.0 * target_error:.0f}% training error",
    )
    axis.set_xlabel("Training iterations")
    axis.set_ylabel("Training error")
    axis.set_title("Figure 1: ReLU versus tanh learning speed on CIFAR-10")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()

    png_path = destination / "figure1.png"
    pdf_path = destination / "figure1.pdf"
    figure.savefig(png_path, dpi=300)
    figure.savefig(pdf_path)
    plt.close(figure)

    summary: dict[str, Any] = {
        "figure": "figure1",
        "target_training_error": target_error,
        "relu_curve": str(relu_path),
        "tanh_curve": str(tanh_path),
        "artifacts": {
            "png": str(png_path),
            "pdf": str(pdf_path),
        },
    }
    summary_path = destination / "figure1.json"
    write_json(summary, summary_path)
    summary["artifacts"]["summary"] = str(summary_path)
    return summary


def run_figure1(
    config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Compatibility entry point for programmatic Figure 1 generation."""
    return generate_figure1(config, output_dir)


def main(argv: Sequence[str] | None = None) -> int:
    """Run Figure 1 generation from the command line."""
    parser = argparse.ArgumentParser(
        description="Render the ReLU-versus-tanh CIFAR-10 learning curves."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the resolved YAML configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/figures/figure1"),
        help="Directory receiving the rendered figure artifacts.",
    )
    args = parser.parse_args(argv)

    config = resolve_config(args.config)
    result = generate_figure1(config, args.output_dir)
    print(json.dumps(result.get("artifacts", {}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())