## baselines/single_gpu_cnn.py
"""Single-GPU CNN comparison experiment.

This wrapper implements the paper's one-GPU connectivity comparison.  The
comparison uses approximately half as many kernels in every convolutional
layer while retaining the fully connected, optimization, augmentation, and
evaluation settings of the two-GPU experiment.

The exact half-width channel counts are reconstructed from the paper's
description and therefore must be represented explicitly in the resolved
configuration.  This module does not claim that the resulting model is an
exact recovery of the authors' implementation.
"""

from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import time
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

import torch

from data.factory import build_dataloader
from model.factory import build_model
from model.single_gpu import SingleGPUAlexNetCNN
from training.trainer import Trainer
from utils.config import resolve_config
from utils.logging import get_logger, write_json


__all__ = [
    "SingleGPUComparisonConfig",
    "SingleGPUComparisonExperiment",
    "run_experiment",
    "main",
]


_EXPECTED_HALF_WIDTH_CHANNELS: tuple[int, int, int, int, int] = (
    48,
    128,
    192,
    192,
    128,
)

_CONVOLUTION_NAMES: tuple[str, ...] = (
    "conv1",
    "conv2",
    "conv3",
    "conv4",
    "conv5",
)


class SingleGPUComparisonConfig:
    """Materialize the configuration of the single-GPU comparison model.

    The input configuration is deep-copied and is never mutated.  All
    unrelated settings, including fully connected sizes, output size,
    optimizer, augmentation, and evaluation protocol, are preserved.

    Args:
        base_config: Resolved base configuration used by the comparison.

    Raises:
        ValueError: If the GPU mode is not ``single_gpu`` or the required
            half-width convolution counts are absent or inconsistent.
    """

    def __init__(self, base_config: dict[str, Any]) -> None:
        if not isinstance(base_config, Mapping):
            raise TypeError("base_config must be a mapping")

        self._config: dict[str, Any] = copy.deepcopy(dict(base_config))
        model = self._config.get("model")
        if not isinstance(model, Mapping):
            raise ValueError("configuration must contain a model mapping")
        model_config = dict(model)

        gpu_mode = model_config.get("gpu_mode")
        if gpu_mode != "single_gpu":
            raise ValueError(
                "model.gpu_mode must be 'single_gpu' for the single-GPU "
                f"comparison; received {gpu_mode!r}"
            )

        channels = self._read_channel_counts(model_config)
        expected = list(_EXPECTED_HALF_WIDTH_CHANNELS)
        if channels != expected:
            raise ValueError(
                "single-GPU convolution counts must be "
                f"{expected}, received {channels}"
            )

        model_config["gpu_mode"] = "single_gpu"
        model_config["single_gpu"] = {
            **dict(model_config.get("single_gpu", {})),
            "enabled": True,
            "convolution_channels": list(channels),
        }
        self._config["model"] = model_config

        provenance = copy.deepcopy(
            self._config.get("provenance", {})
        )
        if not isinstance(provenance, MutableMapping):
            provenance = {}
        baseline_provenance = copy.deepcopy(
            provenance.get("baseline", {})
        )
        if not isinstance(baseline_provenance, MutableMapping):
            baseline_provenance = {}
        baseline_provenance["single_gpu_cnn"] = {
            "provenance": "reconstructed",
            "status": "historical_approximation",
            "changed_fields": {
                "model.gpu_mode": "single_gpu",
                "model.single_gpu.convolution_channels": list(channels),
            },
            "description": (
                "Single-GPU CNN with reconstructed half-width convolution "
                "counts 48, 128, 192, 192, and 128."
            ),
            "warning": (
                "The paper specifies approximately half as many kernels but "
                "does not publish the exact single-GPU architecture; this "
                "is a reconstructed approximation."
            ),
        }
        provenance["baseline"] = baseline_provenance
        self._config["provenance"] = provenance

    @staticmethod
    def _read_channel_counts(
        model_config: Mapping[str, Any],
    ) -> list[int]:
        """Read and validate the explicit half-width channel counts."""
        candidates: list[Any] = []

        single_gpu = model_config.get("single_gpu")
        if isinstance(single_gpu, Mapping):
            candidates.append(single_gpu.get("convolution_channels"))
            candidates.append(single_gpu.get("channels"))
            candidates.append(single_gpu.get("output_channels"))

        convolution = model_config.get("convolution")
        if isinstance(convolution, Mapping):
            candidates.append(convolution.get("half_width_channels"))
            candidates.append(convolution.get("single_gpu_channels"))

        candidates.append(model_config.get("half_width_convolution_channels"))

        for candidate in candidates:
            if candidate is None:
                continue
            if not isinstance(candidate, Sequence) or isinstance(
                candidate, (str, bytes)
            ):
                raise ValueError(
                    "single-GPU convolution counts must be a sequence of "
                    "five integers"
                )
            counts = list(candidate)
            if len(counts) != len(_CONVOLUTION_NAMES):
                raise ValueError(
                    "single-GPU convolution counts must contain exactly "
                    f"{len(_CONVOLUTION_NAMES)} entries"
                )
            if any(not isinstance(value, int) or isinstance(value, bool) for value in counts):
                raise ValueError(
                    "single-GPU convolution counts must be integers"
                )
            if any(value <= 0 for value in counts):
                raise ValueError(
                    "single-GPU convolution counts must all be positive"
                )
            return counts

        raise ValueError(
            "missing explicit single-GPU convolution counts; configure "
            "model.single_gpu.convolution_channels as "
            "[48, 128, 192, 192, 128]"
        )

    def resolved(self) -> dict[str, Any]:
        """Return a copy of the fully resolved experiment configuration."""
        return copy.deepcopy(self._config)


class SingleGPUComparisonExperiment:
    """Train and evaluate the half-width single-GPU CNN."""

    def __init__(self, config: dict[str, Any], seed: int = 0) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping")
        self._config = copy.deepcopy(dict(config))
        self._seed = int(seed)
        self._logger = get_logger(__name__)

    def _build_loaders(self) -> tuple[Any, Any]:
        """Build the configured training and validation loaders."""
        train_loader = build_dataloader(
            self._config,
            split="train",
        )
        validation_loader = build_dataloader(
            self._config,
            split="validation",
        )
        return train_loader, validation_loader

    def _build_trainer(
        self,
        model: torch.nn.Module,
        train_loader: Any,
        validation_loader: Any,
        output_dir: Path,
    ) -> Trainer:
        """Construct the trainer using its supported public interface."""
        candidate_arguments: tuple[dict[str, Any], ...] = (
            {
                "config": self._config,
                "model": model,
                "train_loader": train_loader,
                "val_loader": validation_loader,
                "validation_loader": validation_loader,
                "output_dir": output_dir,
                "seed": self._seed,
            },
            {
                "config": self._config,
                "model": model,
                "train_loader": train_loader,
                "validation_loader": validation_loader,
                "output_dir": output_dir,
            },
            {
                "model": model,
                "train_loader": train_loader,
                "val_loader": validation_loader,
                "config": self._config,
                "output_dir": output_dir,
            },
        )

        signature = inspect.signature(Trainer)
        for arguments in candidate_arguments:
            try:
                signature.bind(**arguments)
            except TypeError:
                continue
            return Trainer(**arguments)

        raise TypeError(
            "training.trainer.Trainer has no supported constructor interface "
            "for the single-GPU comparison"
        )

    @staticmethod
    def _run_trainer(trainer: Trainer) -> dict[str, Any]:
        """Run training through the trainer's public execution method."""
        for method_name in ("train", "run"):
            method = getattr(trainer, method_name, None)
            if method is None or not callable(method):
                continue
            result = method()
            if result is None:
                return {}
            if isinstance(result, Mapping):
                return dict(result)
            raise TypeError(
                f"Trainer.{method_name}() must return a mapping or None"
            )
        raise TypeError(
            "training.trainer.Trainer exposes neither train() nor run()"
        )

    @staticmethod
    def _layer_parameter_counts(
        model: torch.nn.Module,
    ) -> dict[str, int]:
        """Count trainable parameters for each named model component."""
        counts: dict[str, int] = {}
        modules = model.named_modules()
        for name, module in modules:
            if not name:
                continue
            count = sum(
                parameter.numel()
                for parameter in module.parameters(recurse=False)
                if parameter.requires_grad
            )
            if count:
                counts[name] = count
        return counts

    @staticmethod
    def _metric(result: Mapping[str, Any], *names: str) -> Any:
        """Return the first available metric under the supplied names."""
        for name in names:
            if name in result:
                return result[name]
            evaluation = result.get("evaluation")
            if isinstance(evaluation, Mapping) and name in evaluation:
                return evaluation[name]
        return None

    @staticmethod
    def _write_curves(
        curves: Any,
        output_dir: Path,
    ) -> Path:
        """Write trainer curves to ``curves.csv`` when curve data exist."""
        path = output_dir / "curves.csv"
        records: list[Mapping[str, Any]] = []

        if isinstance(curves, Sequence) and not isinstance(curves, (str, bytes)):
            for record in curves:
                if isinstance(record, Mapping):
                    records.append(record)

        if not records:
            path.write_text("epoch,metric,value\n", encoding="utf-8")
            return path

        fieldnames: list[str] = []
        for record in records:
            for key in record:
                if key not in fieldnames:
                    fieldnames.append(str(key))
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        return path

    def run(self) -> dict[str, Any]:
        """Run the comparison and write all required result artifacts."""
        output_dir = Path(
            self._config.get(
                "output_dir",
                self._config.get("experiment", {}).get(
                    "output_dir",
                    "results/baselines/single_gpu_cnn",
                ),
            )
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        write_json(output_dir / "config_resolved.yaml", self._config)
        write_json(
            output_dir / "provenance.json",
            {
                "experiment": "single_gpu_cnn",
                "baseline": "single_gpu_cnn",
                "provenance": "reconstructed",
                "status": "historical_approximation",
                "paper_reference": {
                    "comparison": (
                        "The two-GPU network improves top-1 error by 1.7 "
                        "percentage points and top-5 error by 1.2 percentage "
                        "points relative to the half-width single-GPU model."
                    )
                },
                "warning": (
                    "The paper specifies approximately half as many "
                    "convolutional kernels but does not publish the exact "
                    "single-GPU channel geometry or all implementation "
                    "details. The configured counts are reconstructed."
                ),
                "seed": self._seed,
            },
        )

        started_at = time.perf_counter()
        train_loader, validation_loader = self._build_loaders()
        model = build_model(self._config)
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model.factory.build_model must return a torch.nn.Module")
        if not isinstance(model, SingleGPUAlexNetCNN) and not (
            self._config.get("model", {}).get("gpu_mode") == "single_gpu"
        ):
            raise TypeError(
                "model.factory.build_model did not build a single-GPU model"
            )

        trainer = self._build_trainer(
            model,
            train_loader,
            validation_loader,
            output_dir,
        )
        training_result = self._run_trainer(trainer)
        elapsed_seconds = time.perf_counter() - started_at

        layer_counts = self._layer_parameter_counts(model)
        total_parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        curves = training_result.get(
            "curves",
            training_result.get("curve", []),
        )
        curves_path = self._write_curves(curves, output_dir)

        metrics: dict[str, Any] = {
            "experiment": "single_gpu_cnn",
            "baseline": "single_gpu_cnn",
            "provenance": "reconstructed",
            "status": "historical_approximation",
            "dataset": copy.deepcopy(self._config.get("dataset", {})),
            "model": {
                "gpu_mode": "single_gpu",
                "convolution_channels": list(
                    _EXPECTED_HALF_WIDTH_CHANNELS
                ),
                "total_parameters": total_parameters,
                "per_layer_parameters": layer_counts,
            },
            "evaluation": {
                "top1_error": self._metric(
                    training_result,
                    "top1_error",
                ),
                "top5_error": self._metric(
                    training_result,
                    "top5_error",
                ),
                "loss": self._metric(
                    training_result,
                    "loss",
                    "mean_loss",
                ),
            },
            "paper_reference": {
                "top1_error": None,
                "top5_error": None,
                "comparison": {
                    "two_gpu_top1_improvement": 0.017,
                    "two_gpu_top5_improvement": 0.012,
                },
            },
            "artifacts": {
                "resolved_config": str(output_dir / "config_resolved.yaml"),
                "curves": str(curves_path),
                "provenance": str(output_dir / "provenance.json"),
            },
            "runtime_seconds": elapsed_seconds,
        }
        if training_result:
            metrics["training"] = copy.deepcopy(dict(training_result))

        write_json(output_dir / "metrics.json", metrics)
        write_json(
            output_dir / "runtime.json",
            {
                "wall_clock_seconds": elapsed_seconds,
                "seed": self._seed,
            },
        )
        self._logger.info(
            "Single-GPU comparison completed in %.2f seconds", elapsed_seconds
        )
        return metrics


def run_experiment(config_path: str, output_dir: str) -> dict[str, Any]:
    """Resolve the configuration and run the single-GPU comparison."""
    resolved = resolve_config(config_path)
    resolved["output_dir"] = str(output_dir)
    comparison_config = SingleGPUComparisonConfig(resolved).resolved()
    seed = comparison_config.get("seed", 0)
    if isinstance(seed, Mapping):
        seed = seed.get("value", 0)
    experiment = SingleGPUComparisonExperiment(
        comparison_config,
        seed=int(seed),
    )
    return experiment.run()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the single-GPU CNN comparison from the command line."""
    parser = argparse.ArgumentParser(
        description="Train the half-width single-GPU CNN comparison."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the resolved experiment configuration.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Directory in which experiment artifacts are written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic experiment seed.",
    )
    args = parser.parse_args(argv)

    resolved = resolve_config(args.config)
    resolved["output_dir"] = str(args.output)
    resolved["seed"] = args.seed
    comparison_config = SingleGPUComparisonConfig(resolved).resolved()
    metrics = SingleGPUComparisonExperiment(
        comparison_config,
        seed=args.seed,
    ).run()
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())