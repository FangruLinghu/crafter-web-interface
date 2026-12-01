## baselines/logistic_sigmoid.py
"""Logistic-sigmoid activation baseline for the CIFAR-10 experiment.

This module implements the optional diagnostic in which every weighted layer of
the configured four-layer CIFAR convolutional network uses

.. math::

    f(x) = \frac{1}{1 + e^{-x}}.

The paper does not report a separate quantitative sigmoid experiment.  Results
produced by this module are therefore labelled as a conceptual baseline rather
than as a paper reproduction.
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
from torch import Tensor, nn

from model import activations
from model.factory import build_model
from training.trainer import Trainer
from utils.config import resolve_config
from utils.logging import get_logger


__all__ = [
    "LogisticSigmoidCNN",
    "LogisticSigmoidExperiment",
    "make_sigmoid_config",
    "run_experiment",
    "main",
]


_ACTIVATION_NAME = "logistic_sigmoid"
_TARGET_TRAINING_ERROR = 0.25


def _activation_name(config: Mapping[str, Any]) -> str | None:
    """Return the activation name from the canonical or legacy schema."""
    model_config = config.get("model", {})
    if not isinstance(model_config, Mapping):
        raise ValueError("Configuration field 'model' must be a mapping.")

    activation = model_config.get("activation")
    if isinstance(activation, Mapping):
        activation = activation.get("name")
    if activation is None:
        return None
    return str(activation).strip().lower()


def _require_sigmoid(config: Mapping[str, Any]) -> None:
    """Validate that a configuration selects logistic sigmoid."""
    selected = _activation_name(config)
    if selected != _ACTIVATION_NAME:
        raise ValueError(
            "LogisticSigmoidCNN requires model.activation="
            f"'{_ACTIVATION_NAME}', but received {selected!r}."
        )


def _extract_logits(output: Tensor | Mapping[str, Tensor]) -> Tensor:
    """Extract logits from the repository's model output contract."""
    if isinstance(output, Tensor):
        return output
    if isinstance(output, Mapping):
        logits = output.get("logits")
        if isinstance(logits, Tensor):
            return logits
    raise TypeError(
        "Model output must be a logits tensor or a mapping containing a "
        "'logits' tensor."
    )


class LogisticSigmoidCNN(nn.Module):
    """Configured four-layer CIFAR CNN with logistic-sigmoid activations.

    The architecture is built by :func:`model.factory.build_model`; this class
    does not introduce an unreported convolution, pooling, normalization, or
    regularization setting.  The resolved configuration must already contain
    the complete four-layer architecture and must select
    ``model.activation = "logistic_sigmoid"``.
    """

    def __init__(self, config: dict, num_classes: int = 10) -> None:
        super().__init__()
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping.")
        _require_sigmoid(config)

        self.config = copy.deepcopy(dict(config))
        self.num_classes = int(num_classes)
        self.model = self._build_architecture(self.config, self.num_classes)

    @staticmethod
    def _build_architecture(
        config: dict, num_classes: int
    ) -> nn.Module:
        """Build the architecture through the shared model factory."""
        try:
            model = build_model(config)
        except TypeError:
            model = build_model(config, num_classes=num_classes)
        if not isinstance(model, nn.Module):
            raise TypeError("model.factory.build_model must return nn.Module.")
        return model

    def forward(self, x: Tensor) -> Tensor:
        """Run the network and return class logits.

        Args:
            x: Input batch with shape ``[B, 3, 32, 32]``.

        Returns:
            Logits with shape ``[B, num_classes]``.
        """
        logits = _extract_logits(self.model(x))
        if logits.ndim != 2:
            raise ValueError(
                "LogisticSigmoidCNN expected rank-2 logits, but received "
                f"shape {tuple(logits.shape)}."
            )
        if logits.shape[1] != self.num_classes:
            raise ValueError(
                "The configured model produced "
                f"{logits.shape[1]} logits, but num_classes={self.num_classes}."
            )
        return logits


class LogisticSigmoidExperiment:
    """Train and evaluate the optional logistic-sigmoid diagnostic."""

    def __init__(self, config: dict, seed: int = 0) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping.")
        self.config = copy.deepcopy(dict(config))
        self.seed = int(seed)
        _require_sigmoid(self.config)

    @staticmethod
    def _build_trainer(
        config: dict,
        model: nn.Module,
        train_loader: Any,
        validation_loader: Any,
        output_dir: Path,
        logger: Any,
    ) -> Trainer:
        """Construct the shared trainer across supported argument layouts."""
        candidates: list[dict[str, Any]] = [
            {
                "config": config,
                "model": model,
                "train_loader": train_loader,
                "val_loader": validation_loader,
                "validation_loader": validation_loader,
                "output_dir": output_dir,
                "logger": logger,
            },
            {
                "config": config,
                "model": model,
                "train_loader": train_loader,
                "validation_loader": validation_loader,
                "output_dir": output_dir,
                "logger": logger,
            },
            {
                "model": model,
                "train_loader": train_loader,
                "validation_loader": validation_loader,
                "config": config,
                "output_dir": output_dir,
                "logger": logger,
            },
        ]

        errors: list[str] = []
        for candidate in candidates:
            try:
                signature = inspect.signature(Trainer)
                parameters = signature.parameters
                accepts_kwargs = any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in parameters.values()
                )
                if accepts_kwargs:
                    return Trainer(**candidate)
                arguments = {
                    name: value
                    for name, value in candidate.items()
                    if name in parameters
                }
                required = [
                    parameter
                    for parameter in parameters.values()
                    if parameter.default is inspect.Parameter.empty
                    and parameter.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
                missing = [
                    parameter.name
                    for parameter in required
                    if parameter.name not in arguments
                ]
                if missing:
                    errors.append(
                        "missing required trainer arguments: "
                        + ", ".join(missing)
                    )
                    continue
                return Trainer(**arguments)
            except (TypeError, ValueError) as error:
                errors.append(str(error))

        raise TypeError(
            "Could not construct training.trainer.Trainer. Attempts: "
            + " | ".join(errors)
        )

    @staticmethod
    def _run_trainer(trainer: Trainer) -> Any:
        """Run the trainer using its public execution method when present."""
        if hasattr(trainer, "run"):
            return trainer.run()
        if hasattr(trainer, "train"):
            return trainer.train()
        raise TypeError(
            "training.trainer.Trainer must provide a public run() or train() "
            "method."
        )

    @staticmethod
    def _extract_history(result: Any, trainer: Trainer) -> list[dict[str, Any]]:
        """Extract an iteration-level training history from trainer outputs."""
        history: Any = None
        if isinstance(result, Mapping):
            for key in ("history", "curves", "training_history"):
                if key in result:
                    history = result[key]
                    break
        if history is None:
            for name in ("history", "curves", "training_history"):
                if hasattr(trainer, name):
                    history = getattr(trainer, name)
                    break
        if history is None:
            return []
        if not isinstance(history, Sequence) or isinstance(history, (str, bytes)):
            return []
        return [dict(row) for row in history if isinstance(row, Mapping)]

    @staticmethod
    def _iterations_to_target(history: Sequence[Mapping[str, Any]]) -> int | None:
        """Return the first iteration whose training error is at most 25%."""
        for row in history:
            iteration = row.get("iteration")
            error = row.get("train_error", row.get("training_error"))
            if iteration is None or error is None:
                continue
            if float(error) <= _TARGET_TRAINING_ERROR:
                return int(iteration)
        return None

    @staticmethod
    def _write_curves(
        output_path: Path, history: Sequence[Mapping[str, Any]]
    ) -> None:
        """Write iteration-level metrics to a CSV file."""
        if not history:
            output_path.write_text("", encoding="utf-8")
            return
        fieldnames: list[str] = []
        for row in history:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(str(key))
        with output_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in history:
                writer.writerow(row)

    @staticmethod
    def _metric_value(metrics: Mapping[str, Any], *names: str) -> float | None:
        """Read the first available metric under one of several names."""
        for name in names:
            if name in metrics and metrics[name] is not None:
                return float(metrics[name])
        return None

    def run(self) -> dict:
        """Execute the sigmoid experiment and write all required artifacts."""
        from data.factory import build_dataloader

        output_dir = Path(self.config.get("output_dir", "results/logistic_sigmoid"))
        output_dir.mkdir(parents=True, exist_ok=True)
        logger = get_logger("baselines.logistic_sigmoid")

        resolved_config = copy.deepcopy(self.config)
        resolved_config["seed"] = self.seed
        resolved_config.setdefault("provenance", {})
        if isinstance(resolved_config["provenance"], MutableMapping):
            resolved_config["provenance"].update(
                {
                    "activation": "paper",
                    "experiment": "reconstructed",
                    "paper_quantitative_result": False,
                }
            )

        model = LogisticSigmoidCNN(
            resolved_config,
            num_classes=int(resolved_config.get("num_classes", 10)),
        )
        train_loader = build_dataloader(resolved_config, split="train")
        validation_loader = build_dataloader(
            resolved_config, split="validation"
        )
        trainer = self._build_trainer(
            resolved_config,
            model,
            train_loader,
            validation_loader,
            output_dir,
            logger,
        )

        start_time = time.perf_counter()
        result = self._run_trainer(trainer)
        runtime_seconds = time.perf_counter() - start_time

        history = self._extract_history(result, trainer)
        iterations_to_target = self._iterations_to_target(history)
        metrics: Mapping[str, Any]
        if isinstance(result, Mapping):
            candidate = result.get("metrics", result)
            metrics = candidate if isinstance(candidate, Mapping) else {}
        else:
            metrics = {}

        top1_error = self._metric_value(
            metrics, "top1_error", "test_top1_error", "validation_top1_error"
        )
        top5_error = self._metric_value(
            metrics, "top5_error", "test_top5_error", "validation_top5_error"
        )
        loss = self._metric_value(metrics, "loss", "mean_loss", "test_loss")

        checkpoint_path = output_dir / "checkpoint_final.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": resolved_config,
                "seed": self.seed,
                "epoch": metrics.get("epoch"),
                "metrics": dict(metrics),
            },
            checkpoint_path,
        )

        best_checkpoint_path = output_dir / "checkpoint_best.pt"
        if Path(checkpoint_path).exists():
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": resolved_config,
                    "seed": self.seed,
                    "metrics": dict(metrics),
                },
                best_checkpoint_path,
            )

        curves_path = output_dir / "curves.csv"
        self._write_curves(curves_path, history)

        runtime = {
            "runtime_seconds": runtime_seconds,
            "train_examples": len(train_loader.dataset)
            if hasattr(train_loader, "dataset")
            else None,
            "validation_examples": len(validation_loader.dataset)
            if hasattr(validation_loader, "dataset")
            else None,
        }
        (output_dir / "runtime.json").write_text(
            json.dumps(runtime, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        provenance = {
            "provenance": "reconstructed",
            "activation": "paper",
            "paper_quantitative_result": False,
            "description": (
                "Optional conceptual logistic-sigmoid comparison; the paper "
                "does not report a separate quantitative sigmoid experiment."
            ),
            "architecture_source": "resolved configuration",
        }
        (output_dir / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        metrics_result = {
            "experiment": "logistic_sigmoid_cifar10",
            "baseline": "logistic_sigmoid",
            "provenance": "reconstructed",
            "dataset": {
                "name": resolved_config.get("dataset", {}).get("name", "cifar10"),
                "classes": int(resolved_config.get("num_classes", 10)),
            },
            "model": {
                "activation": _ACTIVATION_NAME,
                "num_classes": int(resolved_config.get("num_classes", 10)),
                "parameter_count": sum(
                    parameter.numel() for parameter in model.parameters()
                ),
            },
            "evaluation": {
                "top1_error": top1_error,
                "top5_error": top5_error,
                "loss": loss,
            },
            "paper_reference": {
                "top1_error": None,
                "top5_error": None,
            },
            "diagnostic": {
                "target_training_error": _TARGET_TRAINING_ERROR,
                "iterations_to_target": iterations_to_target,
                "quantitative_paper_result": False,
            },
            "artifacts": {
                "resolved_config": str(output_dir / "config_resolved.yaml"),
                "metrics": str(output_dir / "metrics.json"),
                "curves": str(curves_path),
                "checkpoint_best": str(best_checkpoint_path),
                "checkpoint_final": str(checkpoint_path),
                "runtime": str(output_dir / "runtime.json"),
                "provenance": str(output_dir / "provenance.json"),
            },
        }
        (output_dir / "metrics.json").write_text(
            json.dumps(metrics_result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        try:
            import yaml

            (output_dir / "config_resolved.yaml").write_text(
                yaml.safe_dump(resolved_config, sort_keys=False),
                encoding="utf-8",
            )
        except ImportError:
            (output_dir / "config_resolved.yaml").write_text(
                json.dumps(resolved_config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        return metrics_result


def make_sigmoid_config(base_config: dict) -> dict:
    """Return a copy of ``base_config`` configured for logistic sigmoid.

    The input configuration is never mutated.  Activation provenance is marked
    as ``paper`` because the nonlinearities equation is explicitly stated in
    the paper; the experiment itself remains a reconstructed diagnostic because
    the four-layer architecture and learning-rate search are not fully
    specified by the paper.
    """
    if not isinstance(base_config, Mapping):
        raise TypeError("base_config must be a mapping.")
    config = copy.deepcopy(dict(base_config))
    model_config = config.get("model")
    if model_config is None:
        model_config = {}
    if not isinstance(model_config, Mapping):
        raise ValueError("Configuration field 'model' must be a mapping.")
    model_config = copy.deepcopy(dict(model_config))
    model_config["activation"] = _ACTIVATION_NAME
    config["model"] = model_config

    provenance = config.get("provenance")
    if provenance is None:
        provenance = {}
    if not isinstance(provenance, Mapping):
        raise ValueError("Configuration field 'provenance' must be a mapping.")
    provenance = copy.deepcopy(dict(provenance))
    provenance["activation"] = "paper"
    provenance["experiment"] = "reconstructed"
    provenance["paper_quantitative_result"] = False
    config["provenance"] = provenance
    return config


def run_experiment(config_path: str, output_dir: str) -> dict:
    """Run the logistic-sigmoid experiment from a resolved configuration."""
    resolved = resolve_config(str(config_path))
    config = make_sigmoid_config(resolved)
    config["output_dir"] = str(output_dir)
    seed = int(config.get("seed", 0))
    return LogisticSigmoidExperiment(config, seed=seed).run()


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for the logistic-sigmoid diagnostic."""
    parser = argparse.ArgumentParser(
        description="Run the optional logistic-sigmoid CIFAR-10 baseline."
    )
    parser.add_argument("--config", required=True, help="Resolved YAML configuration.")
    parser.add_argument(
        "--output",
        default="results/logistic_sigmoid",
        help="Directory in which experiment artifacts are written.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args(argv)

    resolved = resolve_config(args.config)
    config = make_sigmoid_config(resolved)
    config["output_dir"] = args.output
    config["seed"] = args.seed
    LogisticSigmoidExperiment(config, seed=args.seed).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())