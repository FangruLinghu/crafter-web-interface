## baselines/no_dropout.py
"""Configuration and experiment wrapper for the no-dropout CNN ablation."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import yaml

from data import factory as data_factory
from model import factory as model_factory
from model.dropout import NoDropout
from training import trainer as trainer_module
from utils import config as config_module
from utils import logging as logging_module


_PROVENANCE = "reconstructed"


class NoDropoutConfig:
    """Materialize the configuration for a CNN trained without dropout.

    The base configuration is deep-copied so that constructing this wrapper
    cannot mutate the resolved configuration supplied by the caller. Only the
    fully connected dropout probability is changed. The resulting model uses
    ``model.dropout.NoDropout`` and therefore performs neither training-time
    masking nor the paper's 0.5 inference-time scaling.

    Args:
        base_config: Fully resolved configuration for the standard CNN.

    Raises:
        TypeError: If ``base_config`` is not a mapping.
        ValueError: If the configuration does not contain a ``model`` mapping
            or a ``model.dropout`` mapping.
    """

    def __init__(self, base_config: dict[str, Any]) -> None:
        if not isinstance(base_config, Mapping):
            raise TypeError(
                "base_config must be a mapping containing a resolved "
                "experiment configuration."
            )

        self._resolved = copy.deepcopy(dict(base_config))
        model_config = self._resolved.get("model")
        if not isinstance(model_config, Mapping):
            raise ValueError(
                "NoDropoutConfig requires a 'model' mapping in the base "
                "configuration."
            )

        dropout_config = model_config.get("dropout")
        if not isinstance(dropout_config, Mapping):
            raise ValueError(
                "NoDropoutConfig requires a 'model.dropout' mapping in the "
                "base configuration."
            )

        resolved_dropout = copy.deepcopy(dict(dropout_config))
        resolved_dropout["probability"] = 0.0
        resolved_dropout["inference_scale"] = 1.0
        resolved_dropout["layers"] = ["fc1", "fc2"]
        resolved_dropout["implementation"] = "none"
        resolved_dropout["provenance"] = _PROVENANCE
        self._resolved["model"] = copy.deepcopy(dict(model_config))
        self._resolved["model"]["dropout"] = resolved_dropout

        provenance = self._resolved.get("provenance")
        if not isinstance(provenance, Mapping):
            provenance = {}
        else:
            provenance = copy.deepcopy(dict(provenance))
        provenance["dropout_ablation"] = {
            "changed_fields": {
                "model.dropout.probability": 0.0,
                "model.dropout.inference_scale": 1.0,
                "model.dropout.layers": ["fc1", "fc2"],
                "model.dropout.implementation": "none",
            },
            "provenance": _PROVENANCE,
            "description": (
                "Dropout is removed from FC1 and FC2; no test-time dropout "
                "scaling is retained."
            ),
        }
        self._resolved["provenance"] = provenance

    def resolved(self) -> dict[str, Any]:
        """Return a defensive copy of the resolved no-dropout configuration."""
        return copy.deepcopy(self._resolved)


class NoDropoutExperiment:
    """Train and evaluate the no-dropout CNN ablation from scratch.

    Args:
        config: Resolved experiment configuration. It must contain the
            standard dataset, model, optimizer, training, and evaluation
            settings used by the shared project factories.
        seed: Deterministic random seed supplied to the training pipeline.
    """

    def __init__(self, config: dict[str, Any], seed: int = 0) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping.")
        self.config = copy.deepcopy(dict(config))
        self.seed = int(seed)
        self.config["seed"] = self.seed

    def run(self) -> dict[str, Any]:
        """Execute the experiment and write its reproducibility artifacts.

        Returns:
            A result dictionary containing experiment metadata, measured
            evaluation metrics, runtime, convergence information, and artifact
            paths.
        """
        output_dir = self._resolve_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)

        started_at = time.perf_counter()
        train_loader = data_factory.build_dataloader(
            self.config,
            split="train",
        )
        validation_loader = data_factory.build_dataloader(
            self.config,
            split="validation",
        )
        test_loader = data_factory.build_dataloader(
            self.config,
            split="test",
        )

        model = model_factory.build_model(self.config)
        trainer = self._build_trainer(
            config=self.config,
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            output_dir=output_dir,
        )

        train_result = self._invoke_trainer(
            trainer,
            "train",
            train_loader=train_loader,
            validation_loader=validation_loader,
        )
        evaluation = self._evaluate(trainer, test_loader)
        runtime_seconds = time.perf_counter() - started_at

        metrics = self._build_metrics(
            train_result=train_result,
            evaluation=evaluation,
            runtime_seconds=runtime_seconds,
        )
        artifacts = self._write_artifacts(
            output_dir=output_dir,
            metrics=metrics,
            train_result=train_result,
        )

        metrics["artifacts"] = artifacts
        _write_json(output_dir / "metrics.json", metrics)
        return metrics

    def _resolve_output_dir(self) -> Path:
        """Resolve the output directory without introducing a new default."""
        output = self.config.get("output_dir")
        if output is None:
            experiment = self.config.get("experiment")
            if isinstance(experiment, Mapping):
                output = experiment.get("output_dir")
        if output is None:
            raise ValueError(
                "The no-dropout experiment requires 'output_dir' or "
                "'experiment.output_dir' in the resolved configuration."
            )
        return Path(str(output)).expanduser()

    def _build_trainer(
        self,
        *,
        config: dict[str, Any],
        model: torch.nn.Module,
        train_loader: Any,
        validation_loader: Any,
        output_dir: Path,
    ) -> Any:
        """Construct the shared trainer using its supported public signature."""
        trainer_class = trainer_module.Trainer
        parameters = inspect.signature(trainer_class).parameters
        candidates: dict[str, Any] = {
            "config": config,
            "model": model,
            "train_loader": train_loader,
            "validation_loader": validation_loader,
            "val_loader": validation_loader,
            "output_dir": output_dir,
            "seed": self.seed,
        }
        kwargs = {
            name: candidates[name]
            for name in parameters
            if name in candidates
        }
        required = [
            name
            for name, parameter in parameters.items()
            if parameter.default is inspect.Parameter.empty
            and parameter.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            and name not in kwargs
        ]
        if required:
            raise TypeError(
                "Cannot construct Trainer because required parameters are not "
                f"provided by the shared project interface: {required}."
            )
        return trainer_class(**kwargs)

    def _invoke_trainer(
        self,
        trainer: Any,
        method_name: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Invoke a trainer method while adapting to its public signature."""
        method = getattr(trainer, method_name, None)
        if method is None:
            raise AttributeError(
                f"Trainer does not provide the required '{method_name}' method."
            )
        parameters = inspect.signature(method).parameters
        accepted = {
            name: value
            for name, value in kwargs.items()
            if name in parameters
            and parameters[name].kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        result = method(**accepted)
        return _as_metric_dict(result)

    def _evaluate(self, trainer: Any, test_loader: Any) -> dict[str, Any]:
        """Evaluate the trained model, preferring the shared evaluator API."""
        evaluator = getattr(trainer, "evaluate", None)
        if evaluator is not None:
            parameters = inspect.signature(evaluator).parameters
            if "loader" in parameters:
                result = evaluator(test_loader)
            elif "data_loader" in parameters:
                result = evaluator(test_loader)
            else:
                result = evaluator()
            return _as_metric_dict(result)

        evaluator_class = getattr(trainer_module, "Evaluator", None)
        if evaluator_class is not None:
            parameters = inspect.signature(evaluator_class).parameters
            candidates = {
                "config": self.config,
                "model": getattr(trainer, "model", None),
                "loader": test_loader,
                "data_loader": test_loader,
                "split": "test",
            }
            kwargs = {
                name: candidates[name]
                for name in parameters
                if name in candidates
            }
            instance = evaluator_class(**kwargs)
            return _as_metric_dict(instance.evaluate(test_loader))

        raise AttributeError(
            "No supported evaluation interface was found on Trainer or in "
            "training.trainer."
        )

    def _build_metrics(
        self,
        *,
        train_result: Mapping[str, Any],
        evaluation: Mapping[str, Any],
        runtime_seconds: float,
    ) -> dict[str, Any]:
        """Build the shared baseline result schema."""
        top1_error = _optional_float(evaluation.get("top1_error"))
        top5_error = _optional_float(evaluation.get("top5_error"))
        train_error = _optional_float(
            train_result.get("train_error", train_result.get("training_error"))
        )
        validation_error = _optional_float(
            train_result.get(
                "validation_error",
                train_result.get("val_error", train_result.get("best_validation_error")),
            )
        )
        generalization_gap = None
        if train_error is not None and validation_error is not None:
            generalization_gap = validation_error - train_error

        return {
            "experiment": str(
                self.config.get("experiment", {}).get("name", "no_dropout")
                if isinstance(self.config.get("experiment"), Mapping)
                else "no_dropout"
            ),
            "baseline": "no_dropout",
            "provenance": _PROVENANCE,
            "dataset": {
                "name": self.config.get("dataset", {}).get("name")
                if isinstance(self.config.get("dataset"), Mapping)
                else self.config.get("dataset"),
                "split": "train/validation/test",
            },
            "model": {
                "variant": self.config.get("model", {}).get("variant")
                if isinstance(self.config.get("model"), Mapping)
                else None,
                "dropout_probability": 0.0,
                "dropout_layers": ["fc1", "fc2"],
                "test_time_dropout_scaling": False,
                "parameter_count": _optional_int(
                    train_result.get("parameter_count")
                ),
            },
            "evaluation": {
                "top1_error": top1_error,
                "top5_error": top5_error,
                "loss": _optional_float(
                    evaluation.get("mean_loss", evaluation.get("loss"))
                ),
                "train_error": train_error,
                "validation_error": validation_error,
                "generalization_gap": generalization_gap,
                "convergence_iteration": _optional_int(
                    train_result.get(
                        "convergence_iteration",
                        train_result.get("best_iteration"),
                    )
                ),
            },
            "paper_reference": {
                "top1_error": None,
                "top5_error": None,
            },
            "runtime_seconds": runtime_seconds,
            "seed": self.seed,
            "artifacts": {},
        }

    def _write_artifacts(
        self,
        *,
        output_dir: Path,
        metrics: Mapping[str, Any],
        train_result: Mapping[str, Any],
    ) -> dict[str, str]:
        """Write configuration, curves, provenance, runtime, and checkpoints."""
        config_path = output_dir / "config_resolved.yaml"
        with config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.config, handle, sort_keys=False)

        curves = train_result.get("curves")
        curves_path = output_dir / "curves.csv"
        if isinstance(curves, Sequence) and not isinstance(curves, (str, bytes)):
            import csv

            fieldnames: list[str] = []
            for row in curves:
                if isinstance(row, Mapping):
                    for key in row:
                        if key not in fieldnames:
                            fieldnames.append(str(key))
            with curves_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for row in curves:
                    if isinstance(row, Mapping):
                        writer.writerow(row)

        provenance_path = output_dir / "provenance.json"
        _write_json(
            provenance_path,
            {
                "provenance": _PROVENANCE,
                "baseline": "no_dropout",
                "changed_fields": {
                    "model.dropout.probability": 0.0,
                    "model.dropout.inference_scale": 1.0,
                    "model.dropout.layers": ["fc1", "fc2"],
                },
                "warning": (
                    "This ablation is reconstructed from the paper description; "
                    "the dropout removal itself is explicitly controlled."
                ),
            },
        )

        runtime_path = output_dir / "runtime.json"
        _write_json(
            runtime_path,
            {
                "runtime_seconds": metrics["runtime_seconds"],
                "seed": self.seed,
            },
        )

        artifacts = {
            "resolved_config": str(config_path),
            "metrics": str(output_dir / "metrics.json"),
            "runtime": str(runtime_path),
            "provenance": str(provenance_path),
        }
        if curves_path.exists():
            artifacts["curves"] = str(curves_path)

        for source_name, destination_name in (
            ("checkpoint_best_path", "checkpoint_best.pt"),
            ("checkpoint_final_path", "checkpoint_final.pt"),
        ):
            source = train_result.get(source_name)
            if source is None:
                continue
            source_path = Path(str(source))
            destination = output_dir / destination_name
            if source_path.resolve() != destination.resolve():
                destination.write_bytes(source_path.read_bytes())
            artifacts[destination_name.removesuffix(".pt")] = str(destination)
        return artifacts


def run_experiment(config_path: str, output_dir: str) -> dict[str, Any]:
    """Load a configuration, apply the dropout ablation, and run training.

    Args:
        config_path: Path to the resolved base configuration.
        output_dir: Directory in which experiment artifacts are written.

    Returns:
        The experiment result dictionary.
    """
    base_config = _load_config(config_path)
    resolved = NoDropoutConfig(base_config).resolved()
    resolved["output_dir"] = str(output_dir)
    resolved.setdefault("seed", 0)
    return NoDropoutExperiment(resolved, seed=int(resolved["seed"])).run()


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for the no-dropout ablation."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the CNN without dropout."
    )
    parser.add_argument("--config", required=True, help="Path to the base config.")
    parser.add_argument("--output", required=True, help="Artifact output directory.")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed.")
    args = parser.parse_args(argv)

    run_experiment(args.config, args.output)
    return 0


def _load_config(config_path: str) -> dict[str, Any]:
    """Load a configuration through the repository's canonical resolver."""
    resolver = getattr(config_module, "resolve_config", None)
    if resolver is not None:
        return dict(resolver(config_path))
    loader = getattr(config_module, "load_config")
    return dict(loader(config_path))


def _as_metric_dict(value: Any) -> dict[str, Any]:
    """Normalize a trainer result into a plain metric dictionary."""
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "as_dict"):
        result = value.as_dict()
        if isinstance(result, Mapping):
            return dict(result)
    if value is None:
        return {}
    return {"value": value}


def _optional_float(value: Any) -> float | None:
    """Convert a numeric value to float while preserving missing values."""
    if value is None:
        return None
    return float(value)


def _optional_int(value: Any) -> int | None:
    """Convert a numeric value to int while preserving missing values."""
    if value is None:
        return None
    return int(value)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON artifact using the shared logger when it is available."""
    writer = getattr(logging_module, "write_json", None)
    if writer is not None:
        writer(path, dict(payload))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())