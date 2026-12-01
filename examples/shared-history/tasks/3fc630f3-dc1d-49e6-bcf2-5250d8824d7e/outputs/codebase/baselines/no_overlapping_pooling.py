## baselines/no_overlapping_pooling.py
from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Sequence

from model import factory as model_factory
from model import pooling
from training import trainer as training_trainer
from utils import config as config_utils
from utils import logging as logging_utils


_POOLING_LOCATIONS: tuple[str, str, str] = ("conv1", "conv2", "conv5")
_NON_OVERLAPPING_WINDOW = 2
_NON_OVERLAPPING_STRIDE = 2


class NoOverlappingPoolingConfig:
    """Materialize the paper's non-overlapping-pooling ablation.

    The controlled change replaces the canonical pooling geometry, ``z=3`` and
    ``s=2``, with traditional non-overlapping pooling, ``z=2`` and ``s=2``.
    The pooling locations remain after Conv1, Conv2, and Conv5.
    """

    def __init__(self, base_config: Mapping[str, Any]) -> None:
        if not isinstance(base_config, Mapping):
            raise TypeError(
                "base_config must be a mapping; "
                f"got {type(base_config).__name__}"
            )
        self._config = copy.deepcopy(dict(base_config))
        self._validate_base_configuration()
        self._apply_pooling_override()

    def _validate_base_configuration(self) -> None:
        model_config = self._config.get("model")
        if not isinstance(model_config, Mapping):
            raise ValueError(
                "The base configuration must contain a 'model' mapping."
            )

        pooling_config = model_config.get("pooling")
        if not isinstance(pooling_config, Mapping):
            raise ValueError(
                "The base configuration must contain "
                "'model.pooling' with the pooling geometry."
            )

        if "window" not in pooling_config:
            raise ValueError(
                "The base configuration must contain "
                "'model.pooling.window'."
            )
        if "stride" not in pooling_config:
            raise ValueError(
                "The base configuration must contain "
                "'model.pooling.stride'."
            )

        window = pooling_config["window"]
        stride = pooling_config["stride"]
        if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
            raise ValueError(
                "'model.pooling.window' must be a positive integer; "
                f"got {window!r}"
            )
        if (
            not isinstance(stride, int)
            or isinstance(stride, bool)
            or stride <= 0
        ):
            raise ValueError(
                "'model.pooling.stride' must be a positive integer; "
                f"got {stride!r}"
            )

        configured_locations = pooling_config.get("locations")
        if configured_locations is not None:
            normalized_locations = tuple(
                str(location).lower() for location in configured_locations
            )
            if normalized_locations != _POOLING_LOCATIONS:
                raise ValueError(
                    "The non-overlapping-pooling ablation requires pooling "
                    "after conv1, conv2, and conv5; "
                    f"got {configured_locations!r}"
                )

    def _apply_pooling_override(self) -> None:
        model_config = self._config["model"]
        pooling_config = model_config["pooling"]
        original_window = int(pooling_config["window"])
        original_stride = int(pooling_config["stride"])

        pooling_config["window"] = _NON_OVERLAPPING_WINDOW
        pooling_config["stride"] = _NON_OVERLAPPING_STRIDE
        pooling_config["locations"] = list(_POOLING_LOCATIONS)

        provenance = self._config.setdefault("provenance", {})
        if not isinstance(provenance, MutableMapping):
            raise ValueError(
                "The base configuration's 'provenance' entry must be a mapping."
            )
        provenance["no_overlapping_pooling"] = {
            "status": "paper",
            "change": "pooling_geometry",
            "locations": list(_POOLING_LOCATIONS),
            "original": {
                "window": original_window,
                "stride": original_stride,
            },
            "resolved": {
                "window": _NON_OVERLAPPING_WINDOW,
                "stride": _NON_OVERLAPPING_STRIDE,
            },
            "description": (
                "Replaces overlapping 3x3/stride-2 pooling with "
                "non-overlapping 2x2/stride-2 pooling."
            ),
        }

    def resolved(self) -> dict[str, Any]:
        """Return an independent copy of the resolved ablation configuration."""
        return copy.deepcopy(self._config)


class NoOverlappingPoolingExperiment:
    """Train and evaluate the non-overlapping-pooling CNN from scratch."""

    def __init__(
        self,
        config: Mapping[str, Any],
        seed: int = 0,
    ) -> None:
        if not isinstance(config, Mapping):
            raise TypeError(
                "config must be a mapping; "
                f"got {type(config).__name__}"
            )
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError(f"seed must be an integer; got {seed!r}")

        self.config = copy.deepcopy(dict(config))
        self.seed = seed

        model_config = self.config.get("model")
        if not isinstance(model_config, Mapping):
            raise ValueError("Resolved configuration requires 'model'.")
        pooling_config = model_config.get("pooling")
        if not isinstance(pooling_config, Mapping):
            raise ValueError(
                "Resolved configuration requires 'model.pooling'."
            )

        window = pooling_config.get("window")
        stride = pooling_config.get("stride")
        if window != _NON_OVERLAPPING_WINDOW:
            raise ValueError(
                "The resolved configuration must use pooling window 2; "
                f"got {window!r}"
            )
        if stride != _NON_OVERLAPPING_STRIDE:
            raise ValueError(
                "The resolved configuration must use pooling stride 2; "
                f"got {stride!r}"
            )

    def pooling_geometry(self) -> dict[str, Any]:
        """Return the resolved pooling geometry and output-shape information."""
        pooling_config = self.config["model"]["pooling"]
        padding = int(pooling_config.get("padding", 0))
        output_shapes = self._resolve_output_shapes(padding)

        return {
            "window": _NON_OVERLAPPING_WINDOW,
            "stride": _NON_OVERLAPPING_STRIDE,
            "padding": padding,
            "overlapping": False,
            "locations": list(_POOLING_LOCATIONS),
            "output_shapes": output_shapes,
            "geometry_preserved": self._geometry_preserved(output_shapes),
        }

    def _resolve_output_shapes(
        self,
        padding: int,
    ) -> dict[str, list[int]]:
        """Resolve configured per-layer input shapes when they are available."""
        pooling_config = self.config["model"]["pooling"]
        input_shapes = pooling_config.get("input_shapes", {})
        if not isinstance(input_shapes, Mapping):
            return {}

        resolved: dict[str, list[int]] = {}
        for location in _POOLING_LOCATIONS:
            shape = input_shapes.get(location)
            if shape is None:
                continue
            if (
                not isinstance(shape, (tuple, list))
                or len(shape) != 2
            ):
                raise ValueError(
                    f"model.pooling.input_shapes.{location} must contain "
                    "exactly two spatial dimensions"
                )
            output_shape = pooling.pool_output_shape(
                (int(shape[0]), int(shape[1])),
                kernel_size=_NON_OVERLAPPING_WINDOW,
                stride=_NON_OVERLAPPING_STRIDE,
                padding=padding,
            )
            resolved[location] = [output_shape[0], output_shape[1]]
        return resolved

    def _geometry_preserved(
        self,
        output_shapes: Mapping[str, Sequence[int]],
    ) -> bool | None:
        """Compare ablation output dimensions with the overlapping variant."""
        pooling_config = self.config["model"]["pooling"]
        input_shapes = pooling_config.get("input_shapes", {})
        if not isinstance(input_shapes, Mapping) or not output_shapes:
            return None

        padding = int(pooling_config.get("padding", 0))
        for location in _POOLING_LOCATIONS:
            shape = input_shapes.get(location)
            if shape is None:
                return None
            overlapping_shape = pooling.pool_output_shape(
                (int(shape[0]), int(shape[1])),
                kernel_size=3,
                stride=2,
                padding=padding,
            )
            if tuple(output_shapes[location]) != overlapping_shape:
                return False
        return True

    def run(self, output_dir: str | Path | None = None) -> dict[str, Any]:
        """Run the controlled ablation and write its required artifacts."""
        start_time = time.perf_counter()
        resolved_output_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path(self.config.get("output_dir", "results/no_overlapping_pooling"))
        )
        resolved_output_dir.mkdir(parents=True, exist_ok=True)

        geometry = self.pooling_geometry()
        if geometry["geometry_preserved"] is False:
            raise ValueError(
                "The configured 2x2/stride-2 pooling geometry does not preserve "
                "the overlapping model's output dimensions."
            )

        self._write_json(
            resolved_output_dir / "config_resolved.yaml",
            self.config,
        )
        self._write_json(
            resolved_output_dir / "provenance.json",
            {
                "provenance": "paper",
                "variant": "no_overlapping_pooling",
                "controlled_field": "model.pooling",
                "pooling_geometry": geometry,
                "paper_reference": {
                    "top1_error_improvement": 0.004,
                    "top5_error_improvement": 0.003,
                },
            },
        )

        model = model_factory.build_model(self.config)
        self._record_model_geometry(
            resolved_output_dir,
            model,
            geometry,
        )

        training_result = self._run_training(model, resolved_output_dir)
        runtime = self._normalize_training_result(training_result)
        runtime["wall_clock_seconds"] = time.perf_counter() - start_time
        runtime["seed"] = self.seed
        runtime["pooling_geometry"] = geometry

        metrics = self._normalize_metrics(training_result)
        metrics.setdefault("experiment", "no_overlapping_pooling")
        metrics.setdefault("baseline", "CNN with non-overlapping pooling")
        metrics.setdefault("provenance", "paper")
        metrics.setdefault("dataset", {})
        metrics.setdefault(
            "model",
            {
                "variant": "no_overlapping_pooling",
                "pooling": geometry,
            },
        )
        evaluation = metrics.setdefault("evaluation", {})
        evaluation.setdefault("top1_error", None)
        evaluation.setdefault("top5_error", None)
        evaluation.setdefault("loss", None)
        metrics.setdefault(
            "paper_reference",
            {
                "top1_error": None,
                "top5_error": None,
            },
        )
        metrics.setdefault("artifacts", {})

        self._write_json(resolved_output_dir / "metrics.json", metrics)
        self._write_json(resolved_output_dir / "runtime.json", runtime)

        self._write_curves(resolved_output_dir, training_result)
        self._write_checkpoint_metadata(resolved_output_dir)

        metrics["artifacts"] = {
            "config_resolved": str(resolved_output_dir / "config_resolved.yaml"),
            "metrics": str(resolved_output_dir / "metrics.json"),
            "runtime": str(resolved_output_dir / "runtime.json"),
            "provenance": str(resolved_output_dir / "provenance.json"),
            "curves": str(resolved_output_dir / "curves.csv"),
        }
        self._write_json(resolved_output_dir / "metrics.json", metrics)
        return metrics

    def _run_training(
        self,
        model: Any,
        output_dir: Path,
    ) -> dict[str, Any]:
        """Invoke the shared trainer through its supported public entry point."""
        candidates: tuple[tuple[str, Callable[..., Any]], ...] = (
            ("run_experiment", getattr(training_trainer, "run_experiment", None)),
            ("run", getattr(training_trainer, "run", None)),
            ("train", getattr(training_trainer, "train", None)),
        )
        for name, candidate in candidates:
            if candidate is None or not callable(candidate):
                continue
            signature = inspect.signature(candidate)
            parameters = signature.parameters
            kwargs: dict[str, Any] = {}
            if "config" in parameters:
                kwargs["config"] = self.config
            if "model" in parameters:
                kwargs["model"] = model
            if "output_dir" in parameters:
                kwargs["output_dir"] = output_dir
            if "seed" in parameters:
                kwargs["seed"] = self.seed
            result = candidate(**kwargs)
            if isinstance(result, Mapping):
                return dict(result)
            return {"metrics": result}

        trainer_class = getattr(training_trainer, "Trainer", None)
        if trainer_class is None:
            raise RuntimeError(
                "training.trainer does not expose a supported training entry "
                "point."
            )

        signature = inspect.signature(trainer_class)
        parameters = signature.parameters
        kwargs: dict[str, Any] = {}
        for name, value in (
            ("config", self.config),
            ("model", model),
            ("output_dir", output_dir),
            ("seed", self.seed),
        ):
            if name in parameters:
                kwargs[name] = value
        trainer = trainer_class(**kwargs)

        for method_name in ("fit", "train", "run"):
            method = getattr(trainer, method_name, None)
            if method is None or not callable(method):
                continue
            result = method()
            if isinstance(result, Mapping):
                return dict(result)
            return {"metrics": result}

        raise RuntimeError(
            "training.trainer.Trainer exposes no supported fit/train/run method."
        )

    @staticmethod
    def _normalize_training_result(result: Mapping[str, Any]) -> dict[str, Any]:
        normalized = dict(result)
        metrics = normalized.get("metrics")
        if isinstance(metrics, Mapping):
            normalized["metrics"] = dict(metrics)
        return normalized

    @staticmethod
    def _normalize_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
        if "metrics" in result and isinstance(result["metrics"], Mapping):
            return copy.deepcopy(dict(result["metrics"]))

        evaluation = result.get("evaluation")
        if isinstance(evaluation, Mapping):
            metrics = copy.deepcopy(dict(evaluation))
        else:
            metrics = {}

        for source_name, target_name in (
            ("top1_error", "top1_error"),
            ("top5_error", "top5_error"),
            ("loss", "loss"),
        ):
            if source_name in metrics:
                metrics[target_name] = metrics[source_name]
        return metrics

    def _record_model_geometry(
        self,
        output_dir: Path,
        model: Any,
        geometry: Mapping[str, Any],
    ) -> None:
        model_metadata: dict[str, Any] = {
            "class": f"{type(model).__module__}.{type(model).__name__}",
            "pooling": dict(geometry),
        }
        parameter_count = getattr(model, "parameter_count", None)
        if callable(parameter_count):
            model_metadata["parameter_count"] = int(parameter_count())
        else:
            parameters = getattr(model, "parameters", None)
            if callable(parameters):
                model_metadata["parameter_count"] = sum(
                    parameter.numel() for parameter in parameters()
                )
        self._write_json(output_dir / "model_geometry.json", model_metadata)

    @staticmethod
    def _write_curves(
        output_dir: Path,
        result: Mapping[str, Any],
    ) -> None:
        curves = result.get("curves", result.get("history", []))
        if not isinstance(curves, Sequence) or isinstance(curves, (str, bytes)):
            curves = []
        rows = [dict(row) for row in curves if isinstance(row, Mapping)]
        path = output_dir / "curves.csv"
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _write_checkpoint_metadata(output_dir: Path) -> None:
        for checkpoint_name in ("checkpoint_best.pt", "checkpoint_final.pt"):
            checkpoint_path = output_dir / checkpoint_name
            if checkpoint_path.exists():
                metadata_path = output_dir / f"{checkpoint_path.stem}_metadata.json"
                metadata_path.write_text(
                    json.dumps(
                        {
                            "checkpoint": str(checkpoint_path),
                            "format_version": 1,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )

    @staticmethod
    def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )


def run_experiment(
    config_path: str,
    output_dir: str,
) -> dict[str, Any]:
    """Load a configuration, apply the ablation, and run the experiment."""
    if not isinstance(config_path, str) or not config_path:
        raise ValueError("config_path must be a nonempty string")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("output_dir must be a nonempty string")

    resolve_config = getattr(config_utils, "resolve_config", None)
    if callable(resolve_config):
        base_config = resolve_config(config_path)
    else:
        load_config = getattr(config_utils, "load_config", None)
        if not callable(load_config):
            raise RuntimeError(
                "utils.config must expose resolve_config or load_config."
            )
        base_config = load_config(config_path)

    resolved_config = NoOverlappingPoolingConfig(base_config).resolved()
    experiment = NoOverlappingPoolingExperiment(resolved_config)
    return experiment.run(output_dir)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for the pooling ablation."""
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate the AlexNet-style CNN with non-overlapping "
            "2x2/stride-2 pooling after Conv1, Conv2, and Conv5."
        )
    )
    parser.add_argument("--config", required=True, help="Resolved YAML configuration.")
    parser.add_argument("--output", required=True, help="Output artifact directory.")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed.")
    arguments = parser.parse_args(argv)

    result = run_experiment(arguments.config, arguments.output)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0