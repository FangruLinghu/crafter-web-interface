## baselines/remove_conv_layer.py
"""Depth-ablation wrapper for removing one convolutional layer.

This module intentionally does not implement a second CNN.  It materializes a
configuration override and delegates model construction and training to the
repository's shared factories and trainer.  A removal is accepted only when
the resolved architecture contains an explicit downstream-channel rule; this
prevents constructing a model whose convolution dimensions are inconsistent.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

import torch

from model.cnn import AlexNetCNN
from model.factory import build_model
from training.trainer import Trainer
from utils.config import load_config
from utils.logging import get_logger


_ALLOWED_REMOVED_LAYERS = frozenset({1, 2, 3, 4, 5})
_REMOVAL_KEY = "removed_conv_layer"


def _model_section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    model = config.get("model", config)
    if not isinstance(model, Mapping):
        raise TypeError("model configuration must be a mapping")
    return model


def _convolution_names() -> tuple[str, ...]:
    return ("conv1", "conv2", "conv3", "conv4", "conv5")


def _has_explicit_downstream_rule(model_config: Mapping[str, Any]) -> bool:
    """Return whether the architecture declares a removal-aware rule.

    The repository's canonical CNN normally has explicit per-layer channel
    definitions, but removal also requires that the model factory knows how
    to rebuild the following convolution.  Both a removal policy and a
    downstream channel specification are required.
    """
    removal_policy = model_config.get("removed_conv_layer_policy")
    downstream = model_config.get("removed_conv_layer_downstream")
    return isinstance(removal_policy, Mapping) and isinstance(downstream, Mapping)


def _copy_model_with_removal(
    base_config: Mapping[str, Any],
    removed_layer: int,
) -> dict[str, Any]:
    """Return a deep-copied configuration with the depth override applied."""
    config = copy.deepcopy(dict(base_config))
    model = config.setdefault("model", {})
    if not isinstance(model, MutableMapping):
        raise TypeError("model configuration must be a mutable mapping")

    model[_REMOVAL_KEY] = removed_layer
    model["removed_conv_layer_policy"] = {
        "enabled": True,
        "removed_layer": removed_layer,
        "provenance": "reconstructed",
    }
    if not _has_explicit_downstream_rule(model):
        raise ValueError(
            "Cannot remove a convolution: the resolved architecture does not "
            "declare a dimensionally consistent downstream-channel rule. "
            "Set model.removed_conv_layer_downstream before running this ablation."
        )

    provenance = config.setdefault("provenance", {})
    if not isinstance(provenance, MutableMapping):
        raise TypeError("provenance configuration must be a mutable mapping")
    provenance["removed_conv_layer"] = {
        "layer": removed_layer,
        "change": "removed_one_convolutional_layer",
        "provenance": "reconstructed",
        "description": (
            f"Conv{removed_layer} is removed; downstream dimensions are rebuilt "
            "using the configured downstream-channel rule."
        ),
    }
    return config


class RemovedConvolutionConfig:
    """Configuration wrapper for the one-convolution depth ablation."""

    def __init__(self, base_config: dict[str, Any], removed_layer: int) -> None:
        if removed_layer not in _ALLOWED_REMOVED_LAYERS:
            raise ValueError(
                f"removed_layer must be one of {sorted(_ALLOWED_REMOVED_LAYERS)}; "
                f"got {removed_layer!r}"
            )
        if not isinstance(base_config, Mapping):
            raise TypeError("base_config must be a mapping")

        self.removed_layer = int(removed_layer)
        self._resolved = _copy_model_with_removal(base_config, self.removed_layer)

    def resolved(self) -> dict[str, Any]:
        """Return a copy of the fully materialized ablation configuration."""
        return copy.deepcopy(self._resolved)


class RemovedConvolutionExperiment:
    """Train and evaluate one independently initialized depth-ablation model."""

    def __init__(
        self,
        config: dict[str, Any],
        removed_layer: int,
        seed: int = 0,
    ) -> None:
        if removed_layer not in _ALLOWED_REMOVED_LAYERS:
            raise ValueError(
                f"removed_layer must be one of {sorted(_ALLOWED_REMOVED_LAYERS)}"
            )
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping")

        self.config = copy.deepcopy(dict(config))
        self.removed_layer = int(removed_layer)
        self.seed = int(seed)
        self.logger = get_logger(__name__)
        self.wrapper = RemovedConvolutionConfig(self.config, self.removed_layer)
        self.config = self.wrapper.resolved()

    @staticmethod
    def _parameter_count(model: torch.nn.Module) -> int:
        return int(sum(parameter.numel() for parameter in model.parameters()))

    @staticmethod
    def _neuron_count(model: torch.nn.Module) -> int:
        count = 0
        for module in model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                count += int(module.weight.numel() // module.weight.shape[1])
        return count

    @staticmethod
    def _layer_list(model: torch.nn.Module) -> list[str]:
        names: list[str] = []
        for name, module in model.named_modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                names.append(name)
        return names

    def run(self) -> dict[str, Any]:
        """Train the shallower model and return its metrics and metadata."""
        started = time.perf_counter()
        model = build_model(self.config)
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model.factory.build_model must return a torch.nn.Module")

        layer_names = self._layer_list(model)
        if not layer_names:
            raise RuntimeError("The constructed model contains no weighted layers")
        if f"conv{self.removed_layer}" in layer_names:
            raise RuntimeError(
                f"The model factory did not remove Conv{self.removed_layer}; "
                "the downstream rebuilding rule was not applied."
            )

        trainer = Trainer(
            model=model,
            config=self.config,
            seed=self.seed,
        )
        trainer.train()

        metrics: dict[str, Any] = {}
        for attribute in ("evaluate", "evaluate_test", "validate"):
            method = getattr(trainer, attribute, None)
            if callable(method):
                result = method()
                if isinstance(result, Mapping):
                    metrics.update(dict(result))
                break

        architecture = {
            "weighted_layers": len(layer_names),
            "layer_list": layer_names,
            "parameter_count": self._parameter_count(model),
            "neuron_count": self._neuron_count(model),
            "removed_layer": self.removed_layer,
        }
        result: dict[str, Any] = {
            "experiment": "remove_conv_layer",
            "baseline": f"CNN_without_conv{self.removed_layer}",
            "provenance": "reconstructed",
            "dataset": self.config.get("dataset", {}),
            "model": {
                "variant": "removed_convolution",
                "removed_layer": self.removed_layer,
                "architecture": architecture,
                "seed": self.seed,
            },
            "evaluation": {
                "top1_error": metrics.get("top1_error"),
                "top5_error": metrics.get("top5_error"),
                "loss": metrics.get("loss", metrics.get("mean_loss")),
            },
            "paper_reference": {"top1_error": None, "top5_error": None},
            "artifacts": {},
            "runtime_seconds": time.perf_counter() - started,
        }
        return result


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(dict(value), handle, indent=2, sort_keys=True)
        handle.write("\n")


def run_depth_ablation(
    config_path: str,
    output_dir: str,
    removed_layers: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run the requested depth variants and write aggregate artifacts."""
    layers = list(removed_layers) if removed_layers is not None else [1, 2, 3, 4, 5]
    if not layers:
        raise ValueError("removed_layers must contain at least one layer")
    if any(layer not in _ALLOWED_REMOVED_LAYERS for layer in layers):
        raise ValueError(
            f"Every removed layer must be in {sorted(_ALLOWED_REMOVED_LAYERS)}"
        )

    base_config = load_config(config_path)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    results: dict[str, Any] = {}
    for layer in layers:
        experiment = RemovedConvolutionExperiment(base_config, int(layer))
        variant_dir = output_root / f"remove_conv{int(layer)}"
        variant_dir.mkdir(parents=True, exist_ok=True)
        result = experiment.run()

        metrics_path = variant_dir / "metrics.json"
        config_path_resolved = variant_dir / "config_resolved.yaml"
        _write_json(metrics_path, result)

        resolved_config = experiment.config
        try:
            import yaml

            with config_path_resolved.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(resolved_config, handle, sort_keys=False)
        except ImportError:
            with config_path_resolved.open("w", encoding="utf-8") as handle:
                json.dump(resolved_config, handle, indent=2, sort_keys=True)
                handle.write("\n")

        summary = {
            "removed_layer": int(layer),
            "top1_error": result["evaluation"].get("top1_error"),
            "top5_error": result["evaluation"].get("top5_error"),
            "loss": result["evaluation"].get("loss"),
            "parameter_count": result["model"]["architecture"]["parameter_count"],
            "neuron_count": result["model"]["architecture"]["neuron_count"],
            "runtime_seconds": result.get("runtime_seconds"),
            "metrics_path": str(metrics_path),
        }
        summaries.append(summary)
        results[f"remove_conv{int(layer)}"] = result

    summary_path = output_root / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(summaries[0]) if summaries else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    aggregate = {
        "experiment": "remove_conv_layer",
        "baseline": "CNN_convolutional_depth_ablation",
        "provenance": "reconstructed",
        "variants": results,
        "artifacts": {"summary_csv": str(summary_path)},
    }
    _write_json(output_root / "metrics.json", aggregate)
    return aggregate


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Resolved YAML configuration path")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--removed-layers",
        default=None,
        help="Comma-separated layer numbers; default: 1,2,3,4,5",
    )
    args = parser.parse_args(argv)

    layers: list[int] | None = None
    if args.removed_layers:
        layers = [int(value.strip()) for value in args.removed_layers.split(",") if value.strip()]

    run_depth_ablation(args.config, args.output, layers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())