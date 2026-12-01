## baselines/sixth_convolution.py
"""Sixth-convolution experiments for large-vocabulary ImageNet.

The paper adds one convolution after the fifth convolution and its pooling
operation when training on ImageNet Fall 2009 and the 22,000-class Fall 2011
release.  The paper does not specify the sixth convolution's geometry, so this
wrapper requires those values in the resolved configuration and records them
as reconstructed unless a recovered implementation is explicitly supplied.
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

from data.factory import build_dataloader
from model.cnn import AlexNetCNN
from model.factory import build_model
from training.trainer import Trainer
import utils.checkpoint as checkpoint_utils
from utils.config import load_config, resolve_config
from utils.logging import get_logger


class SixthConvolutionConfig:
    """Materialize the controlled sixth-convolution configuration.

    The base configuration is never mutated.  Only the output vocabulary and
    the extra-convolution section are changed; all five principal convolution
    definitions and the fully connected definitions are preserved exactly.
    """

    _PURPOSES = {
        "fall2009",
        "fall2011_pretraining",
        "ilsvrc2012_finetuning",
    }
    _CLASS_COUNTS = {
        "fall2009": 10184,
        "fall2011_pretraining": 22000,
        "ilsvrc2012_finetuning": 1000,
    }
    _DATASETS = {
        "fall2009": "fall2009",
        "fall2011_pretraining": "fall2011",
        "ilsvrc2012_finetuning": "ilsvrc2012",
    }

    def __init__(
        self,
        base_config: Mapping[str, Any],
        num_classes: int,
        purpose: str,
    ) -> None:
        if not isinstance(base_config, Mapping):
            raise TypeError("base_config must be a mapping")
        if purpose not in self._PURPOSES:
            raise ValueError(
                "purpose must be one of "
                + ", ".join(sorted(self._PURPOSES))
            )

        expected_classes = self._CLASS_COUNTS[purpose]
        if int(num_classes) != expected_classes:
            raise ValueError(
                f"purpose {purpose!r} requires num_classes={expected_classes}, "
                f"not {int(num_classes)}"
            )

        self.base_config = copy.deepcopy(dict(base_config))
        self.num_classes = expected_classes
        self.purpose = purpose

        model = self.base_config.get("model")
        if not isinstance(model, MutableMapping):
            model = {}
            self.base_config["model"] = model
        else:
            model = copy.deepcopy(dict(model))
            self.base_config["model"] = model

        extra = self._read_extra_convolution(base_config)
        self.base_config["model"]["num_classes"] = expected_classes
        self.base_config["model"]["extra_convolution"] = copy.deepcopy(extra)
        # model.cnn uses this canonical section name.  Keeping both aliases
        # prevents the experiment wrapper from silently changing the model.
        self.base_config["model"]["sixth_convolution"] = copy.deepcopy(extra)

        provenance = self.base_config.get("provenance")
        if not isinstance(provenance, MutableMapping):
            provenance = {}
            self.base_config["provenance"] = provenance
        else:
            provenance = copy.deepcopy(dict(provenance))
            self.base_config["provenance"] = provenance

        provenance["sixth_convolution"] = {
            "purpose": purpose,
            "output_layer": "reinitialized",
            "num_classes": expected_classes,
            "architecture": "reconstructed",
            "reason": (
                "The paper specifies the placement of the sixth convolution but "
                "does not specify its kernel count, stride, padding, activation, "
                "or detailed placement."
            ),
        }

    @staticmethod
    def _read_extra_convolution(
        base_config: Mapping[str, Any],
    ) -> dict[str, Any]:
        model = base_config.get("model", {})
        if not isinstance(model, Mapping):
            raise TypeError("model configuration must be a mapping")

        raw = model.get("extra_convolution")
        if raw is None:
            raw = model.get("sixth_convolution")
        if not isinstance(raw, Mapping):
            raise ValueError(
                "model.extra_convolution is required and must be a mapping"
            )

        result = copy.deepcopy(dict(raw))
        required = {
            "kernel_count",
            "stride",
            "padding",
            "activation",
            "placement",
        }
        missing = sorted(key for key in required if result.get(key) is None)
        if missing:
            raise ValueError(
                "Sixth-convolution configuration is missing required settings: "
                + ", ".join(missing)
            )

        result["enabled"] = True
        result["output_channels"] = int(result["kernel_count"])
        placement = str(result["placement"])
        if placement not in {"after_conv5_pooling", "above_final_pooling"}:
            raise ValueError(
                "model.extra_convolution.placement must be "
                "'after_conv5_pooling' or 'above_final_pooling'"
            )

        activation = result["activation"]
        if isinstance(activation, Mapping):
            activation_name = str(activation.get("name", ""))
        else:
            activation_name = str(activation)
        if not activation_name:
            raise ValueError(
                "model.extra_convolution.activation must specify a non-empty "
                "activation name"
            )
        return result

    def resolved(self) -> dict[str, Any]:
        """Return a deep copy of the fully resolved experiment configuration."""
        return copy.deepcopy(self.base_config)


class SixthConvolutionExperiment:
    """Train and evaluate a large-vocabulary sixth-convolution CNN."""

    def __init__(
        self,
        config: Mapping[str, Any],
        purpose: str,
        seed: int = 0,
    ) -> None:
        if purpose not in SixthConvolutionConfig._PURPOSES:
            raise ValueError(
                "purpose must be one of "
                + ", ".join(sorted(SixthConvolutionConfig._PURPOSES))
            )
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping")

        self.config = copy.deepcopy(dict(config))
        self.purpose = purpose
        self.seed = int(seed)
        self.num_classes = SixthConvolutionConfig._CLASS_COUNTS[purpose]
        self.logger = get_logger(__name__)

    def _dataset_config(self) -> dict[str, Any]:
        result = copy.deepcopy(self.config)
        data = result.get("data")
        if not isinstance(data, MutableMapping):
            data = {}
            result["data"] = data
        else:
            data = copy.deepcopy(dict(data))
            result["data"] = data

        data["name"] = SixthConvolutionConfig._DATASETS[self.purpose]
        data["num_classes"] = self.num_classes
        data["seed"] = self.seed
        return result

    def _build_model(self) -> nn.Module:
        try:
            model = build_model(self.config)
        except TypeError:
            model = build_model(self.config, num_classes=self.num_classes)
        if not isinstance(model, nn.Module):
            raise TypeError("model factory did not return a torch.nn.Module")
        return model

    @staticmethod
    def _load_checkpoint(path: Path) -> dict[str, Any]:
        loaded = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(loaded, Mapping):
            raise TypeError(f"Checkpoint {path} does not contain a mapping")
        return dict(loaded)

    def _prepare_finetuning_model(
        self,
        model: nn.Module,
        checkpoint_path: Path,
    ) -> dict[str, Any]:
        replaced = replace_output_layer(
            self._load_checkpoint(checkpoint_path),
            new_num_classes=self.num_classes,
            config=self.config,
        )
        state = replaced.get("state_dict")
        if not isinstance(state, Mapping):
            state = replaced.get("model_state_dict")
        if not isinstance(state, Mapping):
            raise KeyError("checkpoint does not contain a compatible state_dict")
        missing, unexpected = model.load_state_dict(state, strict=False)
        expected_missing = {"classifier.weight", "classifier.bias"}
        unexpected_missing = set(missing) - expected_missing
        if unexpected_missing:
            raise RuntimeError(
                "Pretrained checkpoint is incompatible with the fine-tuning "
                "model; missing parameters: "
                + ", ".join(sorted(unexpected_missing))
            )
        if unexpected:
            raise RuntimeError(
                "Pretrained checkpoint contains unexpected parameters: "
                + ", ".join(sorted(unexpected))
            )
        return {
            "source_checkpoint": str(checkpoint_path),
            "reinitialized_parameters": replaced.get(
                "reinitialized_parameters", []
            ),
        }

    @staticmethod
    def _trainer_kwargs(
        trainer_class: type[Trainer],
        config: Mapping[str, Any],
        model: nn.Module,
        train_loader: Any,
        validation_loader: Any,
        seed: int,
    ) -> dict[str, Any]:
        """Construct keyword arguments accepted by the repository trainer."""
        candidates = {
            "config": config,
            "model": model,
            "train_loader": train_loader,
            "train_dataloader": train_loader,
            "validation_loader": validation_loader,
            "val_loader": validation_loader,
            "validation_dataloader": validation_loader,
            "seed": seed,
        }
        signature = inspect.signature(trainer_class.__init__)
        accepted = {
            name
            for name, parameter in signature.parameters.items()
            if parameter.kind
            in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        }
        if not accepted:
            return candidates
        return {
            name: value for name, value in candidates.items() if name in accepted
        }

    def run(self) -> dict[str, Any]:
        """Run the configured experiment and write all required artifacts."""
        start_time = time.perf_counter()
        output_dir = Path(
            str(
                self.config.get(
                    "output_dir",
                    self.config.get("experiment", {}).get("output_dir", "results"),
                )
            )
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        dataset_config = self._dataset_config()
        train_loader = build_dataloader(dataset_config, split="train")
        validation_loader = build_dataloader(dataset_config, split="validation")

        model = self._build_model()
        transfer_metadata: dict[str, Any] | None = None
        checkpoint_value = self.config.get("checkpoint")
        if self.purpose == "ilsvrc2012_finetuning":
            if not checkpoint_value:
                raise ValueError(
                    "ilsvrc2012_finetuning requires a compatible pretrained "
                    "checkpoint"
                )
            checkpoint_path = Path(str(checkpoint_value))
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Pretrained checkpoint does not exist: {checkpoint_path}"
                )
            transfer_metadata = self._prepare_finetuning_model(
                model, checkpoint_path
            )

        trainer = Trainer(
            **self._trainer_kwargs(
                Trainer,
                self.config,
                model,
                train_loader,
                validation_loader,
                self.seed,
            )
        )
        train_result = trainer.train()
        if not isinstance(train_result, Mapping):
            train_result = {"result": train_result}

        runtime_seconds = time.perf_counter() - start_time
        checkpoint_path = output_dir / "checkpoint_final.pt"
        checkpoint_payload: dict[str, Any] = {
            "model_state_dict": model.state_dict(),
            "state_dict": model.state_dict(),
            "config": copy.deepcopy(self.config),
            "purpose": self.purpose,
            "seed": self.seed,
            "num_classes": self.num_classes,
        }
        torch.save(checkpoint_payload, checkpoint_path)

        class_coverage = self._class_coverage(train_loader)
        curves = self._extract_curves(train_result)
        metrics = self._extract_metrics(train_result)
        result = {
            "experiment": f"sixth_convolution_{self.purpose}",
            "baseline": "cnn_with_sixth_convolution",
            "provenance": "reconstructed",
            "dataset": {
                "name": SixthConvolutionConfig._DATASETS[self.purpose],
                "num_classes": self.num_classes,
                "class_coverage": class_coverage,
            },
            "model": {
                "variant": "sixth_convolution",
                "num_classes": self.num_classes,
                "extra_convolution": copy.deepcopy(
                    self.config["model"]["extra_convolution"]
                ),
            },
            "evaluation": {
                "top1_error": metrics.get("top1_error"),
                "top5_error": metrics.get("top5_error"),
                "loss": metrics.get("loss"),
            },
            "paper_reference": {
                "top1_error": 0.674 if self.purpose == "fall2009" else None,
                "top5_error": 0.409 if self.purpose == "fall2009" else None,
            },
            "artifacts": {
                "config_resolved": str(output_dir / "config_resolved.yaml"),
                "metrics": str(output_dir / "metrics.json"),
                "curves": str(output_dir / "curves.csv"),
                "checkpoint_final": str(checkpoint_path),
                "runtime": str(output_dir / "runtime.json"),
                "provenance": str(output_dir / "provenance.json"),
            },
        }

        self._write_artifacts(
            output_dir=output_dir,
            result=result,
            curves=curves,
            runtime_seconds=runtime_seconds,
            transfer_metadata=transfer_metadata,
        )
        return result

    @staticmethod
    def _class_coverage(train_loader: Any) -> dict[str, Any]:
        dataset = getattr(train_loader, "dataset", None)
        class_mapping = getattr(dataset, "class_mapping", None)
        if isinstance(class_mapping, Mapping):
            return {
                "num_classes": len(class_mapping),
                "coverage_complete": True,
            }
        return {
            "num_classes": None,
            "coverage_complete": None,
        }

    @staticmethod
    def _extract_curves(result: Mapping[str, Any]) -> list[dict[str, Any]]:
        for key in ("curves", "history", "training_curve"):
            value = result.get(key)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                return [dict(row) for row in value if isinstance(row, Mapping)]
        return []

    @staticmethod
    def _extract_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
        for key in ("evaluation", "metrics", "test_metrics"):
            value = result.get(key)
            if isinstance(value, Mapping):
                return dict(value)
        return {}

    @staticmethod
    def _write_artifacts(
        output_dir: Path,
        result: Mapping[str, Any],
        curves: Sequence[Mapping[str, Any]],
        runtime_seconds: float,
        transfer_metadata: Mapping[str, Any] | None,
    ) -> None:
        config = result.get("config", {})
        with (output_dir / "config_resolved.yaml").open("w", encoding="utf-8") as handle:
            try:
                import yaml

                yaml.safe_dump(dict(config), handle, sort_keys=False)
            except ImportError:
                json.dump(dict(config), handle, indent=2, sort_keys=True)

        with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(dict(result), handle, indent=2, sort_keys=True)

        curve_fields = sorted(
            {key for row in curves for key in row}
        )
        with (output_dir / "curves.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=curve_fields)
            if curve_fields:
                writer.writeheader()
                writer.writerows(curves)

        runtime = {
            "runtime_seconds": float(runtime_seconds),
            "purpose": result.get("experiment"),
        }
        with (output_dir / "runtime.json").open("w", encoding="utf-8") as handle:
            json.dump(runtime, handle, indent=2, sort_keys=True)

        provenance = {
            "provenance": result.get("provenance"),
            "paper_architecture": {
                "sixth_convolution_placement": "above_final_pooling",
                "geometry": "not specified by the paper",
            },
            "transfer": dict(transfer_metadata)
            if transfer_metadata is not None
            else None,
            "warning": (
                "The sixth convolution geometry is reconstructed from the "
                "resolved configuration because the paper does not report it."
            ),
        }
        with (output_dir / "provenance.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(provenance, handle, indent=2, sort_keys=True)


def replace_output_layer(
    checkpoint: Mapping[str, Any],
    new_num_classes: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Replace a pretrained output classifier with a new vocabulary layer.

    Compatible feature weights are retained.  The output weight and bias are
    newly initialized according to the resolved paper-compatible initialization
    configuration.
    """
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint must be a mapping")
    if int(new_num_classes) <= 0:
        raise ValueError("new_num_classes must be positive")

    state = checkpoint.get("state_dict")
    if not isinstance(state, Mapping):
        state = checkpoint.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise KeyError("checkpoint does not contain 'state_dict'")

    model = AlexNetCNN(config, num_classes=int(new_num_classes))
    state_dict = {
        str(key): value.detach().cpu().clone()
        for key, value in state.items()
        if isinstance(value, Tensor)
    }

    current_state = model.state_dict()
    compatible_state: dict[str, Tensor] = {}
    output_names = {"classifier.weight", "classifier.bias"}
    for name, value in current_state.items():
        if name in output_names:
            continue
        if name in state_dict and state_dict[name].shape == value.shape:
            compatible_state[name] = state_dict[name]

    model.load_state_dict(compatible_state, strict=False)
    model._initialize_weights()

    reinitialized = ["classifier.weight", "classifier.bias"]
    new_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    result = dict(checkpoint)
    result["state_dict"] = new_state
    result["model_state_dict"] = new_state
    result["num_classes"] = int(new_num_classes)
    result["reinitialized_parameters"] = reinitialized
    result["output_layer_replaced"] = True
    result["transfer_provenance"] = {
        "source": "paper",
        "action": "output_classifier_reinitialized",
        "new_num_classes": int(new_num_classes),
    }
    return result


def run_experiment(
    config_path: str,
    output_dir: str,
    purpose: str,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    """Load, resolve, run, and persist one sixth-convolution experiment."""
    resolved = resolve_config(config_path)
    if not isinstance(resolved, Mapping):
        raise TypeError("resolved configuration must be a mapping")

    resolved = copy.deepcopy(dict(resolved))
    resolved["output_dir"] = str(output_dir)
    if checkpoint is not None:
        resolved["checkpoint"] = str(checkpoint)

    num_classes = SixthConvolutionConfig._CLASS_COUNTS.get(purpose)
    if num_classes is None:
        raise ValueError(f"Unsupported sixth-convolution purpose: {purpose}")

    experiment_config = SixthConvolutionConfig(
        resolved,
        num_classes=num_classes,
        purpose=purpose,
    ).resolved()
    experiment = SixthConvolutionExperiment(
        experiment_config,
        purpose=purpose,
        seed=int(experiment_config.get("seed", 0)),
    )
    result = experiment.run()
    result["config"] = experiment_config
    with (Path(output_dir) / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a CNN with a sixth convolution above final pooling."
    )
    parser.add_argument("--config", required=True, help="Resolved YAML configuration")
    parser.add_argument(
        "--purpose",
        required=True,
        choices=sorted(SixthConvolutionConfig._PURPOSES),
        help="Large-vocabulary experiment purpose",
    )
    parser.add_argument("--output", required=True, help="Artifact output directory")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Fall 2011 pretrained checkpoint used for ILSVRC-2012 fine-tuning",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed")
    args = parser.parse_args(argv)

    run_experiment(
        config_path=args.config,
        output_dir=args.output,
        purpose=args.purpose,
        checkpoint=args.checkpoint,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())