## training/pretrain_finetune.py
"""ImageNet pretraining and ILSVRC fine-tuning orchestration.

This module implements Algorithm H without inventing the experiment settings that
are unresolved in the paper.  A run is permitted only when all settings that
affect model construction, optimization, transfer, or data selection have
been explicitly resolved.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

import torch

from data.factory import build_dataloader
from model.factory import build_model, describe_model
from training.optimizer import build_optimizer
from training.scheduler import ValidationPlateauScheduler
from training.trainer import Trainer
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.config import resolve_config
from utils.logging import get_logger
from utils.seed import seed_everything


__all__ = [
    "PretrainFinetuneError",
    "UnresolvedSettingError",
    "run_pretraining",
    "run_fine_tuning",
    "run_pretrain_finetune",
    "transfer_pretrained_weights",
]


class PretrainFinetuneError(RuntimeError):
    """Base exception for pretraining and fine-tuning failures."""


class UnresolvedSettingError(PretrainFinetuneError):
    """Raised when execution depends on an unresolved paper setting."""


_LOGGER = get_logger("training.pretrain_finetune")


def _as_mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Return a mapping or raise a descriptive type error."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}.")
    return value


def _deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    """Deep-merge a configuration without mutating either input mapping."""
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _section(config: Mapping[str, Any], *names: str) -> Mapping[str, Any]:
    """Return the first present mapping-valued configuration section."""
    for name in names:
        value = config.get(name)
        if isinstance(value, Mapping):
            return value
    return {}


def _required_value(
    config: Mapping[str, Any],
    *paths: str,
    description: str,
) -> Any:
    """Read a required non-null value from dotted configuration paths."""
    for path in paths:
        current: Any = config
        found = True
        for component in path.split("."):
            if not isinstance(current, Mapping) or component not in current:
                found = False
                break
            current = current[component]
        if found and current is not None:
            return current
    options = ", ".join(paths)
    raise UnresolvedSettingError(
        f"{description} must be explicitly resolved through one of: {options}."
    )


def _resolve_output_dir(config: Mapping[str, Any]) -> Path:
    """Resolve and create the output directory for a pretraining run."""
    experiment = _section(config, "experiment")
    value = experiment.get("output_dir")
    if value is None:
        value = config.get("output_dir")
    if value is None:
        raise UnresolvedSettingError(
            "The experiment output directory must be explicitly configured."
        )
    output_dir = Path(str(value)).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _resolve_checkpoint_path(
    config: Mapping[str, Any],
    kind: str,
    output_dir: Path,
) -> Path:
    """Resolve an explicit best/final checkpoint path."""
    candidates = (
        f"checkpoints.{kind}",
        f"checkpoint.{kind}",
        f"training.checkpoint.{kind}",
        f"training.checkpoints.{kind}",
    )
    for path in candidates:
        current: Any = config
        found = True
        for component in path.split("."):
            if not isinstance(current, Mapping) or component not in current:
                found = False
                break
            current = current[component]
        if found and current is not None:
            checkpoint_path = Path(str(current)).expanduser()
            if not checkpoint_path.is_absolute():
                checkpoint_path = output_dir / checkpoint_path
            return checkpoint_path.resolve()

    if kind == "best":
        filename = "checkpoint_best.pt"
    elif kind == "final":
        filename = "checkpoint_final.pt"
    else:
        raise ValueError("Checkpoint kind must be 'best' or 'final'.")
    return (output_dir / filename).resolve()


def _resolve_training_config(
    config: Mapping[str, Any],
    stage: str,
) -> dict[str, Any]:
    """Materialize stage-specific training settings without adding defaults."""
    training = dict(_section(config, "training"))
    stage_config = training.get(stage)
    if not isinstance(stage_config, Mapping):
        raise UnresolvedSettingError(
            f"training.{stage} must be explicitly configured."
        )
    merged = _deep_merge(training, stage_config)
    merged["epochs"] = _required_value(
        merged,
        "epochs",
        "max_epochs",
        description=f"The {stage} epoch budget",
    )
    merged["logging_interval"] = _required_value(
        merged,
        "logging_interval",
        "log_interval",
        description=f"The {stage} logging interval",
    )
    merged["checkpoint_interval"] = _required_value(
        merged,
        "checkpoint_interval",
        description=f"The {stage} checkpoint interval",
    )
    merged["batch_size"] = _required_value(
        merged,
        "batch_size",
        description=f"The {stage} batch size",
    )
    merged["learning_rate"] = _required_value(
        merged,
        "learning_rate",
        description=f"The {stage} learning rate",
    )
    return merged


def _stage_optimizer_config(
    config: Mapping[str, Any],
    stage: str,
    stage_training: Mapping[str, Any],
) -> dict[str, Any]:
    """Build optimizer configuration from explicitly resolved stage values."""
    optimizer = copy.deepcopy(dict(_section(config, "optimizer")))
    optimizer["learning_rate"] = float(stage_training["learning_rate"])
    optimizer["batch_size"] = int(stage_training["batch_size"])

    stage_optimizer = stage_training.get("optimizer")
    if stage_optimizer is not None:
        if not isinstance(stage_optimizer, Mapping):
            raise TypeError(f"training.{stage}.optimizer must be a mapping.")
        optimizer = _deep_merge(optimizer, stage_optimizer)

    momentum = optimizer.get("momentum")
    if momentum is None:
        raise UnresolvedSettingError(
            f"The {stage} optimizer momentum must be explicitly resolved."
        )
    weight_decay = optimizer.get("weight_decay")
    if weight_decay is None:
        raise UnresolvedSettingError(
            f"The {stage} optimizer weight decay must be explicitly resolved."
        )
    return optimizer


def _stage_scheduler_config(
    config: Mapping[str, Any],
    stage: str,
) -> dict[str, Any]:
    """Build scheduler configuration for a pretraining or fine-tuning stage."""
    training = _section(config, "training")
    schedule = training.get("learning_rate_schedule")
    if schedule is None:
        schedule = stage_training_schedule = _section(
            _section(config, stage), "learning_rate_schedule"
        )
    else:
        stage_training_schedule = _section(
            _section(config, stage), "learning_rate_schedule"
        )
    if not isinstance(schedule, Mapping):
        raise UnresolvedSettingError(
            f"The {stage} learning-rate schedule must be explicitly configured."
        )
    resolved = copy.deepcopy(dict(schedule))
    resolved = _deep_merge(resolved, stage_training_schedule)
    return resolved


def _materialize_training_config(
    config: Mapping[str, Any],
    stage: str,
) -> dict[str, Any]:
    """Return a complete trainer configuration for one execution stage."""
    stage_training = _resolve_training_config(config, stage)
    optimizer_config = _stage_optimizer_config(config, stage, stage_training)
    scheduler_config = _stage_scheduler_config(config, stage)

    materialized = copy.deepcopy(dict(config))
    materialized["training"] = {
        **_section(materialized, "training"),
        **dict(stage_training),
    }
    materialized["optimizer"] = optimizer_config
    materialized["learning_rate_schedule"] = scheduler_config
    materialized["training"]["learning_rate_schedule"] = scheduler_config
    materialized["training"]["logging_interval"] = int(
        stage_training["logging_interval"]
    )
    materialized["training"]["checkpoint_interval"] = int(
        stage_training["checkpoint_interval"]
    )
    return materialized


def _set_experiment_dataset(
    config: Mapping[str, Any],
    dataset_name: str,
) -> dict[str, Any]:
    """Return a copy of a configuration targeting one dataset."""
    updated = copy.deepcopy(dict(config))
    experiment = updated.setdefault("experiment", {})
    if not isinstance(experiment, MutableMapping):
        raise TypeError("experiment must be a mutable mapping.")
    experiment["dataset"] = dataset_name

    data = updated.get("data")
    if isinstance(data, Mapping) and dataset_name in data:
        selected = copy.deepcopy(dict(data[dataset_name]))
        selected.setdefault("dataset", dataset_name)
        updated["data"] = selected
    return updated


def _validate_sixth_convolution(config: Mapping[str, Any]) -> None:
    """Require all unresolved sixth-convolution geometry settings."""
    model = _section(config, "model")
    sixth = model.get("sixth_convolution")
    if not isinstance(sixth, Mapping):
        raise UnresolvedSettingError(
            "model.sixth_convolution must be explicitly configured."
        )
    if not bool(sixth.get("enabled", False)):
        raise UnresolvedSettingError(
            "The pretraining model must enable model.sixth_convolution."
        )
    for field in ("output_channels", "kernel_size", "stride", "padding"):
        if sixth.get(field) is None:
            raise UnresolvedSettingError(
                f"model.sixth_convolution.{field} is unresolved and must be "
                "explicitly supplied."
            )


def _resolve_num_classes(
    config: Mapping[str, Any],
    stage: str,
    fallback: int,
) -> int:
    """Resolve a stage-specific class count without a fabricated default."""
    stage_section = _section(config, stage)
    for mapping in (stage_section, _section(config, "experiment"), _section(config, "model")):
        value = mapping.get("num_classes")
        if value is not None:
            return int(value)
    if stage == "pretraining":
        return fallback
    raise UnresolvedSettingError(
        f"The {stage} number of classes must be explicitly configured."
    )


def _set_model_classes(config: Mapping[str, Any], num_classes: int) -> dict[str, Any]:
    """Return a copy of a configuration with a resolved model class count."""
    updated = copy.deepcopy(dict(config))
    model = updated.setdefault("model", {})
    if not isinstance(model, MutableMapping):
        raise TypeError("model must be a mutable mapping.")
    model["num_classes"] = int(num_classes)
    updated["num_classes"] = int(num_classes)
    return updated


def _configure_checkpoint_paths(
    config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Configure the trainer to write explicit best and final checkpoints."""
    updated = copy.deepcopy(dict(config))
    training = updated.setdefault("training", {})
    if not isinstance(training, MutableMapping):
        raise TypeError("training must be a mutable mapping.")
    checkpoint = training.setdefault("checkpoint", {})
    if not isinstance(checkpoint, MutableMapping):
        raise TypeError("training.checkpoint must be a mutable mapping.")
    checkpoint["best_path"] = str(
        _resolve_checkpoint_path(updated, "best", output_dir)
    )
    checkpoint["final_path"] = str(
        _resolve_checkpoint_path(updated, "final", output_dir)
    )
    return updated


def _build_trainer(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    validation_loader: torch.utils.data.DataLoader,
    config: Mapping[str, Any],
    output_dir: Path,
    distributed: bool,
) -> Trainer:
    """Construct a trainer using stage-resolved optimizer and scheduler."""
    optimizer = build_optimizer(model, config)
    scheduler = ValidationPlateauScheduler(optimizer, config)
    return Trainer(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        output_dir=output_dir,
        distributed=distributed,
        logger=_LOGGER,
    )


def run_pretraining(
    config: Mapping[str, Any],
    *,
    distributed: bool = False,
) -> dict[str, Any]:
    """Pretrain a sixth-convolution CNN on the 22,000-class Fall 2011 corpus.

    The paper does not specify the sixth-layer geometry, pretraining optimizer
    settings, epoch count, or validation split. This function therefore fails
    explicitly when any of those required values has not been supplied.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")

    pretraining = _section(config, "pretraining")
    if not pretraining:
        raise UnresolvedSettingError(
            "The pretraining configuration section is required."
        )
    _validate_sixth_convolution(config)

    dataset_name = str(
        pretraining.get("dataset", config.get("experiment", {}).get("dataset", ""))
    )
    if not dataset_name:
        raise UnresolvedSettingError(
            "pretraining.dataset must be explicitly configured."
        )
    validation_split = pretraining.get("validation_split")
    if validation_split is None:
        raise UnresolvedSettingError(
            "pretraining.validation_split is unresolved and must be explicitly "
            "supplied before pretraining can run."
        )

    output_dir = _resolve_output_dir(config)
    stage_config = _materialize_training_config(config, "pretraining")
    stage_config = _set_experiment_dataset(stage_config, dataset_name)
    stage_config = _set_model_classes(
        stage_config,
        _resolve_num_classes(config, "pretraining", 22000),
    )
    stage_config = _configure_checkpoint_paths(stage_config, output_dir)

    seed = int(
        _required_value(
            config,
            "experiment.seed",
            "runtime.seed",
            "reproducibility.seed",
            description="The pretraining random seed",
        )
    )
    seed_everything(seed, deterministic=bool(
        _section(config, "reproducibility").get("deterministic", False)
    ))

    train_loader = build_dataloader(stage_config, split="train", distributed=distributed)
    validation_loader = build_dataloader(
        stage_config,
        split=str(validation_split),
        distributed=distributed,
    )
    model = build_model(stage_config)
    trainer = _build_trainer(
        model,
        train_loader,
        validation_loader,
        stage_config,
        output_dir,
        distributed,
    )
    summary = trainer.train(max_epochs=int(stage_config["training"]["epochs"]))

    metadata = {
        "stage": "pretraining",
        "dataset": dataset_name,
        "num_classes": int(stage_config["model"]["num_classes"]),
        "seed": seed,
        "model": describe_model(model),
        "training": summary,
    }
    metadata_path = output_dir / "pretraining_summary.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def _normalize_layer_name(name: str) -> str:
    """Normalize a user-facing layer identifier for state-dict matching."""
    normalized = name.strip().lower().replace("-", "_")
    aliases = {
        "conv1": "conv1",
        "conv2": "conv2",
        "conv3": "conv3",
        "conv4": "conv4",
        "conv5": "conv5",
        "conv6": "conv6",
        "fc1": "fc1",
        "fc2": "fc2",
        "fc3": "fc3",
        "classifier": "output",
        "output": "output",
        "output_projection": "output",
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise UnresolvedSettingError(
            f"Unknown transfer layer {name!r}; expected a convolution, hidden "
            "fully connected, or output layer."
        ) from exc


def _state_dict_prefixes(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, list[str]]:
    """Group checkpoint parameter keys by their logical layer."""
    prefixes: dict[str, list[str]] = {}
    for key in state_dict:
        lower_key = key.lower()
        logical_name: str | None = None
        for candidate in ("conv1", "conv2", "conv3", "conv4", "conv5", "conv6"):
            if candidate in lower_key:
                logical_name = candidate
                break
        if logical_name is None:
            for candidate in ("fc1", "fc2", "fc3"):
                if candidate in lower_key:
                    logical_name = candidate
                    break
        if logical_name is None and (
            "classifier" in lower_key or "output" in lower_key
        ):
            logical_name = "output"
        if logical_name is not None:
            prefixes.setdefault(logical_name, []).append(key)
    return prefixes


def _validate_new_layer_initialization(
    config: Mapping[str, Any],
    target_state: Mapping[str, torch.Tensor],
) -> None:
    """Validate and apply an explicit initialization for replaced layers."""
    fine_tuning = _section(config, "fine_tuning")
    initialization = fine_tuning.get("new_layer_initialization")
    if not isinstance(initialization, Mapping):
        raise UnresolvedSettingError(
            "fine_tuning.new_layer_initialization must be explicitly configured."
        )

    method = initialization.get("method")
    if method is None:
        raise UnresolvedSettingError(
            "fine_tuning.new_layer_initialization.method must be explicitly "
            "configured."
        )
    method = str(method).lower()
    if method not in {"normal", "zeros", "zeros_"}:
        raise ValueError(
            "new_layer_initialization.method must be 'normal' or 'zeros'."
        )

    normalized = _normalize_layer_name(str(initialization.get("layer", "")))
    target_keys = _state_dict_prefixes(target_state).get(normalized, [])
    if not target_keys:
        raise ValueError(
            f"The target model contains no parameters for layer {normalized!r}."
        )

    if method in {"zeros", "zeros_"}:
        for key in target_keys:
            if target_state[key].is_floating_point():
                target_state[key].zero_()
        return

    mean = float(initialization.get("mean", 0.0))
    std = initialization.get("std")
    if std is None:
        raise UnresolvedSettingError(
            "fine_tuning.new_layer_initialization.std must be explicitly "
            "configured for normal initialization."
        )
    std = float(std)
    if not math.isfinite(mean) or not math.isfinite(std) or std < 0.0:
        raise ValueError("new-layer initialization mean/std are invalid.")
    for key in target_keys:
        if target_state[key].is_floating_point():
            target_state[key].normal_(mean=mean, std=std)


def transfer_pretrained_weights(
    model: torch.nn.Module,
    pretrained_checkpoint: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Transfer compatible pretrained parameters into a fine-tuning model.

    Transfer behavior is controlled exclusively by the resolved
    ``fine_tuning.transferred_layers`` and ``fine_tuning.replaced_layers``
    settings. Layer shapes and parameter names must match exactly.
    """
    fine_tuning = _section(config, "fine_tuning")
    transferred_value = fine_tuning.get("transferred_layers")
    replaced_value = fine_tuning.get("replaced_layers")
    if transferred_value is None or replaced_value is None:
        raise UnresolvedSettingError(
            "fine_tuning.transferred_layers and fine_tuning.replaced_layers "
            "must be explicitly configured."
        )
    if not isinstance(transferred_value, Sequence) or isinstance(
        transferred_value, (str, bytes)
    ):
        raise TypeError("fine_tuning.transferred_layers must be a sequence.")
    if not isinstance(replaced_value, Sequence) or isinstance(
        replaced_value, (str, bytes)
    ):
        raise TypeError("fine_tuning.replaced_layers must be a sequence.")

    transferred = {_normalize_layer_name(str(name)) for name in transferred_value}
    replaced = {_normalize_layer_name(str(name)) for name in replaced_value}
    overlap = transferred.intersection(replaced)
    if overlap:
        raise ValueError(
            "A layer cannot be both transferred and replaced: "
            + ", ".join(sorted(overlap))
        )

    source_state = pretrained_checkpoint.get("model_state_dict")
    if not isinstance(source_state, Mapping):
        raise KeyError(
            "The pretrained checkpoint does not contain model_state_dict."
        )
    source_prefixes = _state_dict_prefixes(source_state)
    target_state = model.state_dict()
    target_prefixes = _state_dict_prefixes(target_state)

    transferred_keys: list[str] = []
    for layer in sorted(transferred):
        source_keys = source_prefixes.get(layer, [])
        target_keys = target_prefixes.get(layer, [])
        if not source_keys:
            raise ValueError(f"The pretrained checkpoint has no layer {layer!r}.")
        if not target_keys:
            raise ValueError(f"The target model has no layer {layer!r}.")
        source_by_suffix = {
            key.split(layer, 1)[1]: source_state[key] for key in source_keys
        }
        for target_key in target_keys:
            suffix = target_key.split(layer, 1)[1]
            if suffix not in source_by_suffix:
                raise ValueError(
                    f"No pretrained parameter matches target parameter {target_key!r}."
                )
            source_tensor = source_by_suffix[suffix]
            target_tensor = target_state[target_key]
            if source_tensor.shape != target_tensor.shape:
                raise ValueError(
                    f"Shape mismatch for {target_key!r}: pretrained "
                    f"{tuple(source_tensor.shape)} versus target "
                    f"{tuple(target_tensor.shape)}."
                )
            target_state[target_key].copy_(source_tensor.to(target_tensor.device))
            transferred_keys.append(target_key)

    _validate_new_layer_initialization(config, target_state)
    model.load_state_dict(target_state, strict=True)

    return {
        "transferred_layers": sorted(transferred),
        "replaced_layers": sorted(replaced),
        "transferred_parameter_keys": sorted(transferred_keys),
        "transferred_parameter_count": int(
            sum(target_state[key].numel() for key in transferred_keys)
        ),
    }


def run_fine_tuning(
    config: Mapping[str, Any],
    *,
    pretrained_checkpoint_path: str | Path | None = None,
    distributed: bool = False,
) -> dict[str, Any]:
    """Fine-tune a compatible pretrained CNN on ILSVRC-2012."""
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")

    fine_tuning = _section(config, "fine_tuning")
    if not fine_tuning:
        raise UnresolvedSettingError(
            "The fine-tuning configuration section is required."
        )

    checkpoint_value = pretrained_checkpoint_path
    if checkpoint_value is None:
        checkpoint_value = fine_tuning.get("pretrained_checkpoint")
    if checkpoint_value is None:
        raise UnresolvedSettingError(
            "The pretrained checkpoint path must be explicitly configured."
        )
    checkpoint_path = Path(str(checkpoint_value)).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Required pretrained checkpoint does not exist: {checkpoint_path}"
        )

    output_dir = _resolve_output_dir(config)
    stage_config = _materialize_training_config(config, "fine_tuning")
    dataset_name = str(
        fine_tuning.get("dataset", config.get("experiment", {}).get("dataset", ""))
    )
    if not dataset_name:
        raise UnresolvedSettingError(
            "fine_tuning.dataset must be explicitly configured."
        )
    stage_config = _set_experiment_dataset(stage_config, dataset_name)
    stage_config = _set_model_classes(
        stage_config,
        _resolve_num_classes(config, "fine_tuning", 1000),
    )
    stage_config = _configure_checkpoint_paths(stage_config, output_dir)

    seed = int(
        _required_value(
            config,
            "experiment.seed",
            "runtime.seed",
            "reproducibility.seed",
            description="The fine-tuning random seed",
        )
    )
    seed_everything(seed, deterministic=bool(
        _section(config, "reproducibility").get("deterministic", False)
    ))

    train_loader = build_dataloader(stage_config, split="train", distributed=distributed)
    validation_loader = build_dataloader(
        stage_config,
        split="validation",
        distributed=distributed,
    )
    model = build_model(stage_config)
    pretrained_checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    transfer_metadata = transfer_pretrained_weights(
        model,
        pretrained_checkpoint,
        stage_config,
    )

    trainer = _build_trainer(
        model,
        train_loader,
        validation_loader,
        stage_config,
        output_dir,
        distributed,
    )
    summary = trainer.train(max_epochs=int(stage_config["training"]["epochs"]))

    metadata = {
        "stage": "fine_tuning",
        "dataset": dataset_name,
        "num_classes": int(stage_config["model"]["num_classes"]),
        "seed": seed,
        "pretrained_checkpoint": str(checkpoint_path),
        "transfer": transfer_metadata,
        "model": describe_model(model),
        "training": summary,
    }
    metadata_path = output_dir / "fine_tuning_summary.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def run_pretrain_finetune(
    config: Mapping[str, Any],
    *,
    pretrain_only: bool = False,
    finetune_only: bool = False,
    distributed: bool = False,
) -> dict[str, Any]:
    """Run Algorithm H as pretraining followed by fine-tuning.

    Exactly one stage may be selected when the corresponding input artifact is
    already available.
    """
    if pretrain_only and finetune_only:
        raise ValueError("pretrain_only and finetune_only are mutually exclusive.")

    results: dict[str, Any] = {}
    if not finetune_only:
        results["pretraining"] = run_pretraining(config, distributed=distributed)

    if not pretrain_only:
        results["fine_tuning"] = run_fine_tuning(config, distributed=distributed)

    output_dir = _resolve_output_dir(config)
    summary_path = output_dir / "pretrain_finetune_summary.json"
    summary_path.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return results


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the standalone module."""
    parser = argparse.ArgumentParser(
        description="Run ImageNet pretraining and ILSVRC fine-tuning."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Resolved or base YAML configuration path.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Optional experiment identifier in the configuration.",
    )
    parser.add_argument(
        "--pretrain-only",
        action="store_true",
        help="Run only Fall 2011 pretraining.",
    )
    parser.add_argument(
        "--finetune-only",
        action="store_true",
        help="Run only ILSVRC-2012 fine-tuning.",
    )
    parser.add_argument(
        "--pretrained-checkpoint",
        type=Path,
        default=None,
        help="Explicit pretrained checkpoint for fine-tuning.",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Use distributed data sampling and training.",
    )
    return parser.parse_args()


def main() -> None:
    """Command-line entry point."""
    args = _parse_args()
    config = resolve_config(args.config, args.experiment)
    run_pretrain_finetune(
        config,
        pretrain_only=args.pretrain_only,
        finetune_only=args.finetune_only,
        distributed=args.distributed,
    )


if __name__ == "__main__":
    main()