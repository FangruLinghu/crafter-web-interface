## utils/config.py
"""YAML configuration loading, inheritance, validation, and materialization.

This module intentionally contains no experiment-specific defaults.  Values
missing from a configuration remain ``None`` and are represented as
unresolved by the validation and provenance machinery.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional, Sequence, Union

try:
    import yaml
except ImportError as exc:  # pragma: no cover - dependency is project-wide.
    raise ImportError("utils.config requires PyYAML") from exc

from utils.paths import PROJECT_ROOT


__all__ = [
    "ConfigError",
    "ConfigLoader",
    "load_config",
    "resolve_config",
    "parse_cli",
    "deep_merge",
]


PathLike = Union[str, os.PathLike]
ConfigDict = dict[str, Any]


class ConfigError(ValueError):
    """Raised when a configuration is malformed or internally inconsistent."""


_ALLOWED_ACTIVATIONS = frozenset({"relu", "tanh", "logistic_sigmoid"})
_ALLOWED_OPTIMIZERS = frozenset({"sgd_momentum", "sgd"})
_ALLOWED_POOLING = frozenset({"max", "average", "avg"})
_ALLOWED_SCHEDULERS = frozenset(
    {
        "manual_divide_by_10",
        "constant_per_activation_search",
        "constant",
        "none",
    }
)
_ALLOWED_EXPERIMENT_TYPES = frozenset(
    {
        "train",
        "train_and_evaluate",
        "train_compare",
        "evaluate",
        "ensemble",
        "ensemble_evaluation",
        "ablation",
        "pretrain",
        "fine_tune",
        "baseline",
        "figure",
        "table",
        "aggregate_audit",
    }
)
_ALLOWED_PROVENANCE = frozenset(
    {
        "paper",
        "inferred",
        "reconstructed",
        "unresolved",
        # Labels used by the supplied manifests to distinguish a paper value
        # from a reproduction choice or an approximate historical value.
        "approximate_paper_value",
        "reproduction_choice_not_paper",
        "partially_unresolved",
        "paper_comparison_description",
        "historical_approximation",
        "standard_cifar10_registry_source",
        "exact_paper_augmentation_unspecified",
    }
)


def deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> ConfigDict:
    """Deep-merge ``override`` into ``base`` without mutating either input.

    Mappings are merged recursively.  All other values, including lists, are
    replaced as a unit.  This is the merge rule used for base configurations,
    experiment descriptors, and ablation variants.
    """
    result: ConfigDict = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read_yaml(path: PathLike) -> ConfigDict:
    """Read one YAML document and require a mapping at its root."""
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise ConfigError(f"Configuration file does not exist: {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    if loaded is None:
        raise ConfigError(f"Configuration file is empty: {config_path}")
    if not isinstance(loaded, Mapping):
        raise ConfigError(f"Configuration root must be a mapping: {config_path}")
    return copy.deepcopy(dict(loaded))


def _resolve_config_path(path: PathLike, root: Optional[PathLike]) -> Path:
    """Resolve a configuration path relative to an optional repository root."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    if root is not None:
        return (Path(root).expanduser() / candidate).resolve()
    return (PROJECT_ROOT / candidate).resolve()


def _provenance_values(value: Any) -> list[Any]:
    """Return provenance-like scalar values found in a configuration subtree."""
    values: list[Any] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key == "provenance" and isinstance(child, str):
                values.append(child)
            elif key.endswith("provenance") and isinstance(child, str):
                values.append(child)
            else:
                values.extend(_provenance_values(child))
    elif isinstance(value, list):
        for child in value:
            values.extend(_provenance_values(child))
    return values


def _validate_provenance(config: Mapping[str, Any]) -> None:
    """Validate provenance labels without rejecting historical aliases."""
    provenance = config.get("provenance")
    if provenance is None:
        raise ConfigError("Configuration must contain a 'provenance' section")
    if not isinstance(provenance, Mapping):
        raise ConfigError("Configuration 'provenance' must be a mapping")
    for value in _provenance_values(provenance):
        if value not in _ALLOWED_PROVENANCE:
            raise ConfigError(
                f"Unknown provenance value {value!r}; expected one of "
                f"{sorted(_ALLOWED_PROVENANCE)}"
            )


def _require_mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key)
    if not isinstance(value, Mapping):
        raise ConfigError(f"Configuration section {key!r} must be a mapping")
    return value


def _validate_model(config: Mapping[str, Any]) -> None:
    """Validate model names, architecture, and unresolved six-layer settings."""
    model = _require_mapping(config, "model")

    activation = model.get("activation")
    if isinstance(activation, Mapping):
        activation_name = activation.get("name")
        if activation_name not in _ALLOWED_ACTIVATIONS:
            raise ConfigError(f"Unknown model activation: {activation_name!r}")

    if model.get("weighted_layers") != 8:
        raise ConfigError("model.weighted_layers must equal 8")
    if model.get("num_convolution_layers") != 5:
        raise ConfigError("model.num_convolution_layers must equal 5")
    if model.get("num_fully_connected_layers") != 3:
        raise ConfigError("model.num_fully_connected_layers must equal 3")

    fully_connected = model.get("fully_connected")
    if not isinstance(fully_connected, Mapping):
        raise ConfigError("model.fully_connected must be a mapping")
    if fully_connected.get("output_size") != 1000:
        raise ConfigError("model.fully_connected.output_size must equal 1000")
    if fully_connected.get("softmax_output") is not True:
        raise ConfigError("model.fully_connected.softmax_output must be true")

    pooling = model.get("pooling")
    if isinstance(pooling, Mapping):
        pooling_type = pooling.get("type")
        if pooling_type not in _ALLOWED_POOLING:
            raise ConfigError(f"Unknown pooling type: {pooling_type!r}")

    sixth = model.get("sixth_convolution")
    if isinstance(sixth, Mapping) and sixth.get("enabled") is True:
        required = ("output_channels", "kernel_size", "stride", "padding")
        missing = [key for key in required if sixth.get(key) is None]
        if missing:
            raise ConfigError(
                "Six-convolution execution is blocked by unresolved settings: "
                + ", ".join(missing)
            )


def _validate_optimizer_and_schedule(config: Mapping[str, Any]) -> None:
    optimizer = _require_mapping(config, "optimizer")
    optimizer_name = optimizer.get("name")
    if optimizer_name not in _ALLOWED_OPTIMIZERS:
        raise ConfigError(f"Unknown optimizer: {optimizer_name!r}")

    training = config.get("training")
    if not isinstance(training, Mapping):
        return
    schedule = training.get("learning_rate_schedule")
    if isinstance(schedule, Mapping):
        schedule_name = schedule.get("name")
        if schedule_name not in _ALLOWED_SCHEDULERS:
            raise ConfigError(f"Unknown learning-rate scheduler: {schedule_name!r}")


def _validate_experiment_types(config: Mapping[str, Any]) -> None:
    catalog = config.get("experiment_catalog")
    if catalog is None:
        catalog = config.get("experiments")
    if catalog is None:
        return
    if not isinstance(catalog, Mapping):
        raise ConfigError("experiment_catalog/experiments must be a mapping")
    for name, entry in catalog.items():
        if not isinstance(entry, Mapping):
            raise ConfigError(f"Experiment {name!r} must be a mapping")
        operation = entry.get("type")
        if operation is not None and operation not in _ALLOWED_EXPERIMENT_TYPES:
            raise ConfigError(f"Unknown experiment type for {name!r}: {operation!r}")


def _validate_dependencies(config: Mapping[str, Any]) -> None:
    catalog = config.get("experiment_catalog")
    if not isinstance(catalog, Mapping):
        return
    seen: set[str] = set()
    for name, entry in catalog.items():
        if not isinstance(entry, Mapping):
            continue
        dependencies = entry.get("dependencies", [])
        if not isinstance(dependencies, list):
            raise ConfigError(f"Dependencies for {name!r} must be a list")
        unknown = [dependency for dependency in dependencies if dependency not in seen]
        if unknown:
            raise ConfigError(
                f"Experiment {name!r} depends on later or unknown IDs: {unknown}"
            )
        seen.add(name)


def _validate_fall2009_manifests(config: Mapping[str, Any], require_files: bool) -> None:
    """Validate the Fall 2009 split manifests when they are configured."""
    datasets = config.get("data")
    if not isinstance(datasets, Mapping):
        return
    fall2009 = datasets.get("fall2009")
    if not isinstance(fall2009, Mapping):
        return
    train_manifest = fall2009.get("train_manifest")
    test_manifest = fall2009.get("test_manifest")
    if not train_manifest or not test_manifest:
        raise ConfigError("Fall 2009 requires train_manifest and test_manifest")
    train_path = _resolve_config_path(train_manifest, None)
    test_path = _resolve_config_path(test_manifest, None)
    if not train_path.is_file() or not test_path.is_file():
        if require_files:
            raise ConfigError(
                "Fall 2009 split manifests are missing: "
                f"{train_path}, {test_path}"
            )
        return
    train_items = {
        line.strip()
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    test_items = {
        line.strip()
        for line in test_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    overlap = train_items.intersection(test_items)
    if overlap:
        raise ConfigError(
            f"Fall 2009 train/test manifests overlap ({len(overlap)} entries)"
        )


def _validate(config: ConfigDict, require_artifacts: bool = False) -> None:
    """Validate a resolved configuration."""
    required = {
        "schema_version",
        "paper",
        "experiment",
        "paths",
        "data",
        "preprocessing",
        "augmentation",
        "model",
        "optimizer",
        "training",
        "evaluation",
        "distributed",
        "inference",
        "initialization",
        "objective",
        "reproducibility",
        "provenance",
        "datasets",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ConfigError(f"Configuration is missing required sections: {missing}")
    if config.get("schema_version") != 1:
        raise ConfigError("Unsupported configuration schema_version")
    _validate_provenance(config)
    _validate_model(config)
    _validate_optimizer_and_schedule(config)
    _validate_experiment_types(config)
    _validate_dependencies(config)
    _validate_fall2009_manifests(config, require_artifacts)


class ConfigLoader:
    """Load and resolve YAML configuration files.

    The loader supports the repository's ``base_config`` spelling as well as
    the conventional ``base`` and ``extends`` aliases.  Inheritance is
    resolved recursively, with the child configuration taking precedence.
    """

    def __init__(
        self,
        root: Optional[PathLike] = None,
        *,
        require_artifacts: bool = False,
    ) -> None:
        self.root = Path(root).expanduser().resolve() if root else PROJECT_ROOT
        self.require_artifacts = require_artifacts
        self._cache: dict[Path, ConfigDict] = {}

    def _read(self, path: PathLike) -> ConfigDict:
        resolved = _resolve_config_path(path, self.root)
        if resolved not in self._cache:
            self._cache[resolved] = _read_yaml(resolved)
        return self._cache[resolved]

    def resolve_inheritance(
        self,
        config: Mapping[str, Any],
        _seen: Optional[set[Path]] = None,
    ) -> ConfigDict:
        """Resolve one or more inherited configurations recursively."""
        seen = set() if _seen is None else set(_seen)
        base_reference = (
            config.get("base_config")
            or config.get("base")
            or config.get("extends")
        )
        if base_reference is None:
            return copy.deepcopy(dict(config))
        if isinstance(base_reference, Mapping):
            base_config = copy.deepcopy(dict(base_reference))
        elif isinstance(base_reference, str):
            base_path = _resolve_config_path(base_reference, self.root)
            if base_path in seen:
                raise ConfigError(
                    f"Cyclic configuration inheritance detected at {base_path}"
                )
            seen.add(base_path)
            base_config = self.resolve_inheritance(self._read(base_path), seen)
        else:
            raise ConfigError("Configuration inheritance reference must be a path")
        return deep_merge(base_config, config)

    def load(
        self,
        path: PathLike,
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> ConfigDict:
        """Load, inherit, merge overrides, and validate a configuration."""
        resolved = self.resolve_inheritance(self._read(path))
        if overrides:
            resolved = deep_merge(resolved, overrides)
        _validate(resolved, require_artifacts=self.require_artifacts)
        return resolved

    def resolve_experiment(
        self,
        config: Mapping[str, Any],
        experiment_name: Optional[str] = None,
    ) -> ConfigDict:
        """Merge a named experiment descriptor over a configuration."""
        resolved = copy.deepcopy(dict(config))
        experiment_name = experiment_name or resolved.get("experiment", {}).get("name")
        if experiment_name is None:
            return resolved

        catalog = resolved.get("experiment_catalog")
        if not isinstance(catalog, Mapping):
            catalog = resolved.get("experiments")
        if not isinstance(catalog, Mapping):
            catalog = {}

        descriptor: Optional[Mapping[str, Any]] = None
        if experiment_name in catalog:
            candidate = catalog[experiment_name]
            if isinstance(candidate, Mapping):
                descriptor = candidate
        else:
            top_level = resolved.get("experiment")
            if (
                isinstance(top_level, Mapping)
                and top_level.get("name") == experiment_name
            ):
                descriptor = top_level
            else:
                raise ConfigError(
                    f"Unknown experiment {experiment_name!r}; expected an entry "
                    "in experiment_catalog, experiments, or top-level experiment"
                )

        assert descriptor is not None
        override = {
            key: value
            for key, value in descriptor.items()
            if key not in {"outputs", "dependencies", "checkpoints"}
        }
        resolved = deep_merge(resolved, override)
        resolved.setdefault("experiment", {})
        if isinstance(resolved["experiment"], Mapping):
            resolved["experiment"] = dict(resolved["experiment"])
            resolved["experiment"].setdefault("name", experiment_name)
        return resolved


def load_config(
    path: PathLike,
    overrides: Optional[Mapping[str, Any]] = None,
    root: Optional[PathLike] = None,
    *,
    require_artifacts: bool = False,
) -> ConfigDict:
    """Load a YAML configuration and resolve inherited sections."""
    loader = ConfigLoader(root=root, require_artifacts=require_artifacts)
    return loader.load(path, overrides=overrides)


def resolve_config(
    path: PathLike,
    experiment_name: Optional[str] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    root: Optional[PathLike] = None,
) -> ConfigDict:
    """Load a configuration and materialize an experiment-specific resolution.

    The returned mapping contains the selected experiment's overrides merged
    over the inherited base configuration.  No missing setting is replaced by
    a fabricated default.
    """
    loader = ConfigLoader(root=root)
    base = loader.load(path)
    resolved = loader.resolve_experiment(base, experiment_name)
    if overrides:
        resolved = deep_merge(resolved, overrides)
    _validate(resolved, require_artifacts=False)
    return resolved


def materialize_variant(
    config: Mapping[str, Any],
    variant: Mapping[str, Any],
    *,
    experiment: Optional[str] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> ConfigDict:
    """Deep-merge one ablation variant over an inherited configuration."""
    materialized = deep_merge(config, variant)
    if experiment:
        materialized = deep_merge(materialized, experiment)
    if overrides:
        materialized = deep_merge(materialized, overrides)

    model = materialized.get("model")
    if isinstance(model, MutableMapping):
        model = dict(model)
        materialized["model"] = model
        if model.get("removed_conv_layer") is not None:
            removed = model["removed_conv_layer"]
            original_channels = {
                "conv1": model.get("convolution", {}).get("output_channels"),
                "conv2": model.get("conv2", {}).get("output_channels"),
                "conv3": model.get("conv3", {}).get("output_channels"),
                "conv4": model.get("conv4", {}).get("output_channels"),
                "conv5": model.get("conv5", {}).get("output_channels"),
            }
            rebuilt = dict(original_channels)
            if removed in rebuilt:
                del rebuilt[removed]
            model["removed_conv_layer"] = removed
            model["original_channel_counts"] = original_channels
            model["rebuilt_channel_counts"] = rebuilt
            model["downstream_dimension_rebuild"] = model.get(
                "downstream_dimension_rebuild", "consistent"
            )

    return materialized


def parse_cli(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line configuration overrides.

    The parser is intentionally small and stable so it can be used by both
    the main orchestrator and the experiment runner.
    """
    parser = argparse.ArgumentParser(description="Run a configured experiment.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--exp", "--experiment", dest="experiment", type=str, default=None)
    parser.add_argument("--root", type=str, default=None)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=JSON_VALUE",
        help="Override a configuration value; JSON values are parsed when valid.",
    )
    parser.add_argument("--resume", nargs="?", const=True, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output-dir", dest="output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {}
    for item in args.override:
        if "=" not in item:
            raise ConfigError(f"Invalid --override {item!r}; expected KEY=VALUE")
        key, raw_value = item.split("=", 1)
        try:
            value: Any = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        cursor = overrides
        parts = key.strip().split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):
                raise ConfigError(f"Invalid nested override key: {key!r}")
        cursor[parts[-1]] = value
    args.overrides = overrides
    return args