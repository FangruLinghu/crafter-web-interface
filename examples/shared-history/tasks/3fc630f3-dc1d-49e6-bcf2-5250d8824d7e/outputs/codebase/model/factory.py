## model/factory.py
"""Factory utilities for constructing the configured ImageNet CNN variants.

The factory keeps all model-specific configuration in one place.  It also
provides small, dependency-free helpers for describing and validating the
resulting models.

The canonical model representation used by this repository contains five
convolutional layers, two hidden fully connected layers, and one output
projection.  The output projection is the third weighted fully connected
layer; softmax is deliberately not part of the model's forward pass.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from model.cnn import AlexNetCNN
from model.single_gpu import SingleGPUAlexNetCNN
from model.two_gpu import TwoGPUAlexNetCNN


__all__ = [
    "ModelFactory",
    "build_model",
    "model_factory",
    "extract_model_config",
    "describe_model",
    "validate_model",
]


# The generated model modules use more descriptive class names than the
# abbreviated names in the original module specification.  These aliases keep
# the factory API stable without redefining or duplicating either model.
SingleGPUCNN = SingleGPUAlexNetCNN
TwoGPUPartition = TwoGPUAlexNetCNN


_MODEL_ALIASES: dict[str, str] = {
    "standard": "standard",
    "cnn": "standard",
    "full": "standard",
    "single_gpu": "single_gpu",
    "two_gpu": "two_gpu",
    "distributed_two_gpu": "two_gpu",
    "six_conv": "six_conv",
    "sixth_convolution": "six_conv",
    "depth_ablation": "depth_ablation",
    "no_lrn": "no_lrn",
    "no_overlapping_pooling": "non_overlapping_pooling",
    "non_overlapping_pooling": "non_overlapping_pooling",
    "no_dropout": "no_dropout",
}


def _deep_copy_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a recursive copy of a mapping."""
    return deepcopy(dict(value))


def _model_section(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract and copy the model section from a resolved configuration.

    Both the full repository configuration and a model-only configuration are
    accepted.  The returned mapping always contains the canonical ``model``
    key used by the model implementations.
    """
    copied = _deep_copy_mapping(config)
    if "model" in copied:
        model = copied["model"]
        if not isinstance(model, Mapping):
            raise TypeError("configuration['model'] must be a mapping")
        copied["model"] = deepcopy(dict(model))
        return copied

    # A model-only mapping may itself contain the model fields.
    return {"model": copied}


def _set_model_value(
    config: dict[str, Any],
    section: str,
    key: str,
    value: Any,
) -> None:
    """Set one nested model option without mutating the source config."""
    model = config.setdefault("model", {})
    if not isinstance(model, dict):
        model = deepcopy(dict(model))
        config["model"] = model
    nested = model.setdefault(section, {})
    if not isinstance(nested, dict):
        nested = deepcopy(dict(nested))
        model[section] = nested
    nested[key] = value


def _resolve_activation(config: Mapping[str, Any]) -> str:
    """Resolve the configured activation name."""
    model = config.get("model", config)
    if not isinstance(model, Mapping):
        raise TypeError("model configuration must be a mapping")
    activation = model.get("activation", "relu")
    if isinstance(activation, Mapping):
        name = activation.get("name", "relu")
    else:
        name = activation
    return str(name)


def _resolve_num_classes(config: Mapping[str, Any]) -> int:
    """Resolve the class count from the canonical model configuration."""
    model = config.get("model", config)
    if not isinstance(model, Mapping):
        raise TypeError("model configuration must be a mapping")
    value = model.get("num_classes", config.get("num_classes", 1000))
    return int(value)


def _model_output(output: Tensor | Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Return logits and features from a supported model output."""
    if isinstance(output, Mapping):
        try:
            logits = output["logits"]
            features = output["features"]
        except KeyError as exc:
            raise KeyError(f"model output is missing required key {exc}") from exc
        return logits, features
    raise TypeError("model output must be a mapping containing logits and features")


def _current_distributed_device() -> torch.device:
    """Return the device assigned to the current distributed rank."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            return torch.device("cuda", local_rank)
        return torch.device("cpu")
    return torch.device("cpu")


def _has_convolutional_and_linear_layers(model: nn.Module) -> bool:
    """Return whether a model contains both convolution and linear weights."""
    has_convolution = any(
        isinstance(module, nn.Conv2d) for module in model.modules()
    )
    has_linear = any(isinstance(module, nn.Linear) for module in model.modules())
    return has_convolution and has_linear


def _output_class_count(model: nn.Module) -> int | None:
    """Infer the number of output classes from the final linear layer."""
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Linear):
            return int(module.out_features)
    return None


def _weighted_layer_count(model: nn.Module) -> int:
    """Count convolutional layers, hidden FC layers, and the output projection.

    The output projection is the third weighted fully connected layer in the
    canonical eight-layer representation.  Therefore the count is simply the
    number of Conv2d and Linear modules.
    """
    return sum(
        isinstance(module, (nn.Conv2d, nn.Linear)) for module in model.modules()
    )


def _architecture_metadata(model: nn.Module) -> dict[str, Any]:
    """Return model architecture metadata when the model exposes it."""
    metadata_getter = getattr(model, "get_architecture_metadata", None)
    if callable(metadata_getter):
        return dict(metadata_getter())

    architecture_getter = getattr(model, "architecture_metadata", None)
    if callable(architecture_getter):
        return dict(architecture_getter())
    return {}


class ModelFactory:
    """Construct all supported CNN variants from resolved configuration."""

    def __init__(self, args: Mapping[str, Any]) -> None:
        if not isinstance(args, Mapping):
            raise TypeError("ModelFactory configuration must be a mapping")
        self.config: dict[str, Any] = _deep_copy_mapping(args)
        self.registry: dict[str, str] = dict(_MODEL_ALIASES)

    def build(
        self,
        model_name: str | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> nn.Module:
        """Build a model selected by ``model_name``.

        ``overrides`` are deep-merged into a private copy of the source
        configuration.  The source configuration passed to the factory is
        never modified.
        """
        config = _deep_copy_mapping(self.config)
        if overrides is not None:
            config = _merge_config(config, overrides)

        if model_name is None:
            experiment = config.get("experiment", {})
            if isinstance(experiment, Mapping):
                model_name = experiment.get("model_variant")
            if model_name is None:
                model_name = "standard"

        canonical_name = self.registry.get(str(model_name).lower())
        if canonical_name is None:
            supported = ", ".join(sorted(self.registry))
            raise ValueError(
                f"Unsupported model name {model_name!r}; supported names: {supported}"
            )

        if canonical_name == "standard":
            model = self.build_standard(config)
        elif canonical_name == "single_gpu":
            model = self.build_single_gpu(config)
        elif canonical_name == "two_gpu":
            model = self.build_two_gpu(config)
        elif canonical_name == "six_conv":
            model = self.build_six_conv(config)
        elif canonical_name == "depth_ablation":
            model = self.build_depth_ablation(config)
        elif canonical_name == "no_lrn":
            model = self.build_no_lrn(config)
        elif canonical_name == "non_overlapping_pooling":
            model = self.build_non_overlapping_pooling(config)
        else:
            model = self.build_no_dropout(config)

        if canonical_name == "two_gpu":
            model.to(_current_distributed_device())
        return model

    def build_standard(self, args: Mapping[str, Any]) -> AlexNetCNN:
        """Build the full-width ordinary CNN."""
        config = _model_section(args)
        return AlexNetCNN(config, num_classes=_resolve_num_classes(config))

    def build_single_gpu(self, args: Mapping[str, Any]) -> SingleGPUCNN:
        """Build the half-width one-GPU comparison CNN."""
        config = _model_section(args)
        return SingleGPUCNN(config, num_classes=_resolve_num_classes(config))

    def build_two_gpu(self, args: Mapping[str, Any]) -> TwoGPUPartition:
        """Build the restricted two-GPU partition model."""
        config = _model_section(args)
        return TwoGPUPartition(config, num_classes=_resolve_num_classes(config))

    def build_six_conv(self, args: Mapping[str, Any]) -> AlexNetCNN:
        """Build a model with one additional convolution."""
        config = _model_section(args)
        _set_model_value(config, "sixth_convolution", "enabled", True)
        return AlexNetCNN(config, num_classes=_resolve_num_classes(config))

    def build_depth_ablation(self, args: Mapping[str, Any]) -> AlexNetCNN:
        """Build a model with one convolution removed.

        The generated CNN implementation currently exposes the removal flag
        as part of the architecture configuration.  The flag is validated
        here and passed through unchanged so that the model implementation can
        apply the corresponding downstream dimension rebuild.
        """
        config = _model_section(args)
        model = config.get("model", {})
        removed = model.get("removed_conv_layer") if isinstance(model, Mapping) else None
        if removed is None:
            raise ValueError(
                "depth_ablation requires model.removed_conv_layer to be set"
            )
        try:
            removed_index = int(removed)
        except (TypeError, ValueError) as exc:
            raise ValueError("removed convolution index must be an integer") from exc
        if removed_index < 1 or removed_index > 5:
            raise ValueError("removed convolution index must be in 1..5")
        _set_model_value(config, "removed_conv_layer", "value", removed_index)
        return AlexNetCNN(config, num_classes=_resolve_num_classes(config))

    def build_no_lrn(self, args: Mapping[str, Any]) -> AlexNetCNN:
        """Build the full architecture with LRN disabled."""
        config = _model_section(args)
        _set_model_value(config, "local_response_normalization", "enabled", False)
        return AlexNetCNN(config, num_classes=_resolve_num_classes(config))

    def build_non_overlapping_pooling(self, args: Mapping[str, Any]) -> AlexNetCNN:
        """Build the full architecture with 2-by-2, stride-2 pooling."""
        config = _model_section(args)
        _set_model_value(config, "pooling", "window", 2)
        _set_model_value(config, "pooling", "stride", 2)
        return AlexNetCNN(config, num_classes=_resolve_num_classes(config))

    def build_no_dropout(self, args: Mapping[str, Any]) -> AlexNetCNN:
        """Build the full architecture without dropout."""
        config = _model_section(args)
        _set_model_value(config, "dropout", "probability", 0.0)
        return AlexNetCNN(config, num_classes=_resolve_num_classes(config))


def _merge_config(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    """Deep-merge configuration mappings without mutating either input."""
    result = _deep_copy_mapping(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = _merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def build_model(args: Mapping[str, Any]) -> nn.Module:
    """Functional entry point corresponding to :meth:`ModelFactory.build`."""
    return ModelFactory(args).build()


def model_factory(args: Mapping[str, Any]) -> ModelFactory:
    """Construct a factory containing a private copy of ``args``."""
    return ModelFactory(args)


def extract_model_config(args: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copied model-only configuration.

    The returned mapping contains the model architecture plus the distributed
    and initialization settings needed by the model implementations.
    """
    source = _deep_copy_mapping(args)
    model = source.get("model", source)
    if not isinstance(model, Mapping):
        raise TypeError("configuration['model'] must be a mapping")

    extracted: dict[str, Any] = {
        "model": deepcopy(dict(model)),
        "num_classes": int(model.get("num_classes", source.get("num_classes", 1000))),
        "initialization": deepcopy(
            source.get(
                "initialization",
                {
                    "weights": {"mean": 0.0, "std": 0.01},
                    "biases": {
                        "conv1": 0.0,
                        "conv2": 1.0,
                        "conv3": 0.0,
                        "conv4": 1.0,
                        "conv5": 1.0,
                        "fc1": 1.0,
                        "fc2": 1.0,
                        "fc3": 0.0,
                        "output": 0.0,
                    },
                },
            )
        ),
        "distributed": deepcopy(source.get("distributed", {})),
    }
    return extracted


def describe_model(model: nn.Module) -> dict[str, Any]:
    """Return a serializable description of a constructed model."""
    metadata = _architecture_metadata(model)
    parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "model_class": model.__class__.__name__,
        "trainable_parameters": int(parameters),
        "weighted_layers": int(_weighted_layer_count(model)),
        "num_classes": _output_class_count(model),
        "device": str(next(model.parameters()).device)
        if any(True for _ in model.parameters())
        else "cpu",
        "architecture": metadata,
    }


def validate_model(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 224, 224),
) -> dict[str, Any]:
    """Run a no-gradient forward pass and validate model outputs."""
    if len(input_shape) != 4:
        raise ValueError("input_shape must contain four values (N, C, H, W)")
    if input_shape[1] != 3:
        raise ValueError("the model requires exactly three input channels")

    device = next(model.parameters()).device
    sample = torch.zeros(input_shape, device=device, dtype=torch.float32)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(sample)
    finally:
        model.train(was_training)

    logits, features = _model_output(output)
    expected_logits = (input_shape[0], _output_class_count(model))
    expected_features = (input_shape[0], 4096)

    if tuple(logits.shape) != expected_logits:
        raise ValueError(
            f"expected logits shape {expected_logits}, got {tuple(logits.shape)}"
        )
    if tuple(features.shape) != expected_features:
        raise ValueError(
            f"expected feature shape {expected_features}, got {tuple(features.shape)}"
        )
    if not torch.isfinite(logits).all():
        raise ValueError("model logits contain NaN or infinity")
    if not torch.isfinite(features).all():
        raise ValueError("model features contain NaN or infinity")

    return {
        "input_shape": tuple(input_shape),
        "logits_shape": tuple(logits.shape),
        "features_shape": tuple(features.shape),
        "finite": True,
        "model": describe_model(model),
    }