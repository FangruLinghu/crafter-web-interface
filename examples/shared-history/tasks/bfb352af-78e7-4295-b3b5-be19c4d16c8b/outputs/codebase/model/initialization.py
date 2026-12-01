## model/initialization.py
"""Initialization utilities for the AlexNet reconstruction.

The initialization policy follows the paper's reconstruction:

* convolution and fully-connected weights are sampled from
  ``N(0, 0.01^2)``;
* selected layers use a constant positive bias to provide positive
  pre-activation values;
* all other recognized layers use a zero bias.

The semantic layer names used by the paper are ``conv1`` through ``conv5``
and ``fc1`` through ``fc3``.  Names used by split or nested model
implementations, such as ``conv2_gpu0`` and ``features.conv3``, are mapped
back to these semantic names during model-wide initialization.
"""

import math
from dataclasses import dataclass, field
from typing import Mapping

import torch
from torch import nn


@dataclass
class InitializationConfig:
    """Configuration for AlexNet parameter initialization.

    Attributes:
        weight_mean: Mean of the normal distribution used for weights.
        weight_std: Standard deviation of the normal distribution used for
            weights.
        bias_values: Optional overrides for the semantic layer bias values.
            Entries replace the corresponding paper defaults.  When a mapping
            is supplied, unspecified entries retain their paper defaults so
            that partial overrides are supported.
    """

    weight_mean: float = 0.0
    weight_std: float = 0.01
    bias_values: Mapping[str, float] = field(
        default_factory=lambda: {
            "conv1": 0.0,
            "conv2": 1.0,
            "conv3": 0.0,
            "conv4": 1.0,
            "conv5": 1.0,
            "fc1": 1.0,
            "fc2": 1.0,
            "fc3": 0.0,
        }
    )


class AlexNetInitializer:
    """Centralized implementation of the paper's initialization policy."""

    _PAPER_BIAS_VALUES: dict[str, float] = {
        "conv1": 0.0,
        "conv2": 1.0,
        "conv3": 0.0,
        "conv4": 1.0,
        "conv5": 1.0,
        "fc1": 1.0,
        "fc2": 1.0,
        "fc3": 0.0,
    }

    _SEMANTIC_LAYER_NAMES = frozenset(_PAPER_BIAS_VALUES)

    def __init__(self, config: InitializationConfig | None = None) -> None:
        """Create an initializer.

        Args:
            config: Optional initialization configuration.  If omitted, the
                paper's weight and bias defaults are used.
        """
        if config is None:
            config = InitializationConfig()

        self.config = config
        self.weight_mean = float(config.weight_mean)
        self.weight_std = float(config.weight_std)

        if self.weight_std < 0.0:
            raise ValueError("weight_std must be non-negative.")

        configured_biases = dict(config.bias_values or {})
        bias_values = dict(self._PAPER_BIAS_VALUES)
        bias_values.update(configured_biases)

        for layer_name, value in bias_values.items():
            if layer_name not in self._SEMANTIC_LAYER_NAMES:
                raise ValueError(f"Unknown semantic layer name: {layer_name!r}.")
            bias_values[layer_name] = float(value)

        self.bias_values = bias_values

    def initialize_weights(self, module: nn.Module) -> None:
        """Initialize convolution or linear weights with a Gaussian draw.

        Biases are intentionally not initialized here because their values
        depend on the semantic layer name.

        Args:
            module: The module whose weights should be initialized.
        """
        if not isinstance(module, (nn.Conv2d, nn.Linear)):
            return

        if module.weight is None:
            raise ValueError(
                f"{type(module).__name__} does not have a weight parameter."
            )

        nn.init.normal_(
            module.weight,
            mean=self.weight_mean,
            std=self.weight_std,
        )

    def initialize_bias(self, module: nn.Module, layer_name: str) -> None:
        """Initialize a module's bias using its semantic layer name.

        Args:
            module: A module expected to expose a ``bias`` parameter.
            layer_name: The semantic layer name, such as ``conv2`` or ``fc1``.

        Raises:
            ValueError: If the module has no bias or the layer name is not a
                recognized semantic layer.
            KeyError: If the semantic layer is not present in the configured
                bias mapping.
        """
        bias = getattr(module, "bias", None)
        if bias is None:
            raise ValueError(
                f"{type(module).__name__} does not have a bias parameter."
            )

        normalized_name = self._normalize_layer_name(layer_name)
        if normalized_name not in self._SEMANTIC_LAYER_NAMES:
            raise ValueError(f"Unknown semantic layer name: {layer_name!r}.")

        if normalized_name not in self.bias_values:
            raise KeyError(
                f"No bias value configured for semantic layer "
                f"{normalized_name!r}."
            )

        with torch.no_grad():
            bias.fill_(self.bias_values[normalized_name])

    def initialize_model(self, model: nn.Module) -> None:
        """Initialize all convolution and linear layers in ``model``.

        Named modules are visited in definition order.  Shared parameters are
        initialized only once.  Modules whose semantic layer cannot be
        identified retain their default bias while still receiving the
        required Gaussian weight initialization.

        Args:
            model: The fully constructed model to initialize.
        """
        initialized_parameters: set[int] = set()

        for module_name, module in model.named_modules():
            if not isinstance(module, (nn.Conv2d, nn.Linear)):
                continue

            weight = module.weight
            if weight is not None and id(weight) not in initialized_parameters:
                self.initialize_weights(module)
                initialized_parameters.add(id(weight))

            semantic_name = self._semantic_name_from_module(module_name)
            if semantic_name is None:
                continue

            bias = getattr(module, "bias", None)
            if bias is None or id(bias) in initialized_parameters:
                continue

            self.initialize_bias(module, semantic_name)
            initialized_parameters.add(id(bias))

    @staticmethod
    def _normalize_layer_name(layer_name: str) -> str:
        """Return the canonical semantic name for a layer identifier."""
        name = layer_name.lower().strip()
        for prefix in ("features.", "layers.", "model."):
            if name.startswith(prefix):
                name = name[len(prefix) :]

        for semantic_name in (
            "conv1",
            "conv2",
            "conv3",
            "conv4",
            "conv5",
            "fc1",
            "fc2",
            "fc3",
        ):
            if name == semantic_name:
                return semantic_name

            # Handles names such as conv2_gpu0, conv2.gpu0, and
            # conv2_branch1 while preserving the semantic parent layer.
            if name.startswith(semantic_name + "_") or name.startswith(
                semantic_name + "."
            ):
                return semantic_name

        return name

    @classmethod
    def _semantic_name_from_module(cls, module_name: str) -> str | None:
        """Map a model module path to a recognized semantic layer name."""
        normalized = cls._normalize_layer_name(module_name)
        if normalized in cls._SEMANTIC_LAYER_NAMES:
            return normalized
        return None


def initialize_alexnet(
    model: nn.Module,
    config: InitializationConfig | None = None,
) -> nn.Module:
    """Initialize a model using the AlexNet initialization policy.

    This function must be called after all convolution and linear layers have
    been constructed and before optimizer state is created.

    Args:
        model: The model to initialize.
        config: Optional initialization configuration.

    Returns:
        The initialized model, allowing fluent use.
    """
    initializer = AlexNetInitializer(config)
    initializer.initialize_model(model)
    return model


def initialize_layer(
    module: nn.Module,
    layer_name: str,
    config: InitializationConfig | None = None,
) -> nn.Module:
    """Initialize one convolution or linear layer.

    Args:
        module: The convolution or linear module to initialize.
        layer_name: The semantic layer name, such as ``conv2`` or ``fc1``.
        config: Optional initialization configuration.

    Returns:
        The initialized module.

    Raises:
        ValueError: If the module is not a convolution or linear layer, does
            not have a bias, or the semantic layer name is invalid.
    """
    if not isinstance(module, (nn.Conv2d, nn.Linear)):
        raise ValueError(
            "initialize_layer expects an nn.Conv2d or nn.Linear module."
        )

    initializer = AlexNetInitializer(config)
    initializer.initialize_weights(module)
    initializer.initialize_bias(module, layer_name)
    return module