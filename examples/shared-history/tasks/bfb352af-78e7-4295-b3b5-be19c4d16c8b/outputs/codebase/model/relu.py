## model/relu.py
"""Activation functions used by the AlexNet reconstruction."""

from enum import Enum
from typing import Literal

import torch
from torch import nn


_ActivationName = Literal["relu", "tanh", "sigmoid"]


class ActivationType(str, Enum):
    """Identifiers for activation functions supported by the models."""

    RELU = "relu"
    TANH = "tanh"
    SIGMOID = "sigmoid"


class ReLU(nn.Module):
    """Rectified linear activation, ``f(x) = max(0, x)``."""

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        self.activation = nn.ReLU(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies ReLU elementwise without changing the input shape."""
        return self.activation(x)


class Tanh(nn.Module):
    """Hyperbolic tangent activation, ``f(x) = tanh(x)``."""

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        # Retained for interface compatibility with other activation modules.
        # ``torch.tanh`` has no meaningful in-place implementation.
        self.inplace = inplace

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies tanh elementwise without changing the input shape."""
        return torch.tanh(x)


class Sigmoid(nn.Module):
    """Logistic activation, ``f(x) = 1 / (1 + exp(-x))``."""

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        # Retained for interface compatibility with other activation modules.
        # ``torch.sigmoid`` has no meaningful in-place implementation.
        self.inplace = inplace

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies sigmoid elementwise without changing the input shape."""
        return torch.sigmoid(x)


def get_activation(
    activation: str | ActivationType,
    inplace: bool = False,
) -> nn.Module:
    """Creates a fresh activation module from a supported identifier.

    Args:
        activation: Activation name or :class:`ActivationType` member.
        inplace: Whether supported activations may modify inputs in place.

    Returns:
        A newly constructed activation module.

    Raises:
        ValueError: If ``activation`` is not supported.
    """
    if isinstance(activation, ActivationType):
        activation_name = activation.value
    elif isinstance(activation, str):
        activation_name = activation.lower()
    else:
        raise ValueError(
            "Unsupported activation "
            f"{activation!r}; expected one of 'relu', 'tanh', or 'sigmoid'."
        )

    activation_types: dict[_ActivationName, type[nn.Module]] = {
        "relu": ReLU,
        "tanh": Tanh,
        "sigmoid": Sigmoid,
    }
    try:
        activation_type = activation_types[activation_name]
    except KeyError as error:
        raise ValueError(
            f"Unsupported activation {activation!r}; expected one of "
            "'relu', 'tanh', or 'sigmoid'."
        ) from error

    return activation_type(inplace=inplace)


def relu(x: torch.Tensor) -> torch.Tensor:
    """Applies the rectified linear function elementwise."""
    return torch.relu(x)


def tanh(x: torch.Tensor) -> torch.Tensor:
    """Applies the hyperbolic tangent function elementwise."""
    return torch.tanh(x)


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Applies the logistic sigmoid function elementwise."""
    return torch.sigmoid(x)