## model/activations.py
"""Configurable neuron nonlinearities for the CNN architectures.

The paper compares three neuron activation functions:

* Rectified Linear Unit (ReLU):  ``f(x) = max(0, x)``
* Hyperbolic tangent (tanh):     ``f(x) = tanh(x)``
* Logistic sigmoid:             ``f(x) = 1 / (1 + exp(-x))``

All activations are pointwise and therefore preserve the shape of their
input exactly.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor, nn

__all__ = [
    "Activation",
    "ReLU",
    "Tanh",
    "LogisticSigmoid",
    "get_activation",
    "activation_function",
]


class Activation(nn.Module):
    """Abstract base class for configurable neuron nonlinearities.

    The base class intentionally stores no paper-defined numerical
    hyperparameters: the activation family itself is selected by the
    model factory from the resolved configuration.
    """

    def __init__(self, args: object | None = None) -> None:
        super().__init__()
        self.args = args

    def forward(self, x: Tensor) -> Tensor:
        """Apply the selected pointwise nonlinearity.

        Args:
            x: Input tensor of shape ``[B, ...]``.

        Returns:
            Tensor of the same shape as ``x``.
        """
        raise NotImplementedError(
            "Activation subclasses must implement the pointwise nonlinearity."
        )


class ReLU(Activation):
    """Rectified Linear Unit: ``f(x) = max(0, x)``.

    ``inplace=False`` is used by default so that the activation remains
    autograd-safe when activations are reused or extracted for analysis.
    """

    def __init__(self, args: object | None = None) -> None:
        super().__init__(args)
        self.inplace = False
        self._impl = nn.ReLU(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        """Apply ``f(x) = max(0, x)``.

        Args:
            x: Input tensor of shape ``[B, ...]``.

        Returns:
            Tensor with identical shape to ``x``; negative values are
            mapped to zero and non-negative values pass through unchanged.
        """
        return self._impl(x)


class Tanh(Activation):
    """Saturating hyperbolic tangent activation: ``f(x) = tanh(x)``."""

    def __init__(self, args: object | None = None) -> None:
        super().__init__(args)
        self._impl = nn.Tanh()

    def forward(self, x: Tensor) -> Tensor:
        """Apply ``f(x) = tanh(x)``.

        Args:
            x: Input tensor of shape ``[B, ...]``.

        Returns:
            Tensor with identical shape to ``x``.
        """
        return self._impl(x)


class LogisticSigmoid(Activation):
    """Logistic sigmoid activation: ``f(x) = 1 / (1 + exp(-x))``."""

    def __init__(self, args: object | None = None) -> None:
        super().__init__(args)
        self._impl = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        """Apply ``f(x) = 1 / (1 + exp(-x))``.

        Args:
            x: Input tensor of shape ``[B, ...]``.

        Returns:
            Tensor with identical shape to ``x``.
        """
        return self._impl(x)


_ACTIVATION_CLASSES: dict[str, type[Activation]] = {
    "relu": ReLU,
    "tanh": Tanh,
    "sigmoid": LogisticSigmoid,
    "logistic_sigmoid": LogisticSigmoid,
}


def get_activation(name: str, args: object | None = None) -> Activation:
    """Resolve an activation module by name.

    Args:
        name: One of ``"relu"``, ``"tanh"``, ``"sigmoid"`` or
            ``"logistic_sigmoid"``.
        args: Optional opaque configuration payload forwarded to the
            activation constructor.

    Returns:
        The corresponding :class:`Activation` instance.

    Raises:
        ValueError: If ``name`` is not a supported activation.
    """
    key = str(name).strip().lower()
    if key not in _ACTIVATION_CLASSES:
        raise ValueError(
            f"Unsupported activation '{name}'. Supported activations are: "
            f"{sorted(_ACTIVATION_CLASSES)}."
        )
    return _ACTIVATION_CLASSES[key](args)


def activation_function(name: str) -> Callable[[Tensor], Tensor]:
    """Return a pure functional equivalent of :func:`get_activation`.

    Args:
        name: One of ``"relu"``, ``"tanh"``, ``"sigmoid"`` or
            ``"logistic_sigmoid"``.

    Returns:
        A callable mapping a tensor to its pointwise activation.

    Raises:
        ValueError: If ``name`` is not a supported activation.
    """
    key = str(name).strip().lower()
    if key == "relu":
        return torch.relu
    if key == "tanh":
        return torch.tanh
    if key in ("sigmoid", "logistic_sigmoid"):
        return torch.sigmoid
    raise ValueError(
        f"Unsupported activation '{name}'. Supported activations are: "
        f"{sorted(_ACTIVATION_CLASSES)}."
    )