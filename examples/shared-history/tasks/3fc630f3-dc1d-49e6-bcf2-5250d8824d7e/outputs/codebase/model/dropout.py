## model/dropout.py
"""Dropout implementations following the paper's masking convention."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class PaperDropout(nn.Module):
    """Apply plain Bernoulli masking during training and fixed inference scaling.

    During training, each activation is independently retained with probability
    ``1 - p`` and is otherwise set to zero. Unlike inverted dropout, the
    retained activations are not rescaled. During inference, every activation is
    used and the result is multiplied by 0.5, as specified by the paper.
    """

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        probability = float(p)
        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"Dropout probability must be in [0.0, 1.0], got {probability}."
            )
        self.p = probability

    def forward(self, x: Tensor) -> Tensor:
        """Apply dropout to the final dimension of ``x``.

        Args:
            x: Input activations whose final dimension indexes independently
                droppable hidden neurons.

        Returns:
            Activations with the same shape and dtype as ``x``.
        """
        if self.training:
            mask = dropout_mask(x, p=self.p, training=True)
            return x * mask
        return x * 0.5

    def extra_repr(self) -> str:
        """Return a concise representation for module inspection."""
        return f"p={self.p}, inference_scale=0.5"


class NoDropout(nn.Module):
    """Dropout ablation that leaves activations unchanged."""

    def forward(self, x: Tensor) -> Tensor:
        """Return ``x`` unchanged."""
        return x


def build_dropout(p: float) -> PaperDropout | NoDropout:
    """Construct the appropriate dropout module for a probability.

    A probability of exactly zero selects the no-dropout ablation. All other
    valid probabilities use the paper's plain-masking implementation.
    """
    probability = float(p)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(
            f"Dropout probability must be in [0.0, 1.0], got {probability}."
        )
    if probability == 0.0:
        return NoDropout()
    return PaperDropout(probability)


def dropout_mask(
    input: Tensor,
    p: float,
    training: bool,
) -> Tensor:
    """Generate a Bernoulli dropout mask matching ``input`` in shape and dtype.

    During training, entries are sampled independently from a Bernoulli
    distribution with success probability ``1 - p``. During inference, the
    returned mask contains ones.
    """
    probability = float(p)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(
            f"Dropout probability must be in [0.0, 1.0], got {probability}."
        )

    if not training:
        return torch.ones_like(input)

    random_values = torch.rand(
        input.shape,
        device=input.device,
        dtype=torch.float32,
    )
    mask = random_values < (1.0 - probability)
    return mask.to(dtype=input.dtype)