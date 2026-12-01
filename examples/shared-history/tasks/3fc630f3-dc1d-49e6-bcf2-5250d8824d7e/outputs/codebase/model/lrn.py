## model/lrn.py
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def local_response_normalization(
    x: Tensor,
    size: int = 5,
    alpha: float = 1.0e-4,
    beta: float = 0.75,
    k: float = 2.0,
) -> Tensor:
    """Apply local response normalization to an NCHW feature tensor.

    For each channel ``i`` and spatial position, the normalization denominator
    contains the sum of squared activations from the clipped channel interval

    ``[max(0, i - floor(size / 2)), min(C - 1, i + floor(size / 2))]``.

    The implementation uses explicit channel-wise slicing so that boundary
    channels are normalized using only valid neighboring maps.
    """
    if x.ndim != 4:
        raise ValueError(
            "Local response normalization expects a 4D NCHW tensor, "
            f"but received shape {tuple(x.shape)}."
        )
    if size < 1:
        raise ValueError(f"size must be at least 1, but received {size}.")
    if alpha < 0:
        raise ValueError(f"alpha must be nonnegative, but received {alpha}.")
    if k <= 0:
        raise ValueError(f"k must be positive, but received {k}.")

    channel_count = x.shape[1]
    if channel_count == 0:
        return x

    radius = size // 2
    output = torch.empty_like(x)

    for channel_index in range(channel_count):
        start = max(0, channel_index - radius)
        end = min(channel_count, channel_index + radius + 1)
        neighbor_sum = x[:, start:end].square().sum(dim=1, keepdim=True)
        denominator = (k + alpha * neighbor_sum).pow(beta)
        output[:, channel_index:channel_index + 1] = (
            x[:, channel_index:channel_index + 1] / denominator
        )

    return output


class LocalResponseNormalization(nn.Module):
    """Fixed-order local response normalization module.

    The canonical paper configuration is ``size=5``, ``alpha=1.0e-4``,
    ``beta=0.75``, and ``k=2.0``. The module contains no trainable
    parameters.
    """

    def __init__(
        self,
        size: int = 5,
        alpha: float = 1.0e-4,
        beta: float = 0.75,
        k: float = 2.0,
    ) -> None:
        super().__init__()
        if size < 1:
            raise ValueError(f"size must be at least 1, but received {size}.")
        if alpha < 0:
            raise ValueError(f"alpha must be nonnegative, but received {alpha}.")
        if k <= 0:
            raise ValueError(f"k must be positive, but received {k}.")

        self.size = size
        self.alpha = alpha
        self.beta = beta
        self.k = k

    def forward(self, x: Tensor) -> Tensor:
        """Normalize an NCHW tensor and preserve its shape, dtype, and device."""
        return local_response_normalization(
            x,
            size=self.size,
            alpha=self.alpha,
            beta=self.beta,
            k=self.k,
        )

    def extra_repr(self) -> str:
        """Return a concise representation of the normalization parameters."""
        return (
            f"size={self.size}, alpha={self.alpha}, "
            f"beta={self.beta}, k={self.k}"
        )


class LRNStack(nn.Sequential):
    """Sequential container for explicitly ordered LRN-related modules.

    This class deliberately does not insert any normalization module itself.
    Callers must provide the desired sequence of modules.
    """

    def __init__(self, *modules: nn.Module) -> None:
        super().__init__(*modules)

    def forward(self, x: Tensor) -> Tensor:
        """Delegate execution to ``nn.Sequential``."""
        return super().forward(x)