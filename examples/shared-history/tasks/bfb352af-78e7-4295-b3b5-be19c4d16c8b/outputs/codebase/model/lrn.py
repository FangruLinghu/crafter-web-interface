## model/lrn.py
"""Channel-wise local response normalization.

This module implements the brightness-normalization operation used in the
AlexNet paper.  Local response normalization is channel-local and does not
subtract any local or channel-wise mean.
"""

import torch
from torch import nn
from torch.nn import functional as F


class LocalResponseNorm(nn.Module):
    """Apply local response normalization to a four-dimensional tensor.

    For an input tensor of shape ``[B, C, H, W]``, the response at channel
    ``i`` is computed as::

        b[i] = a[i] / (
            k + alpha * sum(a[j] ** 2)
        ) ** beta

    where the channel neighborhood is
    ``[max(0, i - size // 2), min(C - 1, i + size // 2)]``.
    """

    def __init__(
        self,
        size: int = 5,
        alpha: float = 1e-4,
        beta: float = 0.75,
        k: float = 2.0,
    ):
        super().__init__()

        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}")
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if k <= 0:
            raise ValueError(f"k must be > 0, got {k}")

        self.size = float(size)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.k = float(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize each channel using neighboring channel responses.

        Args:
            x: Input tensor with shape ``[B, C, H, W]``.

        Returns:
            Tensor with the same shape as ``x``.
        """
        if x.ndim != 4:
            raise ValueError(
                "LocalResponseNorm expects a four-dimensional tensor "
                f"with shape [B, C, H, W], got {tuple(x.shape)}"
            )

        return local_response_norm(
            x,
            size=int(self.size),
            alpha=self.alpha,
            beta=self.beta,
            k=self.k,
        )


class LRN(LocalResponseNorm):
    """Backward-compatible alias for :class:`LocalResponseNorm`."""

    def __init__(
        self,
        size: int = 5,
        alpha: float = 1e-4,
        beta: float = 0.75,
        k: float = 2.0,
    ):
        super().__init__(
            size=size,
            alpha=alpha,
            beta=beta,
            k=k,
        )


def local_response_norm(
    x: torch.Tensor,
    size: int = 5,
    alpha: float = 1e-4,
    beta: float = 0.75,
    k: float = 2.0,
) -> torch.Tensor:
    """Apply the paper's channel-wise local response normalization.

    The implementation follows the boundary semantics of the paper formula
    exactly.  In particular, the neighborhood is inclusive at both ends and
    is clipped to the available channel range.

    Args:
        x: Input tensor with shape ``[B, C, H, W]``.
        size: Number of neighboring channels used for normalization.
        alpha: Multiplicative scaling coefficient.
        beta: Normalization exponent.
        k: Additive constant in the denominator.

    Returns:
        Normalized tensor with shape ``[B, C, H, W]``.
    """
    if x.ndim != 4:
        raise ValueError(
            "local_response_norm expects a four-dimensional tensor "
            f"with shape [B, C, H, W], got {tuple(x.shape)}"
        )
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size}")
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")

    channel_count = x.shape[1]
    radius = size // 2
    squared = x.square()
    outputs = []

    for channel in range(channel_count):
        start = max(0, channel - radius)
        end = min(channel_count - 1, channel + radius)

        square_sum = squared[:, start : end + 1].sum(dim=1)
        denominator = (k + alpha * square_sum).pow(beta)
        outputs.append(x[:, channel] / denominator)

    return torch.stack(outputs, dim=1)


# Additional compatibility name used by some external callers.
LocalResponseNormalization = LocalResponseNorm