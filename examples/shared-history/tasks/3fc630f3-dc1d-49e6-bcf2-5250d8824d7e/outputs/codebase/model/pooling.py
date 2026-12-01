## model/pooling.py
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class OverlappingMaxPool2d(nn.Module):
    """Configurable square max-pooling layer.

    The canonical AlexNet-compatible configuration uses a pooling window of
    three pixels and a stride of two pixels. The window and stride are
    independent so that the layer can also represent the non-overlapping
    ``2 x 2``/stride-2 ablation.
    """

    def __init__(
        self,
        kernel_size: int = 3,
        stride: int = 2,
        padding: int = 0,
    ) -> None:
        super().__init__()
        self.kernel_size = self._validate_positive_int(
            kernel_size, "kernel_size"
        )
        self.stride = self._validate_positive_int(stride, "stride")
        self.padding = self._validate_nonnegative_int(padding, "padding")

        if self.padding > self.kernel_size // 2:
            raise ValueError(
                "padding must not exceed kernel_size // 2; "
                f"got padding={self.padding}, kernel_size={self.kernel_size}"
            )

    @staticmethod
    def _validate_positive_int(value: int, name: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer; got {value!r}")
        if value <= 0:
            raise ValueError(f"{name} must be positive; got {value}")
        return value

    @staticmethod
    def _validate_nonnegative_int(value: int, name: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer; got {value!r}")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative; got {value}")
        return value

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(
                "OverlappingMaxPool2d expects a tensor with shape "
                f"[B, C, H, W]; got shape {tuple(x.shape)}"
            )

        return F.max_pool2d(
            x,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
        )

    def extra_repr(self) -> str:
        return (
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}"
        )


class NonOverlappingMaxPool2d(OverlappingMaxPool2d):
    """Non-overlapping square max-pooling layer.

    This pooling variant uses a ``2 x 2`` window with stride two. Under the
    compatible AlexNet geometry it preserves the output dimensions of the
    canonical overlapping ``3 x 3``/stride-2 configuration.
    """

    def __init__(
        self,
        kernel_size: int = 2,
        stride: int = 2,
        padding: int = 0,
    ) -> None:
        super().__init__(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )


def build_pooling(
    window_size: int,
    stride: int,
    padding: int = 0,
) -> OverlappingMaxPool2d:
    """Build a pooling layer from resolved configuration values.

    Args:
        window_size: Size of the square pooling neighborhood.
        stride: Spacing between neighboring pooling units.
        padding: Number of implicit zero-padding pixels on each spatial side.

    Returns:
        A configured overlapping max-pooling module.

    Raises:
        ValueError: If the requested geometry is invalid.
    """
    return OverlappingMaxPool2d(
        kernel_size=window_size,
        stride=stride,
        padding=padding,
    )


def pool_output_shape(
    input_size: tuple[int, int],
    kernel_size: int,
    stride: int,
    padding: int = 0,
) -> tuple[int, int]:
    """Return the spatial output shape of a square max-pooling operation.

    The output dimensions follow:

    ``floor((input + 2 * padding - kernel_size) / stride) + 1``
    """
    if not isinstance(input_size, (tuple, list)) or len(input_size) != 2:
        raise ValueError(
            "input_size must contain exactly two dimensions; "
            f"got {input_size!r}"
        )

    height, width = input_size
    if (
        not isinstance(height, int)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or isinstance(width, bool)
    ):
        raise ValueError("input_size dimensions must be integers")
    if height <= 0 or width <= 0:
        raise ValueError(
            "input_size dimensions must be positive; "
            f"got {(height, width)}"
        )

    if not isinstance(kernel_size, int) or isinstance(kernel_size, bool):
        raise ValueError("kernel_size must be an integer")
    if kernel_size <= 0:
        raise ValueError(
            f"kernel_size must be positive; got {kernel_size}"
        )

    if not isinstance(stride, int) or isinstance(stride, bool):
        raise ValueError("stride must be an integer")
    if stride <= 0:
        raise ValueError(f"stride must be positive; got {stride}")

    if not isinstance(padding, int) or isinstance(padding, bool):
        raise ValueError("padding must be an integer")
    if padding < 0:
        raise ValueError(f"padding must be nonnegative; got {padding}")
    if padding > kernel_size // 2:
        raise ValueError(
            "padding must not exceed kernel_size // 2; "
            f"got padding={padding}, kernel_size={kernel_size}"
        )

    height_out = (height + 2 * padding - kernel_size) // stride + 1
    width_out = (width + 2 * padding - kernel_size) // stride + 1
    return height_out, width_out