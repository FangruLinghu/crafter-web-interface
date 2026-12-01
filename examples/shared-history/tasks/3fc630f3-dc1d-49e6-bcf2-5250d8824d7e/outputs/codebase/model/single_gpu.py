## model/single_gpu.py
"""Single-GPU comparison model for the ImageNet CNN ablation.

The paper's single-GPU comparison uses approximately half as many
convolutional kernels in every convolutional layer.  This module reuses the
canonical CNN implementation from :mod:`model.cnn` while overriding the
channel geometry before the parent model is constructed.

The resulting architecture still contains eight weight-bearing layers:

* Conv1--Conv5
* FC1
* FC2
* Output projection

The output projection is followed by a non-weighted softmax operation.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from torch import Tensor

from model.cnn import AlexNetCNN, build_cnn

__all__ = [
    "SingleGPUAlexNetCNN",
    "build_single_gpu",
    "build_single_gpu_cnn",
]


class SingleGPUAlexNetCNN(AlexNetCNN):
    """AlexNet-style CNN with half-width convolutional layers.

    The channel counts are fixed to the comparison configuration described
    in the paper:

    ``48, 128, 192, 192, 128``

    for Conv1 through Conv5, respectively.  The fully connected layers and
    output projection remain unchanged, including the 4096-dimensional final
    hidden representation used for nearest-neighbor retrieval.
    """

    CONV1_CHANNELS = 48
    CONV2_CHANNELS = 128
    CONV3_CHANNELS = 192
    CONV4_CHANNELS = 192
    CONV5_CHANNELS = 128

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        num_classes: int | None = None,
    ) -> None:
        super().__init__(
            self._single_gpu_config(config),
            num_classes=num_classes,
        )

    @classmethod
    def _single_gpu_config(
        cls,
        config: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Return a copy of ``config`` with the single-GPU geometry applied.

        The input mapping is never mutated.  Existing convolution settings
        are replaced only for the five comparison layers; unrelated model
        options such as activation, LRN, pooling, dropout, initialization,
        and sixth-convolution settings are inherited unchanged.
        """
        resolved: dict[str, Any] = deepcopy(dict(config or {}))
        model = resolved.get("model", resolved)
        if not isinstance(model, Mapping):
            raise TypeError("model configuration must be a mapping")

        model = dict(model)
        model["convolution"] = {
            **dict(model.get("convolution", {})),
            "output_channels": cls.CONV1_CHANNELS,
            "in_channels": 3,
        }
        model["conv2"] = {
            **dict(model.get("conv2", {})),
            "output_channels": cls.CONV2_CHANNELS,
            "in_channels": cls.CONV1_CHANNELS,
        }
        model["conv3"] = {
            **dict(model.get("conv3", {})),
            "output_channels": cls.CONV3_CHANNELS,
            "in_channels": cls.CONV2_CHANNELS,
        }
        model["conv4"] = {
            **dict(model.get("conv4", {})),
            "output_channels": cls.CONV4_CHANNELS,
            "in_channels": cls.CONV3_CHANNELS,
        }
        model["conv5"] = {
            **dict(model.get("conv5", {})),
            "output_channels": cls.CONV5_CHANNELS,
            "in_channels": cls.CONV4_CHANNELS,
        }
        resolved["model"] = model
        return resolved

    def forward_features(self, x: Tensor) -> Tensor:
        """Return the final 4096-dimensional hidden representation."""
        return super().forward_features(x)

    def architecture_metadata(self) -> dict[str, Any]:
        """Return architecture metadata for reproducibility and checkpoints."""
        metadata = super().architecture_metadata()
        metadata.update(
            {
                "model_variant": "single_gpu",
                "weighted_layers": 8,
                "num_convolution_layers": 5
                + (1 if self.sixth_conv is not None else 0),
                "num_fully_connected_layers": 3,
                "convolution_channels": [
                    self.CONV1_CHANNELS,
                    self.CONV2_CHANNELS,
                    self.CONV3_CHANNELS,
                    self.CONV4_CHANNELS,
                    self.CONV5_CHANNELS,
                ],
            }
        )
        return metadata


def build_single_gpu(
    config: Mapping[str, Any] | None = None,
    *,
    num_classes: int | None = None,
) -> SingleGPUAlexNetCNN:
    """Construct the single-GPU comparison CNN."""
    return SingleGPUAlexNetCNN(config, num_classes=num_classes)


def build_single_gpu_cnn(
    config: Mapping[str, Any] | None = None,
    *,
    num_classes: int | None = None,
) -> SingleGPUAlexNetCNN:
    """Compatibility alias for :func:`build_single_gpu`."""
    return build_single_gpu(config, num_classes=num_classes)