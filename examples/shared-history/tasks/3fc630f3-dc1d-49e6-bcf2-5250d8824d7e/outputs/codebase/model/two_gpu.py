## model/two_gpu.py
"""Restricted two-GPU AlexNet model.

The paper's architecture is not a conventional data-parallel replica.  Instead,
feature maps are partitioned between two devices and communication is performed
only at the prescribed boundaries:

* Conv1 is split into two groups of 48 kernels.
* Conv2 consumes only the Conv1 maps on the same device.
* Conv3 consumes the Conv2 maps from both devices.
* Conv4 and Conv5 consume only local Conv3 maps.
* The fully connected layers consume the concatenation of both Conv5 outputs.

When distributed training is not active, the class provides a numerically
equivalent single-process reference implementation with the complete channel
counts.  This makes the model usable for unit tests and for evaluating a
single-process checkpoint.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch import Tensor, nn

from model.activations import get_activation
from model.dropout import build_dropout
from model.lrn import LocalResponseNormalization
from model.pooling import OverlappingMaxPool2d

__all__ = [
    "TwoGPUAlexNetCNN",
    "AlexNetTwoGPU",
    "TwoGPUCNN",
    "build_two_gpu",
    "build_two_gpu_cnn",
]


class TwoGPUAlexNetCNN(nn.Module):
    """AlexNet CNN with the paper's restricted two-device connectivity.

    The module returns the same dictionary as :class:`model.cnn.AlexNetCNN`::

        {"logits": Tensor[B, num_classes], "features": Tensor[B, 4096]}

    In a two-process run, each process owns a disjoint subset of the Conv1,
    Conv2, Conv3, Conv4, and Conv5 output maps.  The local Conv3 layer sees
    the concatenation of Conv2 maps from both ranks, and the local fully
    connected stack sees the concatenation of Conv5 maps from both ranks.
    """

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        num_classes: int | None = None,
    ) -> None:
        super().__init__()
        self.config: dict[str, Any] = dict(config or {})
        model_config = self.config.get("model", self.config)
        if not isinstance(model_config, Mapping):
            raise TypeError("model configuration must be a mapping")

        self.num_classes = int(
            num_classes
            if num_classes is not None
            else self.config.get(
                "num_classes", model_config.get("num_classes", 1000)
            )
        )
        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive")

        self.rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.world_size = (
            dist.get_world_size()
            if dist.is_available() and dist.is_initialized()
            else 1
        )
        if self.world_size not in (1, 2):
            raise ValueError(
                "The restricted two-GPU model supports one or two processes; "
                f"received world size {self.world_size}."
            )

        activation_config = model_config.get("activation", {})
        activation_name = (
            str(activation_config.get("name", "relu"))
            if isinstance(activation_config, Mapping)
            else str(activation_config)
        )
        self.activation_name = activation_name
        self.activation = get_activation(activation_name)

        self._build_convolutional_layers(model_config)
        self._build_classifier(model_config)
        self._initialize_weights()

    @staticmethod
    def _kernel_pair(value: Any) -> tuple[int, int]:
        if isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise ValueError("kernel_size must contain two values")
            return int(value[0]), int(value[1])
        return int(value), int(value)

    def _layer_config(
        self,
        model_config: Mapping[str, Any],
        name: str,
        default_out: int,
        default_in: int,
        default_kernel: int,
        default_stride: int,
        default_padding: int,
    ) -> dict[str, Any]:
        raw = model_config.get(name, {})
        if not isinstance(raw, Mapping):
            raise TypeError(f"model.{name} must be a mapping")
        kernel = self._kernel_pair(raw.get("kernel_size", default_kernel))
        return {
            "in_channels": int(raw.get("in_channels", default_in)),
            "out_channels": int(raw.get("output_channels", default_out)),
            "kernel_size": kernel,
            "stride": int(raw.get("stride", default_stride)),
            "padding": int(raw.get("padding", default_padding)),
        }

    def _build_convolutional_layers(self, model_config: Mapping[str, Any]) -> None:
        conv1 = self._layer_config(model_config, "convolution", 96, 3, 11, 4, 0)
        conv2 = self._layer_config(model_config, "conv2", 256, 48, 5, 1, 2)
        conv3 = self._layer_config(model_config, "conv3", 384, 256, 3, 1, 1)
        conv4 = self._layer_config(model_config, "conv4", 384, 192, 3, 1, 1)
        conv5 = self._layer_config(model_config, "conv5", 256, 192, 3, 1, 1)

        if self.world_size == 1:
            self.conv1 = nn.Conv2d(**conv1)
            self.conv2 = nn.Conv2d(**conv2)
            self.conv3 = nn.Conv2d(**conv3)
            self.conv4 = nn.Conv2d(**conv4)
            self.conv5 = nn.Conv2d(**conv5)
            self.local_conv1_channels = conv1["out_channels"]
            self.local_conv2_channels = conv2["out_channels"]
            self.local_conv3_channels = conv3["out_channels"]
            self.local_conv4_channels = conv4["out_channels"]
            self.local_conv5_channels = conv5["out_channels"]
        else:
            if conv1["out_channels"] != 96 or conv2["out_channels"] != 256:
                raise ValueError(
                    "The restricted two-GPU partition requires 96 Conv1 and "
                    "256 Conv2 output channels."
                )
            if conv3["out_channels"] != 384:
                raise ValueError(
                    "The restricted two-GPU partition requires 384 Conv3 output channels."
                )

            self.local_conv1_channels = 48
            self.local_conv2_channels = 128
            self.local_conv3_channels = 192
            self.local_conv4_channels = 192
            self.local_conv5_channels = 128

            self.conv1 = nn.Conv2d(
                in_channels=conv1["in_channels"],
                out_channels=self.local_conv1_channels,
                kernel_size=conv1["kernel_size"],
                stride=conv1["stride"],
                padding=conv1["padding"],
            )
            self.conv2 = nn.Conv2d(
                in_channels=self.local_conv1_channels,
                out_channels=self.local_conv2_channels,
                kernel_size=conv2["kernel_size"],
                stride=conv2["stride"],
                padding=conv2["padding"],
            )
            self.conv3 = nn.Conv2d(
                in_channels=conv2["out_channels"],
                out_channels=self.local_conv3_channels,
                kernel_size=conv3["kernel_size"],
                stride=conv3["stride"],
                padding=conv3["padding"],
            )
            self.conv4 = nn.Conv2d(
                in_channels=self.local_conv3_channels,
                out_channels=self.local_conv4_channels,
                kernel_size=conv4["kernel_size"],
                stride=conv4["stride"],
                padding=conv4["padding"],
            )
            self.conv5 = nn.Conv2d(
                in_channels=self.local_conv4_channels,
                out_channels=self.local_conv5_channels,
                kernel_size=conv5["kernel_size"],
                stride=conv5["stride"],
                padding=conv5["padding"],
            )

        lrn_config = model_config.get("local_response_normalization", {})
        if not isinstance(lrn_config, Mapping):
            raise TypeError("model.local_response_normalization must be a mapping")
        self.lrn_enabled = bool(lrn_config.get("enabled", True))
        self.lrn = LocalResponseNormalization(
            size=int(lrn_config.get("n", 5)),
            alpha=float(lrn_config.get("alpha", 1.0e-4)),
            beta=float(lrn_config.get("beta", 0.75)),
            k=float(lrn_config.get("k", 2.0)),
        )

        pooling_config = model_config.get("pooling", {})
        if not isinstance(pooling_config, Mapping):
            raise TypeError("model.pooling must be a mapping")
        self.pooling = OverlappingMaxPool2d(
            kernel_size=int(pooling_config.get("window", 3)),
            stride=int(pooling_config.get("stride", 2)),
            padding=int(pooling_config.get("padding", 0)),
        )

    def _build_classifier(self, model_config: Mapping[str, Any]) -> None:
        fully_connected = model_config.get("fully_connected", {})
        if not isinstance(fully_connected, Mapping):
            raise TypeError("model.fully_connected must be a mapping")
        hidden_sizes = fully_connected.get("hidden_sizes", [4096, 4096])
        if not isinstance(hidden_sizes, (tuple, list)) or len(hidden_sizes) != 2:
            raise ValueError("model.fully_connected.hidden_sizes must contain two values")

        self.hidden_size_1 = int(hidden_sizes[0])
        self.hidden_size_2 = int(hidden_sizes[1])

        previous_training = self.training
        self.eval()
        with torch.no_grad():
            feature_dim = self._infer_feature_dim()
        self.train(previous_training)

        self.fc1 = nn.Linear(feature_dim, self.hidden_size_1)
        self.fc2 = nn.Linear(self.hidden_size_1, self.hidden_size_2)
        self.classifier = nn.Linear(self.hidden_size_2, self.num_classes)

        dropout_config = model_config.get("dropout", {})
        if not isinstance(dropout_config, Mapping):
            raise TypeError("model.dropout must be a mapping")
        self.dropout = build_dropout(float(dropout_config.get("probability", 0.5)))

    def _infer_feature_dim(self) -> int:
        with torch.no_grad():
            output = self._convolution_forward(torch.zeros(1, 3, 224, 224))
        return int(output.shape[1])

    @staticmethod
    def _all_gather_concat(tensor: Tensor) -> Tensor:
        """Gather equally sized tensors and concatenate them on channel axis."""
        if not dist.is_available() or not dist.is_initialized():
            return tensor
        gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, tensor.contiguous())
        return torch.cat(gathered, dim=1)

    def _convolution_forward(self, x: Tensor) -> Tensor:
        x = self.activation(self.conv1(x))
        if self.lrn_enabled:
            x = self.lrn(x)
        x = self.pooling(x)

        x = self.activation(self.conv2(x))
        if self.lrn_enabled:
            x = self.lrn(x)
        x = self.pooling(x)

        if self.world_size == 2:
            x = self._all_gather_concat(x)

        x = self.activation(self.conv3(x))
        x = self.activation(self.conv4(x))
        x = self.activation(self.conv5(x))
        x = self.pooling(x)

        if self.world_size == 2:
            x = self._all_gather_concat(x)

        return torch.flatten(x, 1)

    def forward_features(self, x: Tensor) -> Tensor:
        """Return the final 4096-dimensional hidden representation."""
        if x.ndim != 4:
            raise ValueError(f"Expected a 4D NCHW input tensor, got {tuple(x.shape)}")
        x = self._convolution_forward(x)
        x = self.activation(self.fc1(x))
        x = self.dropout(x)
        x = self.activation(self.fc2(x))
        x = self.dropout(x)
        return x

    def extract_features(self, x: Tensor) -> Tensor:
        """Alias for :meth:`forward_features`."""
        return self.forward_features(x)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Compute class logits and final hidden-layer features."""
        features = self.forward_features(x)
        logits = self.classifier(features)
        return {"logits": logits, "features": features}

    def _initialize_weights(self) -> None:
        initialization = self.config.get("initialization", {})
        if not isinstance(initialization, Mapping):
            initialization = {}
        weights = initialization.get("weights", {})
        if not isinstance(weights, Mapping):
            weights = {}
        mean = float(weights.get("mean", 0.0))
        std = float(weights.get("std", 0.01))
        if std < 0:
            raise ValueError("weight initialization std must be nonnegative")

        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(module.weight, mean=mean, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        biases = initialization.get("biases", {})
        if not isinstance(biases, Mapping):
            biases = {}
        named_biases = {
            "conv1": self.conv1,
            "conv2": self.conv2,
            "conv3": self.conv3,
            "conv4": self.conv4,
            "conv5": self.conv5,
            "fc1": self.fc1,
            "fc2": self.fc2,
            "fc3": self.classifier,
            "output": self.classifier,
        }
        for name, module in named_biases.items():
            value = biases.get(name, 0.0)
            if value is not None and module.bias is not None:
                with torch.no_grad():
                    module.bias.fill_(float(value))

    def architecture_metadata(self) -> dict[str, Any]:
        """Return serializable architecture and partition metadata."""
        return {
            "weighted_layers": 8,
            "num_convolution_layers": 5,
            "num_fully_connected_layers": 3,
            "feature_dimension": self.hidden_size_2,
            "num_classes": self.num_classes,
            "activation": self.activation_name,
            "dropout_probability": float(getattr(self.dropout, "p", 0.0)),
            "lrn_enabled": self.lrn_enabled,
            "pooling": {
                "window": self.pooling.kernel_size,
                "stride": self.pooling.stride,
                "padding": self.pooling.padding,
            },
            "distributed": {
                "enabled": self.world_size == 2,
                "world_size": self.world_size,
                "rank": self.rank,
                "conv1_channels_per_rank": self.local_conv1_channels,
                "conv2_channels_per_rank": self.local_conv2_channels,
                "conv3_channels_per_rank": self.local_conv3_channels,
                "conv4_channels_per_rank": self.local_conv4_channels,
                "conv5_channels_per_rank": self.local_conv5_channels,
                "cross_gpu_boundaries": [
                    "conv3_input",
                    "fc1_input",
                ],
            },
        }


AlexNetTwoGPU = TwoGPUAlexNetCNN
TwoGPUCNN = TwoGPUAlexNetCNN


def build_two_gpu(
    config: Mapping[str, Any] | None = None,
    *,
    num_classes: int | None = None,
) -> TwoGPUAlexNetCNN:
    """Construct the restricted two-GPU AlexNet model."""
    return TwoGPUAlexNetCNN(config, num_classes=num_classes)


def build_two_gpu_cnn(
    config: Mapping[str, Any] | None = None,
    *,
    num_classes: int | None = None,
) -> TwoGPUAlexNetCNN:
    """Compatibility alias for :func:`build_two_gpu`."""
    return build_two_gpu(config, num_classes=num_classes)