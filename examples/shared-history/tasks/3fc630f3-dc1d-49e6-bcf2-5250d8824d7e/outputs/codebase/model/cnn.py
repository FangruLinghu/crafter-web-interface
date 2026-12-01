## model/cnn.py
"""AlexNet-style CNN used by the ImageNet reproduction experiments.

The canonical model contains five convolutional layers, two hidden fully
connected layers, and one output projection to the class vocabulary.  Thus,
it has eight weight-bearing layers.  The output projection is followed by a
non-weighted softmax operation performed by the loss or evaluator.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping, MutableMapping

import torch
from torch import Tensor, nn

from model.activations import get_activation
from model.dropout import build_dropout
from model.lrn import LocalResponseNormalization
from model.pooling import OverlappingMaxPool2d

__all__ = ["AlexNetCNN", "build_cnn"]


class AlexNetCNN(nn.Module):
    """Configurable five-convolution CNN with a three-layer FC output stack.

    The model returns a mapping containing the class logits and the final
    hidden representation.  The feature representation is the 4096-dimensional
    activation after FC2, matching the paper's nearest-neighbor retrieval
    protocol.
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
            else self.config.get("num_classes", model_config.get("num_classes", 1000))
        )
        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive")

        activation_config = model_config.get("activation", {})
        if isinstance(activation_config, Mapping):
            activation_name = str(activation_config.get("name", "relu"))
        else:
            activation_name = str(activation_config)
        self.activation_name = activation_name
        self.activation = get_activation(activation_name)

        self._build_convolutional_layers(model_config)
        self._build_classifier(model_config)
        self._initialize_weights()

    def _conv_config(
        self,
        model_config: Mapping[str, Any],
        name: str,
        default_out: int,
        default_in: int,
        default_kernel: int,
        default_stride: int,
        default_padding: int,
    ) -> dict[str, int]:
        raw = model_config.get(name, {})
        if not isinstance(raw, Mapping):
            raise TypeError(f"model.{name} must be a mapping")
        kernel = raw.get("kernel_size", default_kernel)
        if isinstance(kernel, (tuple, list)):
            if len(kernel) != 2:
                raise ValueError(f"model.{name}.kernel_size must have length 2")
            kernel_h, kernel_w = int(kernel[0]), int(kernel[1])
        else:
            kernel_h = kernel_w = int(kernel)
        return {
            "in_channels": int(raw.get("in_channels", default_in)),
            "out_channels": int(raw.get("output_channels", default_out)),
            "kernel_size": (kernel_h, kernel_w),
            "stride": int(raw.get("stride", default_stride)),
            "padding": int(raw.get("padding", default_padding)),
        }

    def _build_convolutional_layers(self, model_config: Mapping[str, Any]) -> None:
        conv1 = self._conv_config(model_config, "convolution", 96, 3, 11, 4, 0)
        conv2 = self._conv_config(model_config, "conv2", 256, 48, 5, 1, 2)
        conv3 = self._conv_config(model_config, "conv3", 384, 256, 3, 1, 1)
        conv4 = self._conv_config(model_config, "conv4", 384, 192, 3, 1, 1)
        conv5 = self._conv_config(model_config, "conv5", 256, 192, 3, 1, 1)

        self.conv1 = nn.Conv2d(**conv1)
        self.conv2 = nn.Conv2d(**conv2)
        self.conv3 = nn.Conv2d(**conv3)
        self.conv4 = nn.Conv2d(**conv4)
        self.conv5 = nn.Conv2d(**conv5)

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

        sixth = model_config.get("sixth_convolution", {})
        self.sixth_conv = None
        if isinstance(sixth, Mapping) and sixth.get("enabled") is True:
            required = ("output_channels", "kernel_size", "stride", "padding")
            missing = [key for key in required if sixth.get(key) is None]
            if missing:
                raise ValueError(
                    "Six-convolution execution is blocked by unresolved settings: "
                    + ", ".join(missing)
                )
            sixth_kernel = sixth["kernel_size"]
            if isinstance(sixth_kernel, (tuple, list)):
                sixth_kernel = tuple(int(value) for value in sixth_kernel)
            else:
                sixth_kernel = (int(sixth_kernel), int(sixth_kernel))
            self.sixth_conv = nn.Conv2d(
                in_channels=conv5["out_channels"],
                out_channels=int(sixth["output_channels"]),
                kernel_size=sixth_kernel,
                stride=int(sixth["stride"]),
                padding=int(sixth["padding"]),
            )

    def _build_classifier(self, model_config: Mapping[str, Any]) -> None:
        fully_connected = model_config.get("fully_connected", {})
        if not isinstance(fully_connected, Mapping):
            raise TypeError("model.fully_connected must be a mapping")
        hidden_sizes = fully_connected.get("hidden_sizes", [4096, 4096])
        if not isinstance(hidden_sizes, (tuple, list)) or len(hidden_sizes) != 2:
            raise ValueError(
                "model.fully_connected.hidden_sizes must contain two values"
            )
        self.hidden_size_1 = int(hidden_sizes[0])
        self.hidden_size_2 = int(hidden_sizes[1])

        with torch.no_grad():
            self._dummy = torch.zeros(1, 3, 224, 224)
        feature_dim = self._infer_feature_dim()

        self.fc1 = nn.Linear(feature_dim, self.hidden_size_1)
        self.fc2 = nn.Linear(self.hidden_size_1, self.hidden_size_2)
        self.classifier = nn.Linear(self.hidden_size_2, self.num_classes)

        dropout_config = model_config.get("dropout", {})
        if not isinstance(dropout_config, Mapping):
            raise TypeError("model.dropout must be a mapping")
        dropout_probability = float(dropout_config.get("probability", 0.5))
        self.dropout = build_dropout(dropout_probability)

    def _infer_feature_dim(self) -> int:
        previous = self.training
        self.eval()
        with torch.no_grad():
            output = self._convolution_forward(torch.zeros(1, 3, 224, 224))
        self.train(previous)
        return int(output.shape[1])

    def _convolution_forward(self, x: Tensor) -> Tensor:
        x = self.activation(self.conv1(x))
        if self.lrn_enabled:
            x = self.lrn(x)
        x = self.pooling(x)

        x = self.activation(self.conv2(x))
        if self.lrn_enabled:
            x = self.lrn(x)
        x = self.pooling(x)

        x = self.activation(self.conv3(x))
        x = self.activation(self.conv4(x))
        x = self.activation(self.conv5(x))
        x = self.pooling(x)

        if self.sixth_conv is not None:
            x = self.activation(self.sixth_conv(x))
        return torch.flatten(x, 1)

    def forward_features(self, x: Tensor) -> Tensor:
        """Return the final 4096-dimensional hidden representation."""
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D NCHW input tensor, got {tuple(x.shape)}"
            )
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
        """Compute class logits and the final hidden representation."""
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
        named_biases: dict[str, nn.Linear | nn.Conv2d] = {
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
            if module.bias is not None:
                value = biases.get(name, 0.0)
                if value is not None:
                    with torch.no_grad():
                        module.bias.fill_(float(value))

    def architecture_metadata(self) -> dict[str, Any]:
        """Return a serializable description of the model architecture."""
        return {
            "weighted_layers": 8,
            "num_convolution_layers": 5 + (1 if self.sixth_conv is not None else 0),
            "num_fully_connected_layers": 3,
            "feature_dimension": self.hidden_size_2,
            "num_classes": self.num_classes,
            "activation": self.activation_name,
            "dropout_probability": float(self.dropout.p)
            if hasattr(self.dropout, "p")
            else 0.0,
            "lrn_enabled": self.lrn_enabled,
            "pooling": {
                "window": self.pooling.kernel_size,
                "stride": self.pooling.stride,
                "padding": self.pooling.padding,
            },
        }


def build_cnn(
    config: Mapping[str, Any] | None = None,
    *,
    num_classes: int | None = None,
) -> AlexNetCNN:
    """Construct the configured AlexNet-style CNN."""
    return AlexNetCNN(config, num_classes=num_classes)