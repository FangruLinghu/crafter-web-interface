## evaluation/prediction.py
"""Test-time patch prediction for the paper's single-network protocol.

The paper evaluates an image by extracting five spatial views from a centered
256 x 256 image and their horizontal reflections.  The ten resulting views
are classified independently and their *softmax probabilities* are averaged.
This module intentionally operates on tensors so that it can be used by the
evaluation and ensemble code without depending on a particular dataset
implementation.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn


Tensor = torch.Tensor
ModelOutput = Tensor | Mapping[str, Any]


class PatchMode(str, Enum):
    """Supported test-time view protocols.

    The paper's protocol uses the ten spatial/reflected views, which is the
    default value of this enumeration.
    """

    TEN = "ten"
    FIVE = "five"
    CENTER = "center"
    CORNERS = "corners"
    REFLECTION = "reflection"
    NONE = "none"


class PredictionResult:
    """Container for averaged model probabilities and optional metadata."""

    def __init__(
        self,
        probabilities: np.ndarray,
        labels: Optional[np.ndarray] = None,
        sample_ids: Optional[np.ndarray] = None,
        loss_sum: float = 0.0,
        num_examples: int = 0,
    ) -> None:
        self.probabilities = np.asarray(probabilities)
        self.labels = None if labels is None else np.asarray(labels)
        self.sample_ids = None if sample_ids is None else np.asarray(sample_ids)
        self.loss_sum = float(loss_sum)
        self.num_examples = int(num_examples)

    def predicted_classes(self) -> np.ndarray:
        """Return the top-1 class index for every example."""
        return np.argmax(self.probabilities, axis=1)

    def topk_classes(self, k: int = 5) -> np.ndarray:
        """Return the indices of the ``k`` most probable classes per example."""
        if k < 1 or k > self.probabilities.shape[1]:
            raise ValueError("k must be between one and the class count.")
        indices = np.argsort(
            -self.probabilities, axis=1, kind="stable"
        )[:, :k]
        return indices

    def mean_loss(self) -> float:
        """Return the mean per-example loss."""
        if self.num_examples <= 0:
            raise ValueError("Mean loss is undefined for an empty result.")
        return self.loss_sum / self.num_examples

    def to_npz_payload(self) -> Dict[str, np.ndarray]:
        """Return the arrays that should be stored in a prediction cache."""
        payload = {"probabilities": self.probabilities}
        if self.labels is not None:
            payload["labels"] = self.labels
        if self.sample_ids is not None:
            payload["sample_ids"] = self.sample_ids
        return payload


def extract_logits(output: ModelOutput) -> Tensor:
    """Extract logits from the common model-output interfaces.

    Models in this repository may return either a logits tensor or a mapping
    containing a ``"logits"`` entry.  Keeping this adapter in one place
    prevents evaluation code from accidentally applying softmax twice.
    """
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, Mapping):
        logits = output.get("logits")
        if isinstance(logits, torch.Tensor):
            return logits
    raise TypeError(
        "Model output must be a tensor or a mapping containing a tensor "
        "under the 'logits' key."
    )


def _model_device(model: nn.Module) -> torch.device:
    """Return the device used by a model, with a CPU fallback."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def extract_ten_patch_views(
    images: Tensor,
    patch_size: int = 224,
) -> Tensor:
    """Extract the paper's ten views from a batch of centered images.

    Args:
        images: A tensor with shape ``[B, 3, 256, 256]``.  The images must
            already have undergone resizing, centering, and mean subtraction.
        patch_size: Spatial size of each extracted view.  The paper uses 224.

    Returns:
        A tensor with shape ``[B, 10, 3, patch_size, patch_size]``.

    The five spatial coordinates are top-left, top-right, bottom-left,
    bottom-right, and center, in that order.  Their horizontal reflections
    follow the five unreflected views.
    """
    if not isinstance(images, torch.Tensor):
        raise TypeError("images must be a torch.Tensor.")
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(
            "Expected images with shape [B, 3, H, W], "
            f"received {tuple(images.shape)}."
        )
    if not isinstance(patch_size, int) or isinstance(patch_size, bool):
        raise TypeError("patch_size must be an integer.")
    if patch_size < 1:
        raise ValueError("patch_size must be positive.")
    if images.shape[-2] != 256 or images.shape[-1] != 256:
        raise ValueError(
            "Ten-patch extraction expects centered 256 x 256 images, "
            f"received {tuple(images.shape[-2:])}."
        )
    if patch_size > 256:
        raise ValueError("patch_size cannot exceed 256 pixels.")

    offset = 256 - patch_size
    center_offset = offset // 2
    coordinates = (
        (0, 0),
        (0, offset),
        (offset, 0),
        (offset, offset),
        (center_offset, center_offset),
    )

    spatial_views: list[Tensor] = []
    for top, left in coordinates:
        spatial_views.append(
            images[:, :, top : top + patch_size, left : left + patch_size]
        )
    reflected_views = [view.flip(-1) for view in spatial_views]
    return torch.stack(spatial_views + reflected_views, dim=1)


class PatchPredictor:
    """Run the paper's ten-patch softmax-averaging inference protocol.

    The predictor can be initialized with a model or used with a model passed
    to one of its methods.  The latter is useful to callers that share a
    predictor between ensemble members.

    Model output is accepted both as a logits tensor and as the repository's
    standard mapping containing ``logits`` and optional ``features``.
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        device: torch.device | str | None = None,
        patch_size: int = 224,
    ) -> None:
        if model is not None and not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module or None.")
        if not isinstance(patch_size, int) or isinstance(patch_size, bool):
            raise TypeError("patch_size must be an integer.")
        if patch_size < 1:
            raise ValueError("patch_size must be positive.")

        self.model = model
        self.device = torch.device(device) if device is not None else None
        self.patch_size = patch_size

    def _resolve_model(self, model: nn.Module | None) -> nn.Module:
        selected = model if model is not None else self.model
        if selected is None:
            raise ValueError("A model is required for patch prediction.")
        if not isinstance(selected, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")
        return selected

    def _resolve_device(self, model: nn.Module) -> torch.device:
        if self.device is not None:
            return self.device
        return _model_device(model)

    def predict_probabilities(
        self,
        images: Tensor,
        model: nn.Module | None = None,
    ) -> Tensor:
        """Return averaged class probabilities for a batch of images.

        The returned tensor has shape ``[B, num_classes]``.  Softmax is
        applied separately to each of the ten views, and the ten probability
        vectors are then averaged.
        """
        selected_model = self._resolve_model(model)
        device = self._resolve_device(selected_model)
        source_images = images.to(device=device, dtype=torch.float32)
        views = extract_ten_patch_views(source_images, self.patch_size)
        batch_size, num_views = views.shape[:2]

        flattened_views = views.reshape(batch_size * num_views, *views.shape[2:])
        with torch.no_grad():
            outputs = selected_model(flattened_views)
            logits = extract_logits(outputs)
            probabilities = torch.softmax(logits, dim=1)

        probabilities = probabilities.reshape(
            batch_size,
            num_views,
            probabilities.shape[-1],
        )
        return probabilities.mean(dim=1)

    def predict_logits(
        self,
        images: Tensor,
        model: nn.Module | None = None,
    ) -> Tensor:
        """Return averaged view logits.

        This method is provided for compatibility with evaluation code that
        requests logits.  For the paper protocol, predictions should normally
        be obtained with :meth:`predict_probabilities`, since the required
        averaging operation is performed on softmax vectors.
        """
        selected_model = self._resolve_model(model)
        device = self._resolve_device(selected_model)
        source_images = images.to(device=device, dtype=torch.float32)
        views = extract_ten_patch_views(source_images, self.patch_size)
        batch_size, num_views = views.shape[:2]
        flattened_views = views.reshape(batch_size * num_views, *views.shape[2:])
        with torch.no_grad():
            logits = extract_logits(selected_model(flattened_views))
        return logits.reshape(batch_size, num_views, logits.shape[-1]).mean(dim=1)

    def predict_batch(
        self,
        images: Tensor,
        model: nn.Module | None = None,
    ) -> Tensor:
        """Return averaged softmax probabilities for a batch of images."""
        return self.predict_probabilities(images, model=model)

    def predict(
        self,
        images: Tensor,
        model: nn.Module | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(probabilities, predicted_labels)`` for a batch.

        The predicted label is the argmax of the averaged probability vector.
        """
        probabilities = self.predict_probabilities(images, model=model)
        labels = probabilities.argmax(dim=1)
        return probabilities, labels

    def __call__(
        self,
        images: Tensor,
        model: nn.Module | None = None,
    ) -> Tensor:
        """Alias for :meth:`predict_probabilities`."""
        return self.predict_probabilities(images, model=model)