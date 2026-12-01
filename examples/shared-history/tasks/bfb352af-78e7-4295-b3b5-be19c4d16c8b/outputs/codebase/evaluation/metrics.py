## evaluation/metrics.py
"""Classification metrics for probability-based image classifiers.

The functions in this module operate on probability vectors rather than logits.
This is intentional: test-time augmentation and ensemble inference are defined
by the paper as arithmetic averages of softmax probability distributions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch


_TOLERANCE = 1e-6


@dataclass(init=False)
class MetricResult:
    """Serializable container for scalar classification metrics.

    Errors are stored as fractions, not percentages.
    """

    top1_accuracy: float
    top1_error: float
    top5_accuracy: float
    top5_error: float
    loss: Optional[float]
    num_examples: int
    num_classes: Optional[int]

    def __init__(
        self,
        top1_accuracy: float,
        top1_error: float,
        top5_accuracy: float,
        top5_error: float,
        loss: Optional[float] = None,
        num_examples: int = 0,
        num_classes: Optional[int] = None,
    ) -> None:
        self.top1_accuracy = float(top1_accuracy)
        self.top1_error = float(top1_error)
        self.top5_accuracy = float(top5_accuracy)
        self.top5_error = float(top5_error)
        self.loss = None if loss is None else float(loss)
        self.num_examples = int(num_examples)
        self.num_classes = None if num_classes is None else int(num_classes)

        if not math.isclose(
            self.top1_error,
            1.0 - self.top1_accuracy,
            rel_tol=_TOLERANCE,
            abs_tol=_TOLERANCE,
        ):
            raise ValueError(
                "top1_error must equal 1.0 - top1_accuracy within tolerance"
            )
        if not math.isclose(
            self.top5_error,
            1.0 - self.top5_accuracy,
            rel_tol=_TOLERANCE,
            abs_tol=_TOLERANCE,
        ):
            raise ValueError(
                "top5_error must equal 1.0 - top5_accuracy within tolerance"
            )
        if self.num_examples < 0:
            raise ValueError("num_examples must be non-negative")
        if self.num_classes is not None and self.num_classes < 0:
            raise ValueError("num_classes must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the metrics."""
        return {
            "top1_accuracy": self.top1_accuracy,
            "top1_error": self.top1_error,
            "top5_accuracy": self.top5_accuracy,
            "top5_error": self.top5_error,
            "loss": self.loss,
            "num_examples": self.num_examples,
            "num_classes": self.num_classes,
        }


@dataclass(init=False)
class PerClassMetrics:
    """Per-class evaluation summary."""

    class_indices: np.ndarray
    support: np.ndarray
    top1_correct: np.ndarray
    top5_correct: np.ndarray
    top1_accuracy: np.ndarray
    top5_accuracy: np.ndarray
    mean_loss: np.ndarray

    def __init__(
        self,
        class_indices: np.ndarray,
        support: np.ndarray,
        top1_correct: np.ndarray,
        top5_correct: np.ndarray,
        top1_accuracy: np.ndarray,
        top5_accuracy: np.ndarray,
        mean_loss: np.ndarray,
    ) -> None:
        self.class_indices = np.asarray(class_indices)
        self.support = np.asarray(support)
        self.top1_correct = np.asarray(top1_correct)
        self.top5_correct = np.asarray(top5_correct)
        self.top1_accuracy = np.asarray(top1_accuracy)
        self.top5_accuracy = np.asarray(top5_accuracy)
        self.mean_loss = np.asarray(mean_loss)

        arrays = (
            self.class_indices,
            self.support,
            self.top1_correct,
            self.top5_correct,
            self.top1_accuracy,
            self.top5_accuracy,
            self.mean_loss,
        )
        if any(array.ndim != 1 for array in arrays):
            raise ValueError("all per-class metric arrays must be one-dimensional")
        if any(array.shape != self.class_indices.shape for array in arrays):
            raise ValueError("all per-class metric arrays must have equal length")
        if np.any(self.support < 0):
            raise ValueError("support must be non-negative")
        if np.any(self.top1_correct < 0) or np.any(self.top1_correct > self.support):
            raise ValueError("top1_correct must lie between zero and support")
        if np.any(self.top5_correct < 0) or np.any(self.top5_correct > self.support):
            raise ValueError("top5_correct must lie between zero and support")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the per-class metrics."""
        return {
            "class_indices": self.class_indices.tolist(),
            "support": self.support.tolist(),
            "top1_correct": self.top1_correct.tolist(),
            "top5_correct": self.top5_correct.tolist(),
            "top1_accuracy": [
                None if np.isnan(value) else float(value)
                for value in self.top1_accuracy
            ],
            "top5_accuracy": [
                None if np.isnan(value) else float(value)
                for value in self.top5_accuracy
            ],
            "mean_loss": [
                None if np.isnan(value) else float(value)
                for value in self.mean_loss
            ],
        }


class ConfusionMatrix:
    """Dense confusion matrix for classification predictions."""

    def __init__(self, num_classes: int) -> None:
        self.num_classes = int(num_classes)
        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.matrix = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.float64
        )

    def update(
        self,
        labels: torch.Tensor | np.ndarray | Sequence[int],
        predictions: torch.Tensor | np.ndarray | Sequence[int],
    ) -> None:
        """Increment the confusion matrix with one batch of predictions."""
        label_array = self._as_integer_array(labels, "labels")
        prediction_array = self._as_integer_array(predictions, "predictions")

        if label_array.shape != prediction_array.shape:
            raise ValueError("labels and predictions must have identical shapes")
        if label_array.ndim != 1:
            raise ValueError("labels and predictions must be one-dimensional")
        if label_array.size == 0:
            return

        if np.any(label_array < 0) or np.any(label_array >= self.num_classes):
            raise ValueError("labels contain class IDs outside [0, num_classes)")
        if np.any(prediction_array < 0) or np.any(prediction_array >= self.num_classes):
            raise ValueError(
                "predictions contain class IDs outside [0, num_classes)"
            )

        np.add.at(
            self.matrix,
            (label_array.astype(np.int64), prediction_array.astype(np.int64)),
            1.0,
        )

    @staticmethod
    def _as_integer_array(
        values: torch.Tensor | np.ndarray | Sequence[int], name: str
    ) -> np.ndarray:
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        array = np.asarray(values)
        if not np.issubdtype(array.dtype, np.integer):
            if not np.all(np.isfinite(array)) or not np.all(array == np.floor(array)):
                raise ValueError(f"{name} must contain integer class IDs")
        return array.astype(np.int64, copy=False)

    def compute(self) -> dict[str, Any]:
        """Compute accuracy, balanced accuracy, recall, and precision."""
        total = float(self.matrix.sum())
        top1_accuracy = float(np.trace(self.matrix) / total) if total > 0 else 0.0

        support = self.matrix.sum(axis=1)
        predicted_counts = self.matrix.sum(axis=0)
        diagonal = np.diag(self.matrix)

        per_class_recall = np.divide(
            diagonal,
            support,
            out=np.zeros_like(diagonal, dtype=np.float64),
            where=support > 0,
        )
        per_class_precision = np.divide(
            diagonal,
            predicted_counts,
            out=np.zeros_like(diagonal, dtype=np.float64),
            where=predicted_counts > 0,
        )

        supported = support > 0
        balanced_accuracy = (
            float(np.mean(per_class_recall[supported]))
            if np.any(supported)
            else 0.0
        )

        return {
            "confusion_matrix": self.matrix.copy(),
            "top1_accuracy": top1_accuracy,
            "balanced_accuracy": balanced_accuracy,
            "per_class_recall": per_class_recall,
            "per_class_precision": per_class_precision,
        }

    def plot(self, *args: Any, **kwargs: Any) -> Any:
        """Optionally plot the confusion matrix using Matplotlib.

        Matplotlib is imported lazily so the core metric path does not require
        it to be installed.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "Matplotlib is required to plot a confusion matrix"
            ) from exc

        matrix = self.matrix
        figure, axis = plt.subplots(
            figsize=kwargs.pop("figsize", (8, 8)),
            constrained_layout=True,
        )
        image = axis.imshow(matrix, interpolation="nearest")
        figure.colorbar(image, ax=axis)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title("Confusion matrix")
        return figure


def _as_tensor(
    values: torch.Tensor | np.ndarray | Sequence[float], dtype: torch.dtype
) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        tensor = values.detach().cpu()
    else:
        tensor = torch.as_tensor(np.asarray(values))
    if not tensor.is_floating_point():
        tensor = tensor.to(dtype)
    return tensor.to(dtype=dtype)


def _validate_probabilities(probabilities: torch.Tensor | np.ndarray) -> torch.Tensor:
    tensor = _as_tensor(probabilities, torch.float64)
    if tensor.ndim != 2:
        raise ValueError("probabilities must have shape [N, C]")
    if tensor.shape[0] == 0 or tensor.shape[1] == 0:
        raise ValueError("probabilities must contain at least one example and class")
    if not torch.isfinite(tensor).all():
        raise ValueError("probabilities must contain only finite values")
    return tensor


def _validate_labels(labels: torch.Tensor | np.ndarray | Sequence[int]) -> torch.Tensor:
    if isinstance(labels, torch.Tensor):
        tensor = labels.detach().cpu()
    else:
        tensor = torch.as_tensor(np.asarray(labels))
    if tensor.ndim != 1:
        raise ValueError("labels must have shape [N]")
    if tensor.dtype.is_floating_point:
        if not torch.isfinite(tensor).all() or not torch.equal(
            tensor, tensor.round()
        ):
            raise ValueError("labels must contain integer class IDs")
        tensor = tensor.round()
    tensor = tensor.to(dtype=torch.long)
    if tensor.numel() and (tensor.min() < 0 or tensor.max() < 0):
        raise ValueError("labels must contain non-negative class IDs")
    return tensor


def top_k_predictions(
    probabilities: torch.Tensor | np.ndarray, k: int = 5
) -> torch.Tensor:
    """Return the indices of the ``k`` highest-probability classes.

    Ties are resolved by lower class index.  The selected probabilities are
    not renormalized.
    """
    if not isinstance(k, (int, np.integer)) or int(k) <= 0:
        raise ValueError("k must be a positive integer")
    k = int(k)
    tensor = _validate_probabilities(probabilities)
    if k > tensor.shape[1]:
        raise ValueError("k cannot exceed the number of classes")

    # Stable descending sorting preserves the original (ascending class index)
    # order for equal values.
    _, indices = torch.sort(tensor, dim=1, descending=True, stable=True)
    return indices[:, :k].contiguous()


def top_k_correct(
    labels: torch.Tensor | np.ndarray,
    probabilities: torch.Tensor | np.ndarray,
    k: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return top-k correctness and the zero-based rank of each target."""
    if not isinstance(k, (int, np.integer)) or int(k) <= 0:
        raise ValueError("k must be a positive integer")
    k = int(k)

    label_tensor = _validate_labels(labels)
    probability_tensor = _validate_probabilities(probabilities)
    if label_tensor.shape[0] != probability_tensor.shape[0]:
        raise ValueError("labels and probabilities have incompatible batch sizes")
    if k > probability_tensor.shape[1]:
        raise ValueError("k cannot exceed the number of classes")
    if label_tensor.numel() and (
        label_tensor.max() >= probability_tensor.shape[1]
    ):
        raise ValueError("labels contain class IDs outside the probability range")

    ordered = top_k_predictions(probability_tensor, k=k)
    correct = torch.any(ordered == label_tensor[:, None], dim=1)

    # Compute the full rank so that the returned rank remains meaningful for
    # targets outside the selected top-k set.
    full_order = top_k_predictions(probability_tensor, k=probability_tensor.shape[1])
    matches = full_order == label_tensor[:, None]
    positions = torch.arange(
        probability_tensor.shape[1], dtype=torch.long
    ).unsqueeze(0)
    ranks = torch.where(
        matches,
        positions,
        torch.full_like(positions, -1),
    )
    rank = torch.max(ranks, dim=1).values

    return correct, rank


def compute_top_k_metrics(
    labels: torch.Tensor | np.ndarray,
    probabilities: torch.Tensor | np.ndarray,
    k: int = 5,
) -> MetricResult:
    """Compute top-k accuracy and error from probabilities."""
    label_tensor = _validate_labels(labels)
    probability_tensor = _validate_probabilities(probabilities)
    if label_tensor.shape[0] != probability_tensor.shape[0]:
        raise ValueError("labels and probabilities have incompatible batch sizes")

    correct, _ = top_k_correct(label_tensor, probability_tensor, k=k)
    num_examples = int(label_tensor.shape[0])
    accuracy = float(correct.double().mean().item()) if num_examples else 0.0

    return MetricResult(
        top1_accuracy=accuracy,
        top1_error=1.0 - accuracy,
        top5_accuracy=accuracy,
        top5_error=1.0 - accuracy,
        loss=None,
        num_examples=num_examples,
        num_classes=int(probability_tensor.shape[1]),
    )


def compute_loss(
    labels: torch.Tensor | np.ndarray,
    probabilities: torch.Tensor | np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute the mean negative log-likelihood of the target probabilities."""
    if not isinstance(eps, (int, float)) or float(eps) <= 0:
        raise ValueError("eps must be positive")
    label_tensor = _validate_labels(labels)
    probability_tensor = _validate_probabilities(probabilities)
    if label_tensor.shape[0] != probability_tensor.shape[0]:
        raise ValueError("labels and probabilities have incompatible batch sizes")
    if label_tensor.numel() and label_tensor.max() >= probability_tensor.shape[1]:
        raise ValueError("labels contain class IDs outside the probability range")

    num_examples = int(label_tensor.shape[0])
    if num_examples == 0:
        return 0.0

    target_probabilities = probability_tensor[
        torch.arange(num_examples), label_tensor
    ]
    losses = -torch.log(torch.clamp(target_probabilities, min=float(eps)))
    return float(losses.mean().item())


def compute_metrics(
    labels: torch.Tensor | np.ndarray,
    probabilities: torch.Tensor | np.ndarray,
    loss: Optional[float] = None,
    compute_per_class: bool = False,
) -> MetricResult | tuple[MetricResult, Optional[PerClassMetrics]]:
    """Compute top-1 and top-5 metrics, optionally with per-class metrics."""
    label_tensor = _validate_labels(labels)
    probability_tensor = _validate_probabilities(probabilities)
    if label_tensor.shape[0] != probability_tensor.shape[0]:
        raise ValueError("labels and probabilities have incompatible batch sizes")
    if label_tensor.numel() and label_tensor.max() >= probability_tensor.shape[1]:
        raise ValueError("labels contain class IDs outside the probability range")

    num_examples = int(label_tensor.shape[0])
    top1_correct, _ = top_k_correct(label_tensor, probability_tensor, k=1)
    top5_correct, _ = top_k_correct(label_tensor, probability_tensor, k=5)

    top1_accuracy = (
        float(top1_correct.double().mean().item()) if num_examples else 0.0
    )
    top5_accuracy = (
        float(top5_correct.double().mean().item()) if num_examples else 0.0
    )

    if loss is None:
        loss_value: Optional[float] = compute_loss(label_tensor, probability_tensor)
    else:
        loss_value = float(loss)

    result = MetricResult(
        top1_accuracy=top1_accuracy,
        top1_error=1.0 - top1_accuracy,
        top5_accuracy=top5_accuracy,
        top5_error=1.0 - top5_accuracy,
        loss=loss_value,
        num_examples=num_examples,
        num_classes=int(probability_tensor.shape[1]),
    )

    if not compute_per_class:
        return result

    per_class = compute_per_class_metrics(label_tensor, probability_tensor)
    return result, per_class


def compute_confusion_matrix(
    labels: torch.Tensor | np.ndarray,
    predictions: torch.Tensor | np.ndarray,
    num_classes: Optional[int] = None,
) -> ConfusionMatrix:
    """Construct and populate a confusion matrix."""
    label_tensor = _validate_labels(labels)
    prediction_tensor = _validate_labels(predictions)
    if label_tensor.shape != prediction_tensor.shape:
        raise ValueError("labels and predictions must have identical shapes")
    if label_tensor.ndim != 1:
        raise ValueError("labels and predictions must be one-dimensional")

    if num_classes is None:
        if label_tensor.numel() == 0 and prediction_tensor.numel() == 0:
            raise ValueError("num_classes must be specified for empty inputs")
        maximum = int(
            torch.maximum(
                label_tensor.max() if label_tensor.numel() else torch.tensor(0),
                prediction_tensor.max() if prediction_tensor.numel() else torch.tensor(0),
            ).item()
        )
        num_classes = maximum + 1

    confusion = ConfusionMatrix(num_classes=int(num_classes))
    confusion.update(label_tensor, prediction_tensor)
    return confusion


def compute_per_class_metrics(
    labels: torch.Tensor | np.ndarray,
    probabilities: torch.Tensor | np.ndarray,
    loss_per_example: Optional[torch.Tensor | np.ndarray] = None,
) -> PerClassMetrics:
    """Compute support, correctness, accuracy, and mean loss for each class."""
    label_tensor = _validate_labels(labels)
    probability_tensor = _validate_probabilities(probabilities)
    if label_tensor.shape[0] != probability_tensor.shape[0]:
        raise ValueError("labels and probabilities have incompatible batch sizes")
    if label_tensor.numel() and label_tensor.max() >= probability_tensor.shape[1]:
        raise ValueError("labels contain class IDs outside the probability range")

    num_classes = int(probability_tensor.shape[1])
    num_examples = int(label_tensor.shape[0])
    class_indices = np.arange(num_classes, dtype=np.int64)

    top1_correct, _ = top_k_correct(label_tensor, probability_tensor, k=1)
    top5_correct, _ = top_k_correct(label_tensor, probability_tensor, k=5)

    support = np.bincount(label_tensor.numpy(), minlength=num_classes).astype(
        np.int64, copy=False
    )
    top1_counts = np.bincount(
        label_tensor.numpy(), weights=top1_correct.numpy().astype(np.float64),
        minlength=num_classes,
    ).astype(np.int64, copy=False)
    top5_counts = np.bincount(
        label_tensor.numpy(), weights=top5_correct.numpy().astype(np.float64),
        minlength=num_classes,
    ).astype(np.int64, copy=False)

    top1_accuracy = np.full(num_classes, np.nan, dtype=np.float64)
    top5_accuracy = np.full(num_classes, np.nan, dtype=np.float64)
    mean_loss = np.zeros(num_classes, dtype=np.float64)
    present = support > 0
    top1_accuracy[present] = top1_counts[present] / support[present]
    top5_accuracy[present] = top5_counts[present] / support[present]

    if loss_per_example is not None:
        losses = _as_tensor(loss_per_example, torch.float64).reshape(-1)
        if losses.shape[0] != num_examples:
            raise ValueError("loss_per_example must have shape [N]")
        if not torch.isfinite(losses).all():
            raise ValueError("loss_per_example must contain finite values")
        loss_array = losses.numpy()
        if num_examples:
            loss_sums = np.bincount(
                label_tensor.numpy(),
                weights=loss_array,
                minlength=num_classes,
            )
            mean_loss[present] = loss_sums[present] / support[present]

    return PerClassMetrics(
        class_indices=class_indices,
        support=support,
        top1_correct=top1_counts,
        top5_correct=top5_counts,
        top1_accuracy=top1_accuracy,
        top5_accuracy=top5_accuracy,
        mean_loss=mean_loss,
    )


def metric_result_from_counts(
    num_examples: int,
    top1_correct: int,
    top5_correct: int,
    total_loss: Optional[float] = None,
    num_classes: Optional[int] = None,
) -> MetricResult:
    """Construct a :class:`MetricResult` from aggregate counts."""
    num_examples = int(num_examples)
    top1_correct = int(top1_correct)
    top5_correct = int(top5_correct)

    if num_examples < 0:
        raise ValueError("num_examples must be non-negative")
    if not 0 <= top1_correct <= num_examples:
        raise ValueError("top1_correct must lie between zero and num_examples")
    if not 0 <= top5_correct <= num_examples:
        raise ValueError("top5_correct must lie between zero and num_examples")

    top1_accuracy = top1_correct / num_examples if num_examples else 0.0
    top5_accuracy = top5_correct / num_examples if num_examples else 0.0
    loss = None if total_loss is None else float(total_loss) / num_examples

    return MetricResult(
        top1_accuracy=top1_accuracy,
        top1_error=1.0 - top1_accuracy,
        top5_accuracy=top5_accuracy,
        top5_error=1.0 - top5_accuracy,
        loss=loss,
        num_examples=num_examples,
        num_classes=num_classes,
    )


def aggregate_metrics(metric_results: Sequence[MetricResult]) -> MetricResult:
    """Aggregate metrics using example-weighted counts.

    ``MetricResult`` stores accuracies rather than raw correct counts.  When
    aggregating such results, the counts are reconstructed from the reported
    accuracy and the batch size, then rounded to the nearest integer.  This
    preserves the intended count-weighted behavior for standard shard metrics
    while retaining compatibility with the public dataclass interface.
    """
    if not metric_results:
        raise ValueError("metric_results must contain at least one result")

    total_examples = 0
    top1_correct = 0
    top5_correct = 0
    weighted_loss = 0.0
    has_loss = False
    num_classes: Optional[int] = None

    for result in metric_results:
        if not isinstance(result, MetricResult):
            raise TypeError("metric_results must contain MetricResult objects")
        if result.num_examples < 0:
            raise ValueError("metric results must have non-negative example counts")

        total_examples += result.num_examples
        top1_correct += int(round(result.top1_accuracy * result.num_examples))
        top5_correct += int(round(result.top5_accuracy * result.num_examples))

        if result.loss is not None:
            has_loss = True
            weighted_loss += float(result.loss) * result.num_examples

        if result.num_classes is not None:
            if num_classes is None:
                num_classes = result.num_classes
            elif num_classes != result.num_classes:
                raise ValueError("all metric results must use the same num_classes")

    total_loss = None
    if has_loss and total_examples:
        total_loss = weighted_loss / total_examples
    elif has_loss:
        total_loss = 0.0

    return metric_result_from_counts(
        num_examples=total_examples,
        top1_correct=top1_correct,
        top5_correct=top5_correct,
        total_loss=total_loss,
        num_classes=num_classes,
    )