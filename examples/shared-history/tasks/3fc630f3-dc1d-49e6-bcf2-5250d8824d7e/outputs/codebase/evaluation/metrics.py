## evaluation/metrics.py
"""Classification metrics for reproducible ImageNet evaluation.

The metrics in this module operate on logits when ranking classes and on
per-example negative log-likelihoods when reporting loss.  Ties in class
ranking are resolved deterministically in favor of the lower class index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class ClassificationMetrics:
    """Immutable summary of metrics for one labeled evaluation set."""

    num_examples: int
    num_classes: int
    top1_correct: int
    top5_correct: int
    loss_sum: float
    per_class_correct: np.ndarray
    per_class_count: np.ndarray

    def __init__(
        self,
        num_examples: int,
        num_classes: int,
        top1_correct: int,
        top5_correct: int,
        loss_sum: float,
        per_class_correct: np.ndarray,
        per_class_count: np.ndarray,
    ) -> None:
        """Initialize metrics from explicit example-level counts."""
        if num_examples < 0:
            raise ValueError("num_examples must be non-negative.")
        if num_classes < 0:
            raise ValueError("num_classes must be non-negative.")
        if top1_correct < 0 or top5_correct < 0:
            raise ValueError("Correct counts must be non-negative.")
        if top1_correct > num_examples or top5_correct > num_examples:
            raise ValueError("Correct counts cannot exceed num_examples.")
        if not np.isfinite(float(loss_sum)):
            raise ValueError("loss_sum must be finite.")

        correct = np.asarray(per_class_correct, dtype=np.int64)
        count = np.asarray(per_class_count, dtype=np.int64)
        if correct.shape != (num_classes,):
            raise ValueError(
                "per_class_correct must have shape "
                f"({num_classes},), got {correct.shape}."
            )
        if count.shape != (num_classes,):
            raise ValueError(
                "per_class_count must have shape "
                f"({num_classes},), got {count.shape}."
            )
        if np.any(correct < 0) or np.any(count < 0):
            raise ValueError("Per-class counts must be non-negative.")
        if np.any(correct > count):
            raise ValueError("Per-class correct counts cannot exceed counts.")
        if int(count.sum()) != num_examples:
            raise ValueError(
                "The sum of per-class counts must equal num_examples "
                f"({int(count.sum())} != {num_examples})."
            )

        object.__setattr__(self, "num_examples", int(num_examples))
        object.__setattr__(self, "num_classes", int(num_classes))
        object.__setattr__(self, "top1_correct", int(top1_correct))
        object.__setattr__(self, "top5_correct", int(top5_correct))
        object.__setattr__(self, "loss_sum", float(loss_sum))
        object.__setattr__(self, "per_class_correct", correct.copy())
        object.__setattr__(self, "per_class_count", count.copy())

    def top1_accuracy(self) -> float:
        """Return ``C_1 / N``."""
        if self.num_examples == 0:
            return 0.0
        return float(self.top1_correct) / float(self.num_examples)

    def top5_accuracy(self) -> float:
        """Return ``C_5 / N``."""
        if self.num_examples == 0:
            return 0.0
        return float(self.top5_correct) / float(self.num_examples)

    def top1_error(self) -> float:
        """Return the top-1 error rate."""
        return 1.0 - self.top1_accuracy()

    def top5_error(self) -> float:
        """Return the top-5 error rate."""
        return 1.0 - self.top5_accuracy()

    def mean_loss(self) -> float:
        """Return the mean per-example negative log-likelihood."""
        if self.num_examples == 0:
            return 0.0
        return float(self.loss_sum) / float(self.num_examples)

    def per_class_accuracy(self) -> np.ndarray:
        """Return per-class accuracy, using ``NaN`` for absent classes."""
        accuracy = np.full(
            self.num_classes, np.nan, dtype=np.float64
        )
        present = self.per_class_count > 0
        accuracy[present] = (
            self.per_class_correct[present].astype(np.float64)
            / self.per_class_count[present].astype(np.float64)
        )
        return accuracy

    def to_dict(self) -> Dict[str, object]:
        """Return the JSON-serializable aggregate metric summary."""
        return {
            "num_examples": self.num_examples,
            "num_classes": self.num_classes,
            "top1_accuracy": self.top1_accuracy(),
            "top5_accuracy": self.top5_accuracy(),
            "top1_error": self.top1_error(),
            "top5_error": self.top5_error(),
            "mean_loss": self.mean_loss(),
        }

    def per_class_payload(self) -> Dict[str, object]:
        """Return JSON-serializable per-class diagnostics."""
        accuracy = self.per_class_accuracy()
        error = np.full(self.num_classes, np.nan, dtype=np.float64)
        present = self.per_class_count > 0
        error[present] = 1.0 - accuracy[present]
        return {
            "class_indices": list(range(self.num_classes)),
            "counts": self.per_class_count.tolist(),
            "correct_counts": self.per_class_correct.tolist(),
            "accuracies": [None if np.isnan(value) else float(value)
                          for value in accuracy.tolist()],
            "errors": [None if np.isnan(value) else float(value)
                       for value in error.tolist()],
        }


class StreamingClassificationMetrics:
    """Incremental accumulator for large labeled evaluation datasets."""

    def __init__(
        self,
        num_classes: int,
        top_k: Sequence[int] = (1, 5),
    ) -> None:
        """Initialize an empty metric accumulator."""
        if not isinstance(num_classes, (int, np.integer)):
            raise TypeError("num_classes must be an integer.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        requested = tuple(int(k) for k in top_k)
        if not requested:
            raise ValueError("top_k must contain at least one k.")
        if len(set(requested)) != len(requested):
            raise ValueError("top_k must not contain duplicate values.")
        for k in requested:
            if k < 1 or k > num_classes:
                raise ValueError(
                    f"Each k must satisfy 1 <= k <= num_classes ({num_classes}); "
                    f"got {k}."
                )

        self.num_classes = int(num_classes)
        self.top_k = requested
        self.num_examples = 0
        self.loss_sum = 0.0
        self.top_k_correct = {k: 0 for k in requested}
        self.per_class_correct = np.zeros(self.num_classes, dtype=np.int64)
        self.per_class_count = np.zeros(self.num_classes, dtype=np.int64)

    def update(
        self,
        logits: torch.Tensor | np.ndarray,
        labels: torch.Tensor | np.ndarray,
        loss: Optional[float] = None,
    ) -> None:
        """Accumulate correctness and per-example loss for one batch.

        ``loss`` is interpreted as the batch mean negative log-likelihood and
        is multiplied by the batch size before accumulation.  If it is not
        supplied, the per-example loss is computed from the logits using a
        numerically stable log-softmax.
        """
        logits_array = np.asarray(
            logits.detach().cpu().numpy() if isinstance(logits, torch.Tensor)
            else logits
        )
        labels_array = np.asarray(
            labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor)
            else labels
        )

        if logits_array.ndim != 2:
            raise ValueError(
                f"logits must have shape [B, C], got {logits_array.shape}."
            )
        if labels_array.ndim != 1:
            raise ValueError(
                f"labels must have shape [B], got {labels_array.shape}."
            )
        if logits_array.shape[0] != labels_array.shape[0]:
            raise ValueError(
                "The number of logits rows and labels must agree; "
                f"got {logits_array.shape[0]} and {labels_array.shape[0]}."
            )
        if logits_array.shape[1] != self.num_classes:
            raise ValueError(
                f"Expected {self.num_classes} logits per example, "
                f"got {logits_array.shape[1]}."
            )
        if not np.isfinite(logits_array).all():
            raise ValueError("logits must contain only finite values.")

        labels_integer = labels_array.astype(np.int64, copy=False)
        if not np.array_equal(labels_array, labels_integer):
            raise ValueError("labels must contain integer class indices.")
        if np.any(labels_integer < 0) or np.any(labels_integer >= self.num_classes):
            raise ValueError(
                f"labels must be in the range [0, {self.num_classes})."
            )

        logits_tensor = torch.as_tensor(
            logits_array, dtype=torch.float64, device="cpu"
        )
        labels_tensor = torch.as_tensor(
            labels_integer, dtype=torch.int64, device="cpu"
        )

        for k in self.top_k:
            indices = topk_indices(logits_tensor, k)
            correct = (indices == labels_tensor.unsqueeze(1)).any(dim=1)
            self.top_k_correct[k] += int(correct.sum().item())

        predictions = logits_tensor.argmax(dim=1)
        top1_correct = predictions == labels_tensor
        self.per_class_count += np.bincount(
            labels_integer, minlength=self.num_classes
        ).astype(np.int64, copy=False)
        self.per_class_correct += np.bincount(
            labels_integer[top1_correct.numpy()],
            minlength=self.num_classes,
        ).astype(np.int64, copy=False)

        if loss is not None:
            loss_value = float(loss)
            if not np.isfinite(loss_value):
                raise ValueError("loss must be finite.")
            batch_loss_sum = loss_value * float(logits_array.shape[0])
        else:
            log_normalizers = torch.logsumexp(logits_tensor, dim=1)
            true_class_logits = logits_tensor.gather(
                1, labels_tensor.unsqueeze(1)
            ).squeeze(1)
            per_example_loss = log_normalizers - true_class_logits
            batch_loss_sum = float(per_example_loss.sum().item())

        self.loss_sum += batch_loss_sum
        self.num_examples += int(logits_array.shape[0])

    def compute(self) -> ClassificationMetrics:
        """Construct immutable metrics from the accumulated state."""
        return ClassificationMetrics(
            num_examples=self.num_examples,
            num_classes=self.num_classes,
            top1_correct=self.top_k_correct.get(1, 0),
            top5_correct=self.top_k_correct.get(5, 0),
            loss_sum=self.loss_sum,
            per_class_correct=self.per_class_correct,
            per_class_count=self.per_class_count,
        )

    def reset(self) -> None:
        """Clear all accumulated values."""
        self.num_examples = 0
        self.loss_sum = 0.0
        self.top_k_correct = {k: 0 for k in self.top_k}
        self.per_class_correct = np.zeros(self.num_classes, dtype=np.int64)
        self.per_class_count = np.zeros(self.num_classes, dtype=np.int64)


def topk_indices(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Return deterministic indices of the ``k`` highest logits per row."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor.")
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [B, C], got {logits.shape}.")
    if not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer.")
    if k < 1 or k > logits.shape[1]:
        raise ValueError(
            f"k must satisfy 1 <= k <= {logits.shape[1]}, got {k}."
        )

    # Stable descending sorting preserves the original ascending class-index
    # order among equal scores, implementing lower-index tie breaking.
    sorted_indices = torch.sort(
        logits.detach(), dim=1, descending=True, stable=True
    ).indices
    return sorted_indices[:, :k]


def topk_correct(
    logits: torch.Tensor,
    labels: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Return whether each label occurs among the ``k`` highest logits."""
    if not isinstance(labels, torch.Tensor):
        raise TypeError("labels must be a torch.Tensor.")
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [B, C], got {logits.shape}.")
    if labels.ndim != 1:
        raise ValueError(f"labels must have shape [B], got {labels.shape}.")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError(
            "The number of logits rows and labels must agree; "
            f"got {logits.shape[0]} and {labels.shape[0]}."
        )

    indices = topk_indices(logits, k)
    return (indices == labels.detach().to(dtype=torch.int64).unsqueeze(1)).any(
        dim=1
    )


def classification_error(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ks: Sequence[int] = (1, 5),
) -> Dict[int, float]:
    """Return top-k error rates for a batch of logits."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor.")
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [B, C], got {logits.shape}.")
    batch_size = logits.shape[0]
    if batch_size == 0:
        raise ValueError("classification_error requires a non-empty batch.")

    errors: Dict[int, float] = {}
    for k in ks:
        correct = topk_correct(logits, labels, int(k))
        errors[int(k)] = float(1.0 - correct.to(torch.float64).mean().item())
    return errors


def per_class_diagnostics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Return counts and accuracy/error diagnostics for every class."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor.")
    if not isinstance(labels, torch.Tensor):
        raise TypeError("labels must be a torch.Tensor.")
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [B, C], got {logits.shape}.")
    if labels.ndim != 1:
        raise ValueError(f"labels must have shape [B], got {labels.shape}.")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError(
            "The number of logits rows and labels must agree; "
            f"got {logits.shape[0]} and {labels.shape[0]}."
        )

    num_classes = logits.shape[1]
    labels_array = labels.detach().cpu().numpy().astype(np.int64, copy=False)
    if np.any(labels_array < 0) or np.any(labels_array >= num_classes):
        raise ValueError(
            f"labels must be in the range [0, {num_classes})."
        )

    predictions = logits.detach().argmax(dim=1).cpu().numpy()
    counts = np.bincount(labels_array, minlength=num_classes).astype(np.int64)
    correct_counts = np.bincount(
        labels_array[predictions == labels_array], minlength=num_classes
    ).astype(np.int64)

    accuracies: List[Optional[float]] = []
    errors: List[Optional[float]] = []
    for count, correct in zip(counts.tolist(), correct_counts.tolist()):
        if count == 0:
            accuracies.append(None)
            errors.append(None)
        else:
            accuracy = float(correct) / float(count)
            accuracies.append(accuracy)
            errors.append(1.0 - accuracy)

    if class_names is not None:
        names = list(class_names)
        if len(names) != num_classes:
            raise ValueError(
                "class_names must contain one name per class; "
                f"expected {num_classes}, got {len(names)}."
            )
    else:
        names = None

    return {
        "class_indices": list(range(num_classes)),
        "class_names": names,
        "counts": counts.tolist(),
        "correct_counts": correct_counts.tolist(),
        "accuracies": accuracies,
        "errors": errors,
    }


def validate_probability_tensor(
    probabilities: np.ndarray | torch.Tensor,
    atol: float = 1e-6,
) -> None:
    """Validate a cached probability matrix with shape ``[N, C]``."""
    if not isinstance(atol, (int, float, np.integer, np.floating)):
        raise TypeError("atol must be a real number.")
    if not np.isfinite(float(atol)) or float(atol) < 0.0:
        raise ValueError("atol must be a finite non-negative number.")

    if isinstance(probabilities, torch.Tensor):
        values = probabilities.detach().cpu().numpy()
    elif isinstance(probabilities, np.ndarray):
        values = probabilities
    else:
        raise TypeError(
            "probabilities must be a numpy.ndarray or torch.Tensor."
        )

    if values.ndim != 2:
        raise ValueError(
            f"probabilities must have shape [N, C], got {values.shape}."
        )
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError("probabilities must have a numeric dtype.")
    if not np.isfinite(values).all():
        raise ValueError("probabilities must contain only finite values.")
    if np.any(values < 0.0):
        raise ValueError("probabilities must be nonnegative.")

    row_sums = values.sum(axis=1)
    if not np.allclose(
        row_sums,
        np.ones_like(row_sums),
        atol=float(atol),
        rtol=0.0,
    ):
        raise ValueError(
            "Each probability row must sum approximately to one; "
            f"maximum deviation is {float(np.max(np.abs(row_sums - 1.0)))}."
        )