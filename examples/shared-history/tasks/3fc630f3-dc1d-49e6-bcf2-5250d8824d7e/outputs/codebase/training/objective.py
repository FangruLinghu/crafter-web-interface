## training/objective.py
"""Training objectives for multinomial logistic-regression classification."""

from typing import Optional

import torch
import torch.nn.functional as F


def validate_target_shape(logits: torch.Tensor, targets: torch.Tensor) -> None:
    """Validate logits and class-index targets for the classification objective.

    Args:
        logits: Unnormalized class scores with shape ``[batch_size, num_classes]``.
        targets: Integer class indices with shape ``[batch_size]``.

    Raises:
        TypeError: If either input is not a tensor, or if targets do not have an
            integer dtype.
        ValueError: If tensor dimensions, batch sizes, or target values are
            invalid.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError(
            "logits must be a torch.Tensor, "
            f"but received {type(logits).__name__}."
        )
    if not isinstance(targets, torch.Tensor):
        raise TypeError(
            "targets must be a torch.Tensor, "
            f"but received {type(targets).__name__}."
        )

    if logits.ndim != 2:
        raise ValueError(
            "logits must have shape [batch_size, num_classes], "
            f"but received shape {tuple(logits.shape)}."
        )
    if targets.ndim != 1:
        raise ValueError(
            "targets must have shape [batch_size], "
            f"but received shape {tuple(targets.shape)}."
        )
    if logits.shape[0] != targets.shape[0]:
        raise ValueError(
            "logits and targets must contain the same number of examples, "
            f"but received {logits.shape[0]} logits and "
            f"{targets.shape[0]} targets."
        )
    if logits.shape[1] <= 0:
        raise ValueError(
            "logits must contain at least one class, "
            f"but received {logits.shape[1]} classes."
        )
    if targets.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError(
            "targets must have an integer dtype, "
            f"but received {targets.dtype}."
        )

    if targets.numel() > 0:
        minimum_target = int(targets.min().item())
        maximum_target = int(targets.max().item())
        if minimum_target < 0 or maximum_target >= logits.shape[1]:
            raise ValueError(
                "targets must lie in the inclusive range "
                f"[0, {logits.shape[1] - 1}], "
                f"but observed values in [{minimum_target}, {maximum_target}]."
            )


def multinomial_logistic_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute the negative multinomial logistic-regression objective.

    The per-example loss is the negative log-probability assigned to the
    correct class. The implementation uses PyTorch's numerically stable
    log-softmax cross-entropy calculation and does not add label smoothing,
    class weighting, auxiliary terms, or any other regularization.

    Args:
        logits: Unnormalized class scores with shape ``[batch_size, num_classes]``.
        targets: Integer class indices with shape ``[batch_size]``.
        reduction: Reduction applied to the per-example losses. Must be one of
            ``"mean"``, ``"sum"``, or ``"none"``.

    Returns:
        A scalar tensor for ``"mean"`` and ``"sum"`` reductions, or a tensor
        with shape ``[batch_size]`` for the ``"none"`` reduction.

    Raises:
        TypeError: If the inputs have invalid types.
        ValueError: If shapes, target values, or the reduction are invalid.
    """
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError(
            "reduction must be one of {'mean', 'sum', 'none'}, "
            f"but received {reduction!r}."
        )

    validate_target_shape(logits, targets)

    if logits.shape[0] == 0:
        if reduction == "none":
            return logits.new_empty((0,), dtype=logits.dtype)
        if reduction == "sum":
            return logits.sum() * 0.0
        raise ValueError("Cannot compute a mean loss for an empty batch.")

    per_example = F.cross_entropy(logits, targets, reduction="none")
    if reduction == "mean":
        return per_example.mean()
    if reduction == "sum":
        return per_example.sum()
    return per_example


def classification_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return the mean multinomial logistic-regression loss for a batch.

    Args:
        logits: Unnormalized class scores with shape ``[batch_size, num_classes]``.
        targets: Integer class indices with shape ``[batch_size]``.

    Returns:
        The scalar mean negative log-likelihood objective.
    """
    return multinomial_logistic_loss(logits, targets, reduction="mean")