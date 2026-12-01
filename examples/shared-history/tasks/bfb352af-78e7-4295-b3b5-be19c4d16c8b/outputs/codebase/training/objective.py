## training/objective.py
"""Training objectives for the AlexNet reproduction.

The canonical training objective is the mean multinomial logistic loss.  Weight
decay is intentionally excluded from this module because it is applied directly
by the optimizer update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class ObjectiveResult:
    """Result returned when objective diagnostics are requested.

    Attributes:
        loss: Scalar, differentiable mean negative log-likelihood.
        logits: Optional model logits with shape ``[B, C]``.
        log_probs: Optional log-softmax probabilities with shape ``[B, C]``.
        per_example_loss: Optional per-example NLL values with shape ``[B]``.
    """

    loss: Tensor
    logits: Optional[Tensor] = None
    log_probs: Optional[Tensor] = None
    per_example_loss: Optional[Tensor] = None


def _validate_inputs(logits: Tensor, targets: Tensor) -> None:
    """Validate logits and targets for the multinomial objective."""
    if not isinstance(logits, Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if not isinstance(targets, Tensor):
        raise TypeError("targets must be a torch.Tensor")

    if logits.ndim != 2:
        raise ValueError(
            f"logits must have shape [B, C], but received shape {tuple(logits.shape)}"
        )
    if targets.ndim != 1:
        raise ValueError(
            f"targets must have shape [B], but received shape {tuple(targets.shape)}"
        )
    if logits.shape[0] != targets.shape[0]:
        raise ValueError(
            "logits and targets must contain the same number of examples, "
            f"but received {logits.shape[0]} and {targets.shape[0]}"
        )
    if logits.shape[1] <= 0:
        raise ValueError("logits must contain at least one class")
    if targets.numel() == 0:
        return
    if targets.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError(
            "targets must contain integer class indices, "
            f"but received dtype {targets.dtype}"
        )
    if torch.any(targets < 0) or torch.any(targets >= logits.shape[1]):
        raise ValueError(
            "every target index must be in the range [0, C), "
            f"where C={logits.shape[1]}"
        )


def multinomial_logistic_loss(
    logits: Tensor,
    targets: Tensor,
    reduction: str = "mean",
    return_details: bool = False,
) -> Tensor | ObjectiveResult:
    """Compute the multinomial logistic regression objective.

    The loss for each example is

    .. math::

        -\left(z_{i,y_i} - \log\sum_c \exp(z_{i,c})\right).

    Parameters:
        logits: Unnormalized class scores with shape ``[B, C]``.
        targets: Integer class indices with shape ``[B]``.
        reduction: One of ``"mean"``, ``"sum"``, or ``"none"``.
        return_details: If true, return an :class:`ObjectiveResult` containing
            the scalar mean loss and diagnostic tensors.  If false, return only
            the requested reduced loss tensor.

    Returns:
        The reduced loss tensor, or an :class:`ObjectiveResult` when
        ``return_details`` is true.

    Raises:
        ValueError: If the input shapes, target values, or reduction are
            invalid.
        TypeError: If logits or targets are not tensors, or targets do not
            contain integer class indices.
    """
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError(
            "reduction must be one of 'mean', 'sum', or 'none', "
            f"but received {reduction!r}"
        )

    _validate_inputs(logits, targets)

    # F.nll_loss expects class indices to be torch.long.  Converting here
    # preserves the public integer-target contract while avoiding unnecessary
    # copies for the canonical int64 case.
    target_indices = targets.to(dtype=torch.long)

    log_probs = F.log_softmax(logits, dim=1)
    per_example_loss = F.nll_loss(
        log_probs,
        target_indices,
        reduction="none",
    )

    if reduction == "mean":
        reduced_loss = per_example_loss.mean()
    elif reduction == "sum":
        reduced_loss = per_example_loss.sum()
    else:
        reduced_loss = per_example_loss

    if not return_details:
        return reduced_loss

    # ObjectiveResult is intentionally defined in terms of the scalar mean
    # loss.  For reduction="none" or reduction="sum", the requested reduced
    # value remains available through the returned per-example tensor and can
    # be reconstructed by the caller.
    mean_loss = per_example_loss.mean()
    return ObjectiveResult(
        loss=mean_loss,
        logits=logits,
        log_probs=log_probs,
        per_example_loss=per_example_loss,
    )


def regularized_objective(
    logits: Tensor,
    targets: Tensor,
    model_parameters: Iterable[Tensor],
    weight_decay: float,
) -> Tensor | ObjectiveResult:
    """Compute an optional L2-regularized multinomial objective.

    This helper is intended for diagnostic analyses only.  The canonical
    AlexNet training loss is :func:`multinomial_logistic_loss`, and the
    canonical optimizer applies weight decay directly to the parameters.

    The regularized objective is

    .. math::

        \mathcal{L}_{reg}
        =
        \mathcal{L}_{NLL}
        +
        \frac{\lambda}{2}
        \sum_{p \in \mathcal{P}}\lVert p\rVert_2^2.

    Parameters:
        logits: Unnormalized class scores with shape ``[B, C]``.
        targets: Integer class indices with shape ``[B]``.
        model_parameters: Iterable of parameters included in the L2 penalty.
        weight_decay: L2 coefficient ``lambda``.  This value is supplied by
            the experiment configuration and is not hard-coded here.
        return_details: Unused in this helper; the function returns the
            regularized scalar tensor.

    Returns:
        The scalar regularized objective.

    Raises:
        TypeError: If ``weight_decay`` is not a real number.
        ValueError: If ``weight_decay`` is negative or non-finite.
    """
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)):
        raise TypeError("weight_decay must be a real number")
    weight_decay_value = float(weight_decay)
    if not torch.isfinite(torch.tensor(weight_decay_value)):
        raise ValueError("weight_decay must be finite")
    if weight_decay_value < 0.0:
        raise ValueError("weight_decay must be non-negative")

    nll_result = multinomial_logistic_loss(
        logits,
        targets,
        reduction="mean",
        return_details=True,
    )

    squared_parameter_norm = logits.new_zeros(())
    for parameter in model_parameters:
        if not isinstance(parameter, Tensor):
            raise TypeError("model_parameters must contain only tensors")
        squared_parameter_norm = squared_parameter_norm + parameter.pow(2).sum()

    regularized_loss = nll_result.loss + 0.5 * weight_decay_value * squared_parameter_norm
    return regularized_loss