## evaluation/ensembles.py
"""Prediction averaging and evaluation for CNN ensembles.

The paper averages class-probability vectors, not logits.  For every image,
each member first performs the ten-patch protocol (five spatial crops and
their horizontal reflections), and the resulting ten-patch softmax vectors
are averaged within each member.  The member-level vectors are then averaged
with equal weights.

This module deliberately contains no dataset or model-factory dependencies.
Callers provide already constructed models and data loaders, which keeps the
ensemble implementation independent of the training orchestration and avoids
circular imports.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

import numpy as np
import torch
from torch import nn

from evaluation.metrics import ClassificationMetrics
from evaluation.prediction import PatchPredictor


class _LabelledBatch(Protocol):
    """Structural type for a labelled data-loader batch."""

    images: torch.Tensor
    labels: torch.Tensor


class _ModelFactory(Protocol):
    """Callable that constructs a model for an ensemble member."""

    def __call__(self, member: "EnsembleMember") -> nn.Module:
        """Return a model configured for ``member``."""


@dataclass(frozen=True)
class EnsembleMember:
    """Metadata identifying one independently trained ensemble member.

    Args:
        checkpoint_path: Path to the member's trusted local checkpoint.
        name: Unique human-readable member identifier.
        variant: Model variant, such as ``"standard"`` or ``"pretrained"``.
        seed: Random seed used to initialize the member.
        pretrained: Whether the member was pretrained on ImageNet Fall 2011.
        class_mapping_hash: Hash of the member's training-label mapping.
    """

    checkpoint_path: Path
    name: str
    variant: str = "standard"
    seed: int = 0
    pretrained: bool = False
    class_mapping_hash: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint_path, Path):
            object.__setattr__(
                self, "checkpoint_path", Path(self.checkpoint_path)
            )
        if not self.name or not self.name.strip():
            raise ValueError("An ensemble member must have a non-empty name.")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if not isinstance(self.pretrained, bool):
            raise TypeError("pretrained must be a boolean.")
        if not isinstance(self.class_mapping_hash, str):
            raise TypeError("class_mapping_hash must be a string.")

    @property
    def is_standard(self) -> bool:
        """Return whether this is a standard, non-pretrained member."""
        return not self.pretrained


@dataclass(frozen=True)
class EnsembleEvaluation:
    """Metrics and prediction artifacts for one labelled evaluation split."""

    member_names: tuple[str, ...]
    num_examples: int
    num_classes: int
    top1_accuracy: float
    top5_accuracy: float
    top1_error: float
    top5_error: float
    multinomial_nll: float
    probabilities: np.ndarray
    labels: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary without prediction arrays."""
        return {
            "dataset": None,
            "split": None,
            "num_examples": self.num_examples,
            "num_classes": self.num_classes,
            "top1_accuracy": self.top1_accuracy,
            "top5_error": self.top5_error,
            "top5_accuracy": self.top5_accuracy,
            "top1_error": self.top1_error,
            "multinomial_nll": self.multinomial_nll,
            "mean_loss": self.multinomial_nll,
            "prediction_protocol": "ten_patch_mean_softmax_then_member_mean",
            "class_mapping_hash": None,
            "checkpoint": None,
            "members": list(self.member_names),
        }


def average_softmax_probabilities(
    member_probabilities: Sequence[torch.Tensor | np.ndarray]
    | torch.Tensor
    | np.ndarray,
) -> torch.Tensor:
    """Average member-level softmax vectors with equal weights.

    Args:
        member_probabilities: Either one tensor/array with shape ``[N, C]``
            or a sequence whose items each have shape ``[N, C]``.

    Returns:
        A float32 tensor with shape ``[N, C]``.

    Raises:
        ValueError: If no members are supplied, shapes disagree, class counts
            disagree, or probabilities contain invalid values.
    """
    if isinstance(member_probabilities, (torch.Tensor, np.ndarray)):
        matrices: list[torch.Tensor] = [
            _as_probability_tensor(member_probabilities)
        ]
    else:
        matrices = [
            _as_probability_tensor(member)
            for member in member_probabilities
        ]

    if not matrices:
        raise ValueError("At least one ensemble member is required.")

    reference_shape = matrices[0].shape
    if len(reference_shape) != 2:
        raise ValueError(
            "Member probabilities must have shape [N, C], got "
            f"{tuple(reference_shape)}."
        )
    for index, matrix in enumerate(matrices[1:], start=1):
        if matrix.shape != reference_shape:
            raise ValueError(
                "All ensemble members must produce probabilities with the "
                f"same shape. Member 0 has {tuple(reference_shape)}, while "
                f"member {index} has {tuple(matrix.shape)}."
            )

    stacked = torch.stack(matrices, dim=0)
    return stacked.mean(dim=0)


def validate_ensemble_members(
    members: Sequence[EnsembleMember],
    *,
    expected_standard_members: int | None = None,
    expected_pretrained_members: int | None = None,
) -> None:
    """Validate member identity, class mapping, and optional composition.

    A class-mapping mismatch is fatal because averaging vectors whose class
    indices have different semantics would silently produce invalid results.
    """
    if not isinstance(members, Sequence) or isinstance(members, (str, bytes)):
        raise TypeError("members must be a sequence of EnsembleMember objects.")
    if not members:
        raise ValueError("At least one ensemble member is required.")

    names: set[str] = set()
    mapping_hashes: set[str] = set()
    standard_count = 0
    pretrained_count = 0

    for index, member in enumerate(members):
        if not isinstance(member, EnsembleMember):
            raise TypeError(
                f"Ensemble member {index} must be an EnsembleMember, got "
                f"{type(member).__name__}."
            )
        if member.name in names:
            raise ValueError(f"Duplicate ensemble member name: {member.name!r}.")
        names.add(member.name)
        if member.class_mapping_hash:
            mapping_hashes.add(member.class_mapping_hash)
        if member.pretrained:
            pretrained_count += 1
        else:
            standard_count += 1

    if len(mapping_hashes) > 1:
        raise ValueError(
            "Ensemble members use different class mappings: "
            f"{sorted(mapping_hashes)}."
        )

    if expected_standard_members is not None:
        if expected_standard_members < 0:
            raise ValueError("expected_standard_members must be non-negative.")
        if standard_count != expected_standard_members:
            raise ValueError(
                "Expected "
                f"{expected_standard_members} standard members, found "
                f"{standard_count}."
            )
    if expected_pretrained_members is not None:
        if expected_pretrained_members < 0:
            raise ValueError("expected_pretrained_members must be non-negative.")
        if pretrained_count != expected_pretrained_members:
            raise ValueError(
                "Expected "
                f"{expected_pretrained_members} pretrained members, found "
                f"{pretrained_count}."
            )


class EnsembleEvaluator:
    """Evaluate an ensemble by averaging member-level softmax vectors.

    The evaluator accepts models directly.  This permits training and testing
    on different devices, avoids assuming a checkpoint format in this module,
    and allows callers to verify checkpoint provenance before model creation.
    """

    def __init__(
        self,
        models: Sequence[nn.Module],
        members: Sequence[EnsembleMember],
        *,
        device: torch.device | str | None = None,
        patch_size: int = 224,
        predictor: PatchPredictor | None = None,
    ) -> None:
        if not isinstance(models, Sequence) or isinstance(models, (str, bytes)):
            raise TypeError("models must be a sequence of torch.nn.Module objects.")
        if len(models) != len(members):
            raise ValueError(
                "The number of models must equal the number of ensemble "
                f"members ({len(models)} != {len(members)})."
            )
        validate_ensemble_members(members)

        for index, model in enumerate(models):
            if not isinstance(model, nn.Module):
                raise TypeError(
                    f"Model {index} must be a torch.nn.Module, got "
                    f"{type(model).__name__}."
                )

        self.models = tuple(models)
        self.members = tuple(members)
        self.device = torch.device(device) if device is not None else None
        self.predictor = predictor or PatchPredictor(
            device=self.device, patch_size=patch_size
        )

    def _resolve_device(self, model: nn.Module) -> torch.device:
        if self.device is not None:
            return self.device
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def predict_probabilities(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """Return equal-weight mean member probabilities for ``images``.

        Each member's ten-patch softmax vectors are averaged first.  The
        resulting member vectors are then averaged, exactly matching the
        paper's order of operations.
        """
        if not isinstance(images, torch.Tensor):
            raise TypeError("images must be a torch.Tensor.")
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                "images must have shape [B, 3, H, W], got "
                f"{tuple(images.shape)}."
            )

        member_probabilities: list[torch.Tensor] = []
        for model in self.models:
            model_device = self._resolve_device(model)
            model.eval()
            probabilities = self.predictor.predict_probabilities(
                images.to(device=model_device), model=model
            )
            member_probabilities.append(probabilities.detach().cpu())

        return average_softmax_probabilities(member_probabilities)

    def evaluate(
        self,
        loader: Iterable[Any],
        *,
        num_classes: int | None = None,
        collect_predictions: bool = True,
    ) -> EnsembleEvaluation:
        """Evaluate the ensemble on a labelled data loader.

        The loader must yield batches containing ``images`` and ``labels``.
        Labels are required because ILSVRC-2012 competition-test labels were
        not publicly available; unlabelled competition evaluation should be
        performed by saving predictions and reporting error as ``None``.
        """
        if not isinstance(num_classes, int) or isinstance(num_classes, bool):
            raise TypeError("num_classes must be an integer or None.")
        if num_classes is not None and num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        probability_batches: list[torch.Tensor] = []
        label_batches: list[torch.Tensor] = []
        determined_num_classes = num_classes

        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                images, labels = _unpack_labelled_batch(batch, batch_index)
                probabilities = self.predict_probabilities(images)
                labels = labels.detach().cpu().to(dtype=torch.int64)

                if determined_num_classes is None:
                    determined_num_classes = int(probabilities.shape[1])
                if probabilities.shape[1] != determined_num_classes:
                    raise ValueError(
                        "Ensemble member class count changed between batches: "
                        f"expected {determined_num_classes}, got "
                        f"{probabilities.shape[1]}."
                    )
                if labels.ndim != 1:
                    raise ValueError(
                        f"Batch {batch_index} labels must have shape [B]."
                    )
                if labels.shape[0] != probabilities.shape[0]:
                    raise ValueError(
                        f"Batch {batch_index} has {labels.shape[0]} labels for "
                        f"{probabilities.shape[0]} images."
                    )
                if torch.any(labels < 0) or torch.any(
                    labels >= determined_num_classes
                ):
                    raise ValueError(
                        f"Batch {batch_index} contains labels outside "
                        f"[0, {determined_num_classes})."
                    )

                if collect_predictions:
                    probability_batches.append(probabilities)
                    label_batches.append(labels)

        if determined_num_classes is None:
            raise ValueError("The loader yielded no examples.")

        if collect_predictions:
            probabilities = torch.cat(probability_batches, dim=0)
            labels = torch.cat(label_batches, dim=0)
        else:
            probabilities = torch.empty(
                (0, determined_num_classes), dtype=torch.float32
            )
            labels = torch.empty((0,), dtype=torch.int64)

        return compute_ensemble_metrics(
            probabilities,
            labels,
            member_names=tuple(member.name for member in self.members),
        )


def compute_ensemble_metrics(
    probabilities: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    *,
    member_names: Sequence[str] = (),
) -> EnsembleEvaluation:
    """Compute top-k errors and NLL from averaged class probabilities."""
    probability_tensor = _as_probability_tensor(probabilities)
    if probability_tensor.ndim != 2:
        raise ValueError(
            "probabilities must have shape [N, C], got "
            f"{tuple(probability_tensor.shape)}."
        )

    if isinstance(labels, torch.Tensor):
        label_tensor = labels.detach().cpu().to(dtype=torch.int64)
    else:
        label_tensor = torch.as_tensor(np.asarray(labels), dtype=torch.int64)
    if label_tensor.ndim != 1:
        raise ValueError("labels must have shape [N].")
    if label_tensor.shape[0] != probability_tensor.shape[0]:
        raise ValueError(
            "The number of probability rows and labels must agree."
        )

    num_examples, num_classes = probability_tensor.shape
    if num_examples == 0:
        raise ValueError("At least one example is required.")
    if torch.any(label_tensor < 0) or torch.any(label_tensor >= num_classes):
        raise ValueError(f"labels must be in the range [0, {num_classes}).")

    top1_predictions = probability_tensor.argmax(dim=1)
    top1_correct = top1_predictions.eq(label_tensor)

    if num_classes >= 5:
        top5_indices = torch.topk(
            probability_tensor, k=5, dim=1, largest=True, sorted=True
        ).indices
        top5_correct = top5_indices.eq(label_tensor.unsqueeze(1)).any(dim=1)
    else:
        top5_correct = torch.zeros_like(top1_correct)

    selected_probabilities = probability_tensor[
        torch.arange(num_examples), label_tensor
    ]
    nll = -torch.log(selected_probabilities.clamp_min(torch.finfo(
        torch.float32
    ).tiny))
    if torch.any(selected_probabilities <= 0.0):
        raise ValueError(
            "The true-class probability must be positive for every example."
        )

    top1_accuracy = float(top1_correct.float().mean().item())
    top5_accuracy = float(top5_correct.float().mean().item())
    metrics = ClassificationMetrics(
        num_examples=num_examples,
        num_classes=num_classes,
        top1_correct=int(top1_correct.sum().item()),
        top5_correct=int(top5_correct.sum().item()),
        loss_sum=float(nll.sum().item()),
        per_class_correct=_per_class_correct(top1_correct, label_tensor),
        per_class_count=_per_class_count(label_tensor, num_classes),
    )

    return EnsembleEvaluation(
        member_names=tuple(member_names),
        num_examples=num_examples,
        num_classes=num_classes,
        top1_accuracy=metrics.top1_accuracy(),
        top5_accuracy=metrics.top5_accuracy(),
        top1_error=metrics.top1_error(),
        top5_error=metrics.top5_error(),
        multinomial_nll=metrics.mean_loss(),
        probabilities=probability_tensor.numpy(),
        labels=label_tensor.numpy(),
    )


def save_prediction_archive(
    path: str | Path,
    probabilities: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray | None = None,
    *,
    member_names: Sequence[str] = (),
) -> Path:
    """Save ensemble probabilities and optional labels to a compressed NPZ."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    probability_array = _as_probability_tensor(probabilities).numpy()
    payload: dict[str, np.ndarray] = {
        "probabilities": probability_array,
        "member_names": np.asarray(list(member_names), dtype=np.str_),
    }
    if labels is not None:
        if isinstance(labels, torch.Tensor):
            label_array = labels.detach().cpu().numpy()
        else:
            label_array = np.asarray(labels)
        payload["labels"] = label_array
    np.savez_compressed(destination, **payload)
    return destination


def save_submission_csv(
    path: str | Path,
    predicted_labels: Sequence[int] | torch.Tensor | np.ndarray,
    class_names: Sequence[str],
) -> Path:
    """Write an ILSVRC-style one-indexed competition submission CSV.

    Args:
        path: Destination CSV path.
        predicted_labels: Zero-based predicted class indices.
        class_names: Mapping from zero-based class index to competition class
            name or identifier.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(predicted_labels, torch.Tensor):
        labels = predicted_labels.detach().cpu().numpy().astype(np.int64)
    else:
        labels = np.asarray(predicted_labels).astype(np.int64)
    if labels.ndim != 1:
        raise ValueError("predicted_labels must have shape [N].")

    names = list(class_names)
    if not names:
        raise ValueError("class_names must not be empty.")
    if np.any(labels < 0) or np.any(labels >= len(names)):
        raise ValueError(
            f"predicted_labels must be in the range [0, {len(names)})."
        )

    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["PredictionId", "PredictedClass"])
        for image_index, class_index in enumerate(labels.tolist(), start=1):
            writer.writerow([image_index, names[int(class_index)]])
    return destination


def class_mapping_hash(class_names: Sequence[str]) -> str:
    """Return a stable SHA-256 hash for an ordered class mapping."""
    if not isinstance(class_names, Sequence) or isinstance(
        class_names, (str, bytes)
    ):
        raise TypeError("class_names must be a sequence of strings.")
    digest = hashlib.sha256()
    for class_name in class_names:
        digest.update(str(class_name).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def write_ensemble_metrics(
    path: str | Path,
    metrics: EnsembleEvaluation,
) -> Path:
    """Write the JSON-serializable ensemble metric summary."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(metrics.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return destination


def _as_probability_tensor(
    probabilities: torch.Tensor | np.ndarray,
) -> torch.Tensor:
    if isinstance(probabilities, torch.Tensor):
        tensor = probabilities.detach().cpu().to(dtype=torch.float32)
    elif isinstance(probabilities, np.ndarray):
        if not np.issubdtype(probabilities.dtype, np.number):
            raise TypeError("probabilities must contain numeric values.")
        tensor = torch.as_tensor(probabilities, dtype=torch.float32)
    else:
        raise TypeError(
            "probabilities must be a torch.Tensor or numpy.ndarray."
        )

    if tensor.ndim != 2:
        raise ValueError(
            f"probabilities must have shape [N, C], got {tuple(tensor.shape)}."
        )
    if tensor.shape[0] == 0 or tensor.shape[1] == 0:
        raise ValueError("probabilities must contain at least one example/class.")
    if not torch.isfinite(tensor).all():
        raise ValueError("probabilities must contain only finite values.")
    if torch.any(tensor < 0.0):
        raise ValueError("probabilities must be nonnegative.")
    if not torch.allclose(
        tensor.sum(dim=1),
        torch.ones(tensor.shape[0], dtype=torch.float32),
        atol=1e-5,
        rtol=0.0,
    ):
        raise ValueError(
            "Each probability row must sum approximately to one."
        )
    return tensor


def _unpack_labelled_batch(batch: Any, batch_index: int) -> tuple[
    torch.Tensor, torch.Tensor
]:
    if isinstance(batch, Mapping):
        try:
            images = batch["images"]
            labels = batch["labels"]
        except KeyError as error:
            raise ValueError(
                f"Batch {batch_index} must contain 'images' and 'labels'."
            ) from error
    elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
        images, labels = batch[0], batch[1]
    else:
        raise TypeError(
            f"Batch {batch_index} must be a mapping or a sequence containing "
            "images and labels."
        )

    if not isinstance(images, torch.Tensor):
        raise TypeError(f"Batch {batch_index} images must be a torch.Tensor.")
    if not isinstance(labels, torch.Tensor):
        raise TypeError(f"Batch {batch_index} labels must be a torch.Tensor.")
    return images, labels


def _per_class_count(labels: torch.Tensor, num_classes: int) -> np.ndarray:
    return torch.bincount(labels, minlength=num_classes).numpy().astype(
        np.int64, copy=False
    )


def _per_class_correct(
    top1_correct: torch.Tensor,
    labels: torch.Tensor,
) -> np.ndarray:
    correct_labels = labels[top1_correct]
    return torch.bincount(correct_labels, minlength=top1_correct.shape[0] + 1)[
        : top1_correct.shape[0] + 1
    ].numpy().astype(np.int64, copy=False)[: labels.max().item() + 1]