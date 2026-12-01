## evaluation/evaluator.py
"""Deterministic single-model evaluation for the ImageNet CNN protocol.

The evaluator applies the paper's test-time procedure: each centered image is
represented by ten spatial/reflected views, every view is converted to a
softmax probability vector, and the resulting ten vectors are averaged before
classification metrics are computed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from data.factory import build_dataloader
from evaluation.metrics import ClassificationMetrics, StreamingClassificationMetrics
from evaluation.prediction import PatchPredictor, extract_logits
from model.factory import build_model


try:  # Compatibility with the repository's current prediction module.
    from evaluation.prediction import PatchMode, PredictionResult
except ImportError:  # pragma: no cover - exercised only with older modules.
    from enum import Enum

    class PatchMode(str, Enum):
        """Supported test-time view protocols."""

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
            return np.argmax(self.probabilities, axis=1)

        def topk_classes(self, k: int = 5) -> np.ndarray:
            if k < 1 or k > self.probabilities.shape[1]:
                raise ValueError("k must be between one and the class count.")
            indices = np.argsort(
                -self.probabilities, axis=1, kind="stable"
            )[:, :k]
            return indices

        def mean_loss(self) -> float:
            if self.num_examples <= 0:
                raise ValueError("Mean loss is undefined for an empty result.")
            return self.loss_sum / self.num_examples

        def to_npz_payload(self) -> Dict[str, np.ndarray]:
            payload = {"probabilities": self.probabilities}
            if self.labels is not None:
                payload["labels"] = self.labels
            if self.sample_ids is not None:
                payload["sample_ids"] = self.sample_ids
            return payload


__all__ = [
    "EvaluationConfig",
    "Evaluator",
    "UnlabeledEvaluationResult",
    "evaluate_checkpoint",
    "evaluate_dataset",
    "evaluate_model",
    "validate_checkpoint_compatibility",
    "write_metrics",
]


_NUMERIC_EPSILON = float(np.finfo(np.float64).tiny)
_STATE_DICT_KEYS = (
    "model_state_dict",
    "model_state",
    "state_dict",
    "model",
    "weights",
)


def _as_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}.")
    return value


def _first(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _nested(config: Mapping[str, Any], *keys: str) -> Mapping[str, Any]:
    current: Any = config
    for key in keys:
        if not isinstance(current, Mapping):
            return {}
        current = current.get(key)
    return _as_mapping(current, ".".join(keys))


def _path(value: Any, name: str) -> Optional[Path]:
    if value is None:
        return None
    return Path(str(value)).expanduser()


def _load_class_mapping(path: Path) -> Dict[int, str]:
    """Load a canonical contiguous-index-to-class-name mapping."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    entries: List[Tuple[int, str]] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            try:
                index = int(key)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Class mapping {path} contains a non-integer index {key!r}."
                ) from error
            if isinstance(value, Mapping):
                name = _first(value, "wnid", "class_name", "name", "label")
                if name is None:
                    raise ValueError(
                        f"Class mapping entry {key!r} has no class name."
                    )
            else:
                name = value
            entries.append((index, str(name)))
    elif isinstance(payload, list):
        for entry in payload:
            if not isinstance(entry, Mapping):
                raise ValueError(
                    f"Class mapping {path} list entries must be mappings."
                )
            index = _first(entry, "index", "class_index", "id")
            name = _first(entry, "wnid", "class_name", "name", "label")
            if index is None or name is None:
                raise ValueError(
                    f"Class mapping entries must contain an index and class name."
                )
            entries.append((int(index), str(name)))
    else:
        raise ValueError(
            f"Class mapping {path} must contain a JSON object or list."
        )

    mapping = dict(entries)
    expected = list(range(len(mapping)))
    if sorted(mapping) != expected:
        raise ValueError(
            f"Class mapping {path} must use contiguous indices starting at zero."
        )
    return {index: mapping[index] for index in expected}


def _output_class_count(model: torch.nn.Module) -> Optional[int]:
    for module in reversed(list(model.modules())):
        if isinstance(module, torch.nn.Linear):
            return int(module.out_features)
    return None


def _extract_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in _STATE_DICT_KEYS:
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            return value
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint
    raise ValueError(
        "Checkpoint does not contain a recognized model state dictionary."
    )


def _normalize_mapping(mapping: Mapping[str, Any]) -> Dict[str, str]:
    """Normalize a checkpoint class mapping for semantic comparison."""
    normalized: Dict[str, str] = {}
    for key, value in mapping.items():
        if isinstance(value, Mapping):
            name = _first(value, "wnid", "class_name", "name", "label")
            if name is not None:
                normalized[str(key)] = str(name)
        else:
            normalized[str(key)] = str(value)
    return normalized


def _batch_field(batch: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        if name in batch:
            return batch[name]
    return None


class EvaluationConfig:
    """Configuration adapter consumed by :class:`Evaluator`."""

    def __init__(self, resolved_config: Mapping[str, Any]) -> None:
        if not isinstance(resolved_config, Mapping):
            raise TypeError("resolved_config must be a mapping.")
        self.resolved_config = dict(resolved_config)

        data = _nested(self.resolved_config, "data")
        experiment = _nested(self.resolved_config, "experiment")
        runtime = _nested(self.resolved_config, "runtime")
        loader = _nested(runtime, "data_loader")
        if not loader:
            loader = _nested(self.resolved_config, "data_loader")

        self.dataset = str(
            _first(data, "dataset", "name", "dataset_name")
            or _first(experiment, "dataset", "dataset_name")
            or ""
        )
        self.split = str(
            _first(data, "split", "default_split")
            or _first(experiment, "split")
            or "validation"
        )
        self.model_variant = str(
            _first(experiment, "model_variant", "variant")
            or _first(_nested(self.resolved_config, "model"), "variant")
            or "standard"
        )

        checkpoint_value = _first(
            experiment,
            "checkpoint_path",
            "checkpoint",
            "resume_checkpoint",
        )
        if checkpoint_value is None:
            checkpoint_value = _first(runtime, "checkpoint_path", "checkpoint")
        if checkpoint_value is None:
            checkpoint_value = _first(
                self.resolved_config, "checkpoint_path", "checkpoint"
            )
        self.checkpoint_path = _path(checkpoint_value, "checkpoint path")

        mapping_value = _first(
            data,
            "class_mapping_path",
            "class_index_path",
            "class_mapping_file",
        )
        if mapping_value is None:
            mapping_value = _first(
                experiment,
                "class_mapping_path",
                "class_index_path",
            )
        if mapping_value is None:
            mapping_value = _first(
                self.resolved_config,
                "class_mapping_path",
                "class_index_path",
            )
        self.class_mapping_path = _path(mapping_value, "class mapping path")
        if self.class_mapping_path is None:
            raise ValueError(
                "The resolved configuration must specify a canonical class "
                "mapping path."
            )
        self.class_mapping = _load_class_mapping(self.class_mapping_path)

        device_value = _first(
            runtime,
            "evaluation_device",
            "device",
            "evaluation_devices",
        )
        if device_value is None:
            device_value = _first(
                self.resolved_config, "evaluation_device", "device"
            )
        self.device = str(device_value or "cpu")
        self.devices = self._resolve_devices(self.device)

        batch_value = _first(loader, "batch_size", "evaluation_batch_size")
        if batch_value is None:
            batch_value = _first(runtime, "evaluation_batch_size")
        self.batch_size = int(batch_value) if batch_value is not None else None
        if self.batch_size is not None and self.batch_size <= 0:
            raise ValueError("The evaluation batch size must be positive.")

        self.num_workers = _first(loader, "num_workers", "evaluation_num_workers")
        self.num_workers = (
            int(self.num_workers) if self.num_workers is not None else None
        )
        if self.num_workers is not None and self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")

        self.pin_memory = _first(loader, "pin_memory", "evaluation_pin_memory")
        self.pin_memory = None if self.pin_memory is None else bool(self.pin_memory)

        patch_value = _first(
            runtime,
            "patch_mode",
            "evaluation_patch_mode",
        )
        if patch_value is None:
            patch_value = _first(self.resolved_config, "patch_mode")
        self.patch_mode = PatchMode(str(patch_value or PatchMode.TEN.value).lower())

        cache_value = _first(
            runtime,
            "prediction_cache_path",
            "prediction_path",
            "predictions_path",
        )
        if cache_value is None:
            cache_value = _first(
                self.resolved_config,
                "prediction_cache_path",
                "prediction_path",
                "predictions_path",
            )
        self.prediction_path = _path(cache_value, "prediction cache path")

        metrics_value = _first(
            runtime,
            "metrics_output_path",
            "metrics_path",
        )
        if metrics_value is None:
            metrics_value = _first(
                self.resolved_config,
                "metrics_output_path",
                "metrics_path",
            )
        self.metrics_path = _path(metrics_value, "metrics output path")

    @staticmethod
    def _resolve_devices(value: str) -> List[torch.device]:
        raw = [part.strip() for part in value.split(",") if part.strip()]
        if not raw:
            raw = ["cpu"]
        devices: List[torch.device] = []
        for item in raw:
            device = torch.device(item)
            if device.type == "cuda" and not torch.cuda.is_available():
                device = torch.device("cpu")
            devices.append(device)
        return devices

    def num_classes(self) -> int:
        return len(self.class_mapping)

    def prediction_protocol(self) -> str:
        if self.patch_mode == PatchMode.TEN:
            return "ten_patch_softmax_average"
        return f"{self.patch_mode.value}_patch_softmax_average"


class Evaluator:
    """Evaluate one CNN under the configured test-time protocol."""

    def __init__(
        self,
        config: EvaluationConfig,
        model: Optional[torch.nn.Module] = None,
        dataloader: Optional[torch.utils.data.DataLoader] = None,
    ) -> None:
        if not isinstance(config, EvaluationConfig):
            raise TypeError("config must be an EvaluationConfig instance.")
        self.config = config
        self.device = config.devices[0]

        if model is None:
            model = build_model(config.resolved_config)
            if config.checkpoint_path is None:
                raise ValueError(
                    "A checkpoint path is required when Evaluator builds a model."
                )
            self.load_checkpoint(config.checkpoint_path)
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model must be a torch.nn.Module.")
        self.model = model

        if dataloader is None:
            dataloader = build_dataloader(
                config.resolved_config,
                split=config.split,
                shuffle=False,
            )
        self.dataloader = dataloader
        self._validate_dataloader(self.dataloader)

        model_count = _output_class_count(self.model)
        if model_count is not None and model_count != config.num_classes():
            raise ValueError(
                "Model output dimension does not match the canonical class "
                f"mapping: model={model_count}, mapping={config.num_classes()}."
            )

    @staticmethod
    def _validate_dataloader(dataloader: torch.utils.data.DataLoader) -> None:
        sampler = getattr(dataloader, "sampler", None)
        if isinstance(sampler, torch.utils.data.RandomSampler):
            raise ValueError("The evaluation dataloader must not shuffle examples.")
        if isinstance(sampler, torch.utils.data.DistributedSampler) and sampler.shuffle:
            raise ValueError("The evaluation dataloader must not shuffle examples.")

    def load_checkpoint(self, checkpoint_path: Path | str) -> Dict[str, Any]:
        """Load model weights from a raw or metadata-bearing checkpoint."""
        path = Path(checkpoint_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # Compatibility with older PyTorch releases.
            payload = torch.load(path, map_location="cpu")

        if isinstance(payload, torch.nn.Module):
            raise ValueError("Serialized modules are not supported checkpoints.")
        if not isinstance(payload, Mapping):
            raise ValueError("Checkpoint must contain a mapping.")

        state_dict = _extract_state_dict(payload)
        validate_checkpoint_compatibility(
            payload,
            self.config.class_mapping,
            self.model,
        )
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()
        return dict(payload)

    def evaluate(
        self,
        dataloader: Optional[torch.utils.data.DataLoader] = None,
        patch_mode: Optional[str | PatchMode] = None,
        collect_predictions: bool = True,
        prediction_path: Optional[Path | str] = None,
    ) -> Tuple[ClassificationMetrics, Optional[PredictionResult]]:
        """Evaluate a labeled dataloader and optionally cache predictions."""
        loader = dataloader if dataloader is not None else self.dataloader
        self._validate_dataloader(loader)
        selected_mode = PatchMode(
            str(patch_mode or self.config.patch_mode.value).lower()
        )
        if selected_mode != PatchMode.TEN:
            raise ValueError(
                "The current prediction implementation supports the paper's "
                "ten-patch protocol only."
            )

        num_classes = self.config.num_classes()
        metric_k = (1, 5) if num_classes >= 5 else (1,)
        metrics = StreamingClassificationMetrics(num_classes, top_k=metric_k)

        probability_batches: List[np.ndarray] = []
        label_batches: List[np.ndarray] = []
        sample_id_batches: List[np.ndarray] = []
        loss_sum = 0.0
        num_examples = 0
        has_labels = True

        predictor = PatchPredictor(model=self.model, device=self.device)
        with torch.inference_mode():
            for batch in loader:
                if not isinstance(batch, Mapping):
                    raise TypeError(
                        "Evaluation batches must be mappings containing images."
                    )
                images = _batch_field(batch, ("image", "images", "input", "inputs"))
                labels = _batch_field(batch, ("label", "labels", "target", "targets"))
                sample_ids = _batch_field(
                    batch, ("sample_id", "sample_ids", "id", "ids")
                )
                if images is None:
                    raise KeyError("Evaluation batch does not contain images.")
                if not isinstance(images, torch.Tensor):
                    images = torch.as_tensor(images)

                probabilities = predictor.predict_probabilities(images)
                if probabilities.shape[1] != num_classes:
                    raise ValueError(
                        "Model output dimension does not match the canonical "
                        "class mapping."
                    )

                if labels is None:
                    has_labels = False
                else:
                    if not isinstance(labels, torch.Tensor):
                        labels = torch.as_tensor(labels)
                    labels = labels.to(dtype=torch.int64, device="cpu")
                    if labels.ndim != 1 or labels.shape[0] != probabilities.shape[0]:
                        raise ValueError("Labels must have shape [B].")
                    log_probabilities = torch.clamp(
                        probabilities.to(torch.float64),
                        min=_NUMERIC_EPSILON,
                    ).log()
                    metrics.update(
                        log_probabilities,
                        labels,
                        loss=float(
                            -log_probabilities.gather(
                                1, labels.unsqueeze(1)
                            ).mean().item()
                        ),
                    )
                    if collect_predictions:
                        label_batches.append(labels.numpy().copy())

                if collect_predictions:
                    probability_batches.append(
                        probabilities.detach().cpu().numpy().copy()
                    )
                    if sample_ids is not None:
                        sample_id_batches.append(np.asarray(sample_ids))

                num_examples += int(probabilities.shape[0])

        if num_examples == 0:
            raise ValueError("Cannot report metrics for an empty evaluation set.")
        if not has_labels:
            raise ValueError(
                "The evaluation set is unlabeled; classification metrics require "
                "labels. Use the prediction cache for competition evaluation."
            )

        classification_metrics = metrics.compute()
        if num_classes < 5:
            # With fewer than five classes, every label is in the top-five set.
            object.__setattr__(
                classification_metrics,
                "top5_correct",
                classification_metrics.num_examples,
            )

        result: Optional[PredictionResult] = None
        if collect_predictions:
            probabilities = np.concatenate(probability_batches, axis=0)
            labels = (
                np.concatenate(label_batches, axis=0)
                if label_batches
                else None
            )
            sample_ids = (
                np.concatenate(sample_id_batches, axis=0)
                if sample_id_batches
                else None
            )
            result = PredictionResult(
                probabilities=probabilities,
                labels=labels,
                sample_ids=sample_ids,
                loss_sum=classification_metrics.loss_sum,
                num_examples=num_examples,
            )
            output_path = (
                Path(prediction_path).expanduser()
                if prediction_path is not None
                else self.config.prediction_path
            )
            if output_path is not None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(output_path, **result.to_npz_payload())

        return classification_metrics, result

    def evaluate_labeled(
        self,
        dataloader: Optional[torch.utils.data.DataLoader] = None,
        patch_mode: Optional[str | PatchMode] = None,
    ) -> ClassificationMetrics:
        """Evaluate a labeled set and return aggregate classification metrics."""
        metrics, _ = self.evaluate(
            dataloader=dataloader,
            patch_mode=patch_mode,
            collect_predictions=False,
        )
        return metrics


class UnlabeledEvaluationResult:
    """Predictions for an unlabeled competition test set."""

    def __init__(
        self,
        probabilities: np.ndarray,
        sample_ids: np.ndarray,
        prediction_protocol: str,
    ) -> None:
        probabilities = np.asarray(probabilities)
        sample_ids = np.asarray(sample_ids)
        if probabilities.ndim != 2:
            raise ValueError("probabilities must have shape [N, C].")
        if sample_ids.ndim != 1:
            raise ValueError("sample_ids must have shape [N].")
        if probabilities.shape[0] != sample_ids.shape[0]:
            raise ValueError(
                "The number of probabilities and sample identifiers must agree."
            )
        self.probabilities = probabilities
        self.sample_ids = sample_ids
        self.prediction_protocol = str(prediction_protocol)

    def predicted_classes(self) -> np.ndarray:
        """Return the top-1 class index for every test image."""
        return np.argmax(self.probabilities, axis=1)


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device | str,
    patch_mode: str | PatchMode = PatchMode.TEN,
    num_classes: Optional[int] = None,
) -> Tuple[ClassificationMetrics, Optional[PredictionResult]]:
    """Evaluate a supplied model on a labeled dataloader."""
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    if num_classes is not None and num_classes <= 0:
        raise ValueError("num_classes must be positive.")

    predictor = PatchPredictor(model=model, device=device)
    metrics_accumulator: Optional[StreamingClassificationMetrics] = None
    probability_batches: List[np.ndarray] = []
    label_batches: List[np.ndarray] = []
    loss_sum = 0.0
    num_examples = 0

    with torch.inference_mode():
        for batch in dataloader:
            if not isinstance(batch, Mapping):
                raise TypeError("Evaluation batches must be mappings.")
            images = _batch_field(batch, ("image", "images", "input", "inputs"))
            labels = _batch_field(batch, ("label", "labels", "target", "targets"))
            if images is None:
                raise KeyError("Evaluation batch does not contain images.")
            if labels is None:
                raise ValueError(
                    "Classification metrics require labels; this dataloader "
                    "contains an unlabeled batch."
                )
            if not isinstance(images, torch.Tensor):
                images = torch.as_tensor(images)
            if not isinstance(labels, torch.Tensor):
                labels = torch.as_tensor(labels)
            labels = labels.to(dtype=torch.int64, device="cpu")

            probabilities = predictor.predict_probabilities(images)
            class_count = probabilities.shape[1]
            if num_classes is not None and class_count != num_classes:
                raise ValueError(
                    f"Expected {num_classes} classes, received {class_count}."
                )
            if metrics_accumulator is None:
                metric_k = (1, 5) if class_count >= 5 else (1,)
                metrics_accumulator = StreamingClassificationMetrics(
                    class_count, top_k=metric_k
                )

            log_probabilities = torch.clamp(
                probabilities.to(torch.float64), min=_NUMERIC_EPSILON
            ).log()
            batch_loss = float(
                -log_probabilities.gather(1, labels.unsqueeze(1)).sum().item()
            )
            metrics_accumulator.update(
                log_probabilities,
                labels,
                loss=batch_loss / labels.shape[0],
            )
            loss_sum += batch_loss
            num_examples += int(labels.shape[0])
            probability_batches.append(probabilities.cpu().numpy().copy())
            label_batches.append(labels.numpy().copy())

    if metrics_accumulator is None or num_examples == 0:
        raise ValueError("Cannot evaluate an empty dataloader.")
    metrics = metrics_accumulator.compute()
    if metrics.num_classes < 5:
        object.__setattr__(metrics, "top5_correct", metrics.num_examples)

    result = PredictionResult(
        probabilities=np.concatenate(probability_batches, axis=0),
        labels=np.concatenate(label_batches, axis=0),
        loss_sum=loss_sum,
        num_examples=num_examples,
    )
    return metrics, result


def _summary_from_metrics(
    metrics: ClassificationMetrics,
    resolved_config: Mapping[str, Any],
    split: str,
    checkpoint_path: Optional[Path],
    prediction_protocol: str,
    per_class_path: Optional[Path] = None,
) -> Dict[str, Any]:
    data = _nested(resolved_config, "data")
    dataset = str(
        _first(data, "dataset", "name", "dataset_name")
        or _first(_nested(resolved_config, "experiment"), "dataset")
        or ""
    )
    summary: Dict[str, Any] = {
        "dataset": dataset,
        "split": split,
        "checkpoint": None if checkpoint_path is None else str(checkpoint_path),
        "prediction_protocol": prediction_protocol,
        **metrics.to_dict(),
    }
    if per_class_path is not None:
        summary["per_class_metrics_path"] = str(per_class_path)
    return summary


def evaluate_checkpoint(
    resolved_config: Mapping[str, Any],
    checkpoint_path: Path | str,
    split: str,
    patch_mode: str | PatchMode = PatchMode.TEN,
    save_predictions: bool = True,
) -> Dict[str, Any]:
    """Evaluate a configured checkpoint and optionally persist its artifacts."""
    config = EvaluationConfig(resolved_config)
    dataloader = build_dataloader(
        resolved_config,
        split=split,
        shuffle=False,
    )
    evaluator = Evaluator(config, dataloader=dataloader)
    evaluator.load_checkpoint(checkpoint_path)

    output_path = config.prediction_path
    metrics, result = evaluator.evaluate(
        dataloader=dataloader,
        patch_mode=patch_mode,
        collect_predictions=True,
        prediction_path=output_path,
    )
    summary = _summary_from_metrics(
        metrics,
        resolved_config,
        split,
        Path(checkpoint_path).expanduser(),
        config.prediction_protocol(),
    )
    if save_predictions and output_path is not None:
        summary["prediction_cache_path"] = str(output_path)
    if config.metrics_path is not None:
        write_metrics(summary, config.metrics_path)
    return summary


def evaluate_dataset(
    resolved_config: Mapping[str, Any],
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    split: str,
    patch_mode: str | PatchMode = PatchMode.TEN,
    output_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Evaluate a supplied model and optionally write evaluation artifacts."""
    config = EvaluationConfig(resolved_config)
    evaluator = Evaluator(config, model=model, dataloader=dataloader)

    metrics_path: Optional[Path] = None
    predictions_path: Optional[Path] = None
    per_class_path: Optional[Path] = None
    if output_dir is not None:
        directory = Path(output_dir).expanduser()
        metrics_path = directory / "metrics.json"
        predictions_path = directory / "predictions.npz"
        per_class_path = directory / "per_class_metrics.json"

    metrics, _ = evaluator.evaluate(
        dataloader=dataloader,
        patch_mode=patch_mode,
        collect_predictions=True,
        prediction_path=predictions_path,
    )
    summary = _summary_from_metrics(
        metrics,
        resolved_config,
        split,
        config.checkpoint_path,
        config.prediction_protocol(),
        per_class_path,
    )
    if predictions_path is not None:
        summary["prediction_cache_path"] = str(predictions_path)
    if per_class_path is not None:
        per_class_path.parent.mkdir(parents=True, exist_ok=True)
        with per_class_path.open("w", encoding="utf-8") as handle:
            json.dump(
                metrics.per_class_payload(),
                handle,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            handle.write("\n")
    if metrics_path is not None:
        write_metrics(summary, metrics_path)
    return summary


def write_metrics(metrics: Dict[str, Any], path: Path | str) -> Path:
    """Write a deterministic, finite JSON metrics summary."""
    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def validate(value: Any, location: str) -> None:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                validate(nested, f"{location}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, nested in enumerate(value):
                validate(nested, f"{location}[{index}]")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Metric at {location} is not finite.")

    validate(metrics, "metrics")
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            metrics,
            handle,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        handle.write("\n")
    return output_path


def validate_checkpoint_compatibility(
    checkpoint: Mapping[str, Any],
    class_mapping: Mapping[str, Any],
    model: torch.nn.Module,
) -> None:
    """Reject checkpoints whose class or architecture metadata is incompatible."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint must be a mapping.")
    if not isinstance(class_mapping, Mapping):
        raise TypeError("class_mapping must be a mapping.")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    model_count = _output_class_count(model)
    if model_count is None:
        raise ValueError("Could not determine the model output class count.")
    if model_count != len(class_mapping):
        raise ValueError(
            "Model output class count does not equal the canonical mapping size."
        )

    canonical = _normalize_mapping(class_mapping)
    checkpoint_mapping: Optional[Mapping[str, Any]] = None
    for key in ("class_mapping", "class_index", "classes", "class_names"):
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            checkpoint_mapping = value
            break
    if checkpoint_mapping is not None:
        if _normalize_mapping(checkpoint_mapping) != canonical:
            raise ValueError(
                "Checkpoint class mapping does not match the canonical mapping."
            )

    checkpoint_class_count = _first(
        checkpoint,
        "num_classes",
        "class_count",
        "number_of_classes",
    )
    if checkpoint_class_count is not None:
        if int(checkpoint_class_count) != len(class_mapping):
            raise ValueError(
                "Checkpoint class count does not match the canonical mapping."
            )

    checkpoint_variant = _first(
        checkpoint,
        "model_variant",
        "variant",
        "architecture_variant",
    )
    if checkpoint_variant is not None:
        configured_variant = str(
            _first(_nested(checkpoint, "metadata"), "model_variant")
            or checkpoint_variant
        )
        if str(checkpoint_variant).lower() != configured_variant.lower():
            raise ValueError("Checkpoint model variant metadata is inconsistent.")

    architecture = checkpoint.get("architecture")
    if isinstance(architecture, Mapping):
        architecture_classes = _first(architecture, "num_classes", "class_count")
        if architecture_classes is not None:
            if int(architecture_classes) != len(class_mapping):
                raise ValueError(
                    "Checkpoint architecture class count is incompatible."
                )