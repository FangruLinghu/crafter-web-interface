## baselines/cnn_ensemble.py
"""Checkpoint definitions and evaluation for the paper's CNN ensembles.

The ensemble follows Algorithm G exactly.  Each member first averages the
softmax vectors produced by the ten spatial/reflection views.  The resulting
member-level probability vectors are then averaged with equal weights.

This module deliberately does not train models.  It validates checkpoint
compatibility, builds models from the resolved configuration, and evaluates
one standard CNN, five standard CNNs, one Fall-2011-pretrained CNN, or seven
CNNs consisting of five standard and two pretrained members.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from evaluation.ensembles import (
    EnsembleEvaluator,
    EnsembleMember,
    average_softmax_probabilities,
    save_prediction_archive,
)
from evaluation.metrics import ClassificationMetrics
from evaluation.prediction import PatchPredictor
from model import factory as model_factory
from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.logging import get_logger


_MEMBER_VARIANTS = frozenset({"standard", "pretrained"})
_PRETRAINING_DATASET = "imagenet_fall2011"
_PRETRAINING_CLASS_COUNT = 22_000
_FINETUNING_DATASET = "ilsvrc2012"
_FINETUNING_CLASS_COUNT = 1_000


class CNNEnsembleDefinition:
    """Validated collection of checkpoint files used by a CNN ensemble.

    The definition accepts checkpoint specifications from either resolved
    configuration keys or checkpoint metadata.  It never opens validation or
    test labels and never modifies a checkpoint.
    """

    def __init__(self, config: dict[str, Any], seed: int = 0) -> None:
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError("seed must be an integer.")
        if seed < 0:
            raise ValueError("seed must be non-negative.")

        self.config = config
        self.seed = seed
        self.ensemble_type = self._read_ensemble_type(config)
        self._members: list[EnsembleMember] = []
        self._metadata: list[dict[str, Any]] = []
        self._load_members()

    def member_paths(self) -> list[str]:
        """Return checkpoint paths in ensemble averaging order."""
        return [str(member.checkpoint_path) for member in self._members]

    def member_metadata(self) -> list[dict[str, Any]]:
        """Return a JSON-serializable metadata record for every member."""
        return [dict(metadata) for metadata in self._metadata]

    @property
    def members(self) -> tuple[EnsembleMember, ...]:
        """Return validated ensemble member descriptors."""
        return tuple(self._members)

    def _load_members(self) -> None:
        specifications = self._member_specifications(self.config)
        expected_counts = {
            "one_standard": (1, 0),
            "five_standard": (5, 0),
            "one_pretrained": (0, 1),
            "seven": (5, 2),
        }
        expected_standard, expected_pretrained = expected_counts[
            self.ensemble_type
        ]

        if len(specifications) != expected_standard + expected_pretrained:
            raise ValueError(
                f"Ensemble type {self.ensemble_type!r} requires "
                f"{expected_standard + expected_pretrained} checkpoints; "
                f"found {len(specifications)}."
            )

        standard_count = 0
        pretrained_count = 0
        mapping_hashes: set[str] = set()
        preprocessing_hashes: set[str] = set()
        names: set[str] = set()

        for index, specification in enumerate(specifications):
            path = self._checkpoint_path(specification, index)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Ensemble checkpoint does not exist: {path}."
                )

            checkpoint = load_checkpoint(path, map_location="cpu")
            metadata = self._extract_metadata(checkpoint)
            member_type = self._read_member_type(specification, metadata)
            if member_type not in _MEMBER_VARIANTS:
                raise ValueError(
                    f"Ensemble member {index} has unsupported variant "
                    f"{member_type!r}."
                )

            if member_type == "standard":
                standard_count += 1
            else:
                pretrained_count += 1

            mapping_hash = self._metadata_value(
                metadata,
                "class_mapping_hash",
                "class_mapping",
            )
            if mapping_hash:
                mapping_hashes.add(str(mapping_hash))

            preprocessing_hash = self._metadata_value(
                metadata,
                "preprocessing_hash",
                "preprocessing",
            )
            if preprocessing_hash:
                preprocessing_hashes.add(str(preprocessing_hash))

            member_name = str(
                specification.get("name", f"member_{index}")
            )
            if member_name in names:
                raise ValueError(
                    f"Duplicate ensemble member name: {member_name!r}."
                )
            names.add(member_name)

            member_seed = specification.get("seed", metadata.get("seed", seed))
            if not isinstance(member_seed, int) or isinstance(member_seed, bool):
                raise TypeError(
                    f"Ensemble member {index} seed must be an integer."
                )
            if member_seed < 0:
                raise ValueError(
                    f"Ensemble member {index} seed must be non-negative."
                )

            if member_type == "pretrained":
                self._validate_pretrained_metadata(metadata, index)

            self._members.append(
                EnsembleMember(
                    checkpoint_path=path,
                    name=member_name,
                    variant=member_type,
                    seed=member_seed,
                    pretrained=member_type == "pretrained",
                    class_mapping_hash=str(mapping_hash or ""),
                )
            )
            self._metadata.append(
                {
                    "index": index,
                    "name": member_name,
                    "checkpoint_path": str(path),
                    "variant": member_type,
                    "pretrained": member_type == "pretrained",
                    "seed": member_seed,
                    "class_mapping_hash": mapping_hash,
                    "preprocessing_hash": preprocessing_hash,
                    "metadata": metadata,
                }
            )

        if standard_count != expected_standard:
            raise ValueError(
                f"Ensemble type {self.ensemble_type!r} requires "
                f"{expected_standard} standard members; found "
                f"{standard_count}."
            )
        if pretrained_count != expected_pretrained:
            raise ValueError(
                f"Ensemble type {self.ensemble_type!r} requires "
                f"{expected_pretrained} pretrained members; found "
                f"{pretrained_count}."
            )
        if len(mapping_hashes) > 1:
            raise ValueError(
                "Ensemble checkpoints use different class mappings: "
                f"{sorted(mapping_hashes)}."
            )
        if len(preprocessing_hashes) > 1:
            raise ValueError(
                "Ensemble checkpoints use different preprocessing metadata: "
                f"{sorted(preprocessing_hashes)}."
            )

    @staticmethod
    def _read_ensemble_type(config: Mapping[str, Any]) -> str:
        ensemble = config.get("ensemble", config.get("cnn_ensemble", {}))
        if not isinstance(ensemble, Mapping):
            raise TypeError("ensemble configuration must be a mapping.")

        raw_type = ensemble.get(
            "type",
            ensemble.get(
                "variant",
                ensemble.get("definition", ensemble.get("name")),
            ),
        )
        aliases = {
            "one": "one_standard",
            "single": "one_standard",
            "standard": "one_standard",
            "one_standard": "one_standard",
            "five": "five_standard",
            "five_standard": "five_standard",
            "pretrained": "one_pretrained",
            "one_pretrained": "one_pretrained",
            "seven": "seven",
            "seven_models": "seven",
        }
        if raw_type is None:
            standard = ensemble.get("standard_checkpoints", [])
            pretrained = ensemble.get("pretrained_checkpoints", [])
            if len(standard) == 5 and len(pretrained) == 2:
                return "seven"
            if len(standard) == 5:
                return "five_standard"
            if len(standard) == 1 and not pretrained:
                return "one_standard"
            if len(pretrained) == 1 and not standard:
                return "one_pretrained"
            raise ValueError(
                "Unable to determine CNN ensemble type; explicitly configure "
                "ensemble.type."
            )
        if not isinstance(raw_type, str):
            raise TypeError("ensemble.type must be a string.")
        normalized = raw_type.strip().lower().replace("-", "_")
        if normalized not in aliases:
            raise ValueError(
                f"Unsupported ensemble type {raw_type!r}. Expected one of "
                "one_standard, five_standard, one_pretrained, or seven."
            )
        return aliases[normalized]

    @staticmethod
    def _member_specifications(
        config: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        ensemble = config.get("ensemble", config.get("cnn_ensemble", {}))
        if not isinstance(ensemble, Mapping):
            raise TypeError("ensemble configuration must be a mapping.")

        raw_members = ensemble.get("members")
        if raw_members is None:
            standard = ensemble.get("standard_checkpoints", [])
            pretrained = ensemble.get("pretrained_checkpoints", [])
            if not isinstance(standard, Sequence) or isinstance(
                standard, (str, bytes)
            ):
                raise TypeError("standard_checkpoints must be a sequence.")
            if not isinstance(pretrained, Sequence) or isinstance(
                pretrained, (str, bytes)
            ):
                raise TypeError("pretrained_checkpoints must be a sequence.")
            raw_members = []
            for value in standard:
                raw_members.append(
                    value
                    if isinstance(value, Mapping)
                    else {"checkpoint_path": value}
                )
            for value in pretrained:
                specification = (
                    value
                    if isinstance(value, Mapping)
                    else {"checkpoint_path": value}
                )
                specification = dict(specification)
                specification.setdefault("variant", "pretrained")
                raw_members.append(specification)

        if not isinstance(raw_members, Sequence) or isinstance(
            raw_members, (str, bytes)
        ):
            raise TypeError("ensemble.members must be a sequence.")
        members: list[dict[str, Any]] = []
        for index, value in enumerate(raw_members):
            if isinstance(value, Mapping):
                members.append(dict(value))
            elif isinstance(value, (str, Path)):
                members.append({"checkpoint_path": str(value)})
            else:
                raise TypeError(
                    f"Ensemble member {index} must be a mapping or path."
                )
        return members

    @staticmethod
    def _checkpoint_path(
        specification: Mapping[str, Any], index: int
    ) -> Path:
        value = specification.get(
            "checkpoint_path",
            specification.get("path", specification.get("checkpoint")),
        )
        if value is None:
            raise ValueError(
                f"Ensemble member {index} does not specify checkpoint_path."
            )
        return Path(str(value)).expanduser().resolve()

    @staticmethod
    def _extract_metadata(checkpoint: Any) -> dict[str, Any]:
        if not isinstance(checkpoint, Mapping):
            raise TypeError("Checkpoint contents must be a mapping.")
        metadata = checkpoint.get("metadata", checkpoint.get("config_metadata", {}))
        if not isinstance(metadata, Mapping):
            raise TypeError("Checkpoint metadata must be a mapping.")
        return dict(metadata)

    @staticmethod
    def _metadata_value(metadata: Mapping[str, Any], *names: str) -> Any:
        for name in names:
            if name in metadata and metadata[name] is not None:
                return metadata[name]
        return None

    @staticmethod
    def _read_member_type(
        specification: Mapping[str, Any], metadata: Mapping[str, Any]
    ) -> str:
        value = specification.get(
            "variant",
            specification.get("type", specification.get("pretrained")),
        )
        if value is None:
            value = metadata.get("variant", metadata.get("model_variant"))
        if isinstance(value, bool):
            return "pretrained" if value else "standard"
        if value is None:
            return "standard"
        if not isinstance(value, str):
            raise TypeError("Ensemble member variant must be a string.")
        normalized = value.strip().lower().replace("-", "_")
        if normalized in {"standard", "ilsvrc", "ilsvrc2012"}:
            return "standard"
        if normalized in {
            "pretrained",
            "pretrained_finetuned",
            "fall2011_pretrained",
            "ilsvrc2012_pretrained",
        }:
            return "pretrained"
        raise ValueError(f"Unsupported member variant: {value!r}.")

    @staticmethod
    def _validate_pretrained_metadata(
        metadata: Mapping[str, Any], index: int
    ) -> None:
        pretraining_dataset = CNNEnsembleDefinition._metadata_value(
            metadata,
            "pretraining_dataset",
            "pretrained_dataset",
        )
        if pretraining_dataset is not None:
            normalized = str(pretraining_dataset).lower().replace("-", "_")
            if normalized not in {
                _PRETRAINING_DATASET,
                "fall_2011",
                "imagenet2011",
            }:
                raise ValueError(
                    f"Pretrained member {index} was not pretrained on "
                    "ImageNet Fall 2011."
                )

        pretraining_class_count = CNNEnsembleDefinition._metadata_value(
            metadata,
            "pretraining_class_count",
            "pretrained_num_classes",
        )
        if (
            pretraining_class_count is not None
            and int(pretraining_class_count) != _PRETRAINING_CLASS_COUNT
        ):
            raise ValueError(
                f"Pretrained member {index} must record a "
                f"{_PRETRAINING_CLASS_COUNT}-way pretraining output."
            )

        finetuning_dataset = CNNEnsembleDefinition._metadata_value(
            metadata,
            "finetuning_dataset",
            "fine_tuning_dataset",
        )
        if finetuning_dataset is not None:
            normalized = str(finetuning_dataset).lower().replace("-", "_")
            if normalized not in {
                _FINETUNING_DATASET,
                "ilsvrc_2012",
                "ilsvrc2012",
            }:
                raise ValueError(
                    f"Pretrained member {index} was not fine-tuned on "
                    "ILSVRC-2012."
                )

        finetuning_class_count = CNNEnsembleDefinition._metadata_value(
            metadata,
            "finetuning_class_count",
            "fine_tuning_class_count",
        )
        if (
            finetuning_class_count is not None
            and int(finetuning_class_count) != _FINETUNING_CLASS_COUNT
        ):
            raise ValueError(
                f"Pretrained member {index} must have a "
                f"{_FINETUNING_CLASS_COUNT}-way fine-tuned output."
            )

        provenance = CNNEnsembleDefinition._metadata_value(
            metadata,
            "fine_tuning_provenance",
            "finetuning_provenance",
        )
        if not provenance:
            raise ValueError(
                f"Pretrained member {index} does not record fine-tuning "
                "provenance."
            )


class CNNEnsembleExperiment:
    """Evaluate a validated CNN checkpoint ensemble."""

    def __init__(self, config: dict[str, Any], seed: int = 0) -> None:
        if not isinstance(config, dict):
            raise TypeError("config must be a dictionary.")
        self.config = config
        self.seed = seed
        self.definition = CNNEnsembleDefinition(config, seed=seed)
        self.output_dir: Path | None = None
        self.logger = get_logger(__name__)

    def run(self) -> dict[str, Any]:
        """Evaluate members, compute disagreement, and save all artifacts."""
        output_dir = self._resolve_output_dir()
        self.output_dir = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        loader = self._build_evaluation_loader()
        device = self._resolve_device()
        models = self._build_models(device)

        member_probabilities, labels = self._predict_members(
            models, loader, device
        )
        ensemble_probabilities = average_softmax_probabilities(
            member_probabilities
        ).numpy()

        ensemble_metrics = self._compute_metrics(
            ensemble_probabilities, labels
        )
        individual_metrics = [
            self._compute_metrics(probabilities.numpy(), labels)
            for probabilities in member_probabilities
        ]
        disagreement = self._compute_disagreement(member_probabilities)

        save_prediction_archive(
            output_dir / "predictions.npz",
            ensemble_probabilities,
            labels,
            member_names=[member.name for member in self.definition.members],
        )
        np.savez_compressed(
            output_dir / "member_predictions.npz",
            **{
                f"member_{index}": probabilities.numpy()
                for index, probabilities in enumerate(member_probabilities)
            },
            labels=labels.numpy(),
        )

        metrics_payload = {
            "experiment": self._experiment_name(),
            "baseline": "cnn_ensemble",
            "provenance": "paper",
            "dataset": self._dataset_metadata(),
            "model": {
                "ensemble_type": self.definition.ensemble_type,
                "num_members": len(self.definition.members),
                "members": self.definition.member_metadata(),
                "test_time_views": 10,
                "averaging": "equal_mean_probabilities",
            },
            "evaluation": {
                "top1_error": ensemble_metrics["top1_error"],
                "top5_error": ensemble_metrics["top5_error"],
                "loss": ensemble_metrics["mean_loss"],
                "individual_members": individual_metrics,
                "ensemble": ensemble_metrics,
                "disagreement": disagreement,
            },
            "paper_reference": self._paper_reference(),
            "artifacts": {
                "predictions": str(output_dir / "predictions.npz"),
                "member_predictions": str(
                    output_dir / "member_predictions.npz"
                ),
                "member_metrics": str(output_dir / "member_metrics.csv"),
                "resolved_config": str(output_dir / "config_resolved.yaml"),
                "provenance": str(output_dir / "provenance.json"),
            },
        }
        self._write_json(output_dir / "metrics.json", metrics_payload)
        self._write_member_metrics(
            output_dir / "member_metrics.csv", individual_metrics
        )
        self._write_json(
            output_dir / "provenance.json",
            {
                "experiment": self._experiment_name(),
                "baseline": "cnn_ensemble",
                "provenance": "paper",
                "prediction_protocol": "ten_patch_mean_softmax_then_equal_member_mean",
                "members": self.definition.member_metadata(),
            },
        )
        self._write_resolved_config(output_dir / "config_resolved.yaml")
        return metrics_payload

    def build_submission(self, test_predictions: Any) -> str:
        """Build an ILSVRC-style submission from ensemble probabilities.

        Args:
            test_predictions: Either a probability matrix with shape
                ``[N, C]`` or a sequence of integer class indices.

        Returns:
            The contents of the competition submission CSV.
        """
        if isinstance(test_predictions, torch.Tensor):
            array = test_predictions.detach().cpu().numpy()
        else:
            array = np.asarray(test_predictions)
        if array.ndim == 2:
            predictions = array.argmax(axis=1).astype(np.int64)
        elif array.ndim == 1:
            predictions = array.astype(np.int64)
        else:
            raise ValueError(
                "test_predictions must have shape [N, C] or [N]."
            )

        class_names = self._class_names()
        if not class_names:
            raise ValueError(
                "The resolved configuration does not provide a class mapping."
            )
        if np.any(predictions < 0) or np.any(predictions >= len(class_names)):
            raise ValueError("Predicted class index is outside the class mapping.")

        from io import StringIO

        buffer = StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["PredictionId", "PredictedClass"])
        for prediction_id, class_index in enumerate(predictions, start=1):
            writer.writerow([prediction_id, class_names[int(class_index)]])
        return buffer.getvalue()

    def _predict_members(
        self,
        models: Sequence[nn.Module],
        loader: Any,
        device: torch.device,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        del device
        predictor = PatchPredictor(device=None)
        probability_batches: list[list[np.ndarray]] = [
            [] for _ in models
        ]
        label_batches: list[np.ndarray] = []

        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                images, labels = self._unpack_batch(batch, batch_index)
                for member_index, model in enumerate(models):
                    model.eval()
                    probabilities = predictor.predict_probabilities(
                        images, model=model
                    )
                    probability_batches[member_index].append(
                        probabilities.detach().cpu().numpy()
                    )
                label_batches.append(labels.detach().cpu().numpy())

        if not label_batches:
            raise ValueError("The evaluation loader yielded no examples.")

        members = [
            np.concatenate(batches, axis=0)
            for batches in probability_batches
        ]
        labels = np.concatenate(label_batches, axis=0)
        if len({array.shape for array in members}) != 1:
            raise ValueError("Ensemble members produced inconsistent shapes.")
        return members, labels

    @staticmethod
    def _unpack_batch(batch: Any, batch_index: int) -> tuple[
        torch.Tensor, torch.Tensor
    ]:
        if isinstance(batch, Mapping):
            try:
                images = batch["images"]
                labels = batch["labels"]
            except KeyError as error:
                raise ValueError(
                    f"Batch {batch_index} requires 'images' and 'labels'."
                ) from error
        elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
            images, labels = batch[0], batch[1]
        else:
            raise TypeError(
                f"Batch {batch_index} must be a mapping or a tuple/list."
            )
        if not isinstance(images, torch.Tensor) or not isinstance(
            labels, torch.Tensor
        ):
            raise TypeError("Batch images and labels must be torch.Tensors.")
        return images, labels

    def _build_models(self, device: torch.device) -> list[nn.Module]:
        models: list[nn.Module] = []
        for index, member in enumerate(self.definition.members):
            checkpoint = load_checkpoint(
                member.checkpoint_path, map_location="cpu"
            )
            model_config = self._model_config(checkpoint, member.variant)
            model = model_factory.build_model(model_config)
            if not isinstance(model, nn.Module):
                raise TypeError(
                    f"Model factory returned {type(model).__name__} for "
                    f"ensemble member {index}."
                )

            state_dict = checkpoint.get(
                "model_state_dict",
                checkpoint.get("model", checkpoint.get("state_dict")),
            )
            if not isinstance(state_dict, Mapping):
                raise ValueError(
                    f"Checkpoint {member.checkpoint_path} has no model state."
                )
            model.load_state_dict(state_dict, strict=True)
            model.to(device)
            model.eval()
            models.append(model)
        return models

    def _model_config(
        self, checkpoint: Mapping[str, Any], variant: str
    ) -> dict[str, Any]:
        metadata = self.definition._extract_metadata(checkpoint)
        architecture = metadata.get("architecture")
        if isinstance(architecture, Mapping):
            model_config = dict(self.config)
            model_section = dict(model_config.get("model", {}))
            model_section.update(architecture)
            model_config["model"] = model_section
            model_config["model_variant"] = variant
            return model_config
        return self.config

    def _build_evaluation_loader(self) -> Any:
        from data import factory as data_factory

        evaluation = self.config.get("evaluation", {})
        if not isinstance(evaluation, Mapping):
            raise TypeError("evaluation configuration must be a mapping.")
        split = str(evaluation.get("split", "validation"))
        loader = data_factory.build_dataloader(self.config, split=split)
        if loader is None:
            raise ValueError(
                f"data.factory did not construct the {split!r} loader."
            )
        return loader

    def _resolve_output_dir(self) -> Path:
        configured = self.config.get("output_dir")
        if configured is None:
            experiment = self.config.get("experiment", {})
            if isinstance(experiment, Mapping):
                configured = experiment.get("output_dir")
        if configured is None:
            raise ValueError(
                "The resolved configuration must specify output_dir."
            )
        return Path(str(configured)).expanduser().resolve()

    @staticmethod
    def _resolve_device() -> torch.device:
        configured = torch.cuda.is_available()
        return torch.device("cuda" if configured else "cpu")

    @staticmethod
    def _compute_metrics(
        probabilities: np.ndarray, labels: np.ndarray
    ) -> dict[str, Any]:
        if probabilities.ndim != 2:
            raise ValueError("probabilities must have shape [N, C].")
        if labels.ndim != 1 or labels.shape[0] != probabilities.shape[0]:
            raise ValueError("labels must have shape [N] matching predictions.")
        num_classes = probabilities.shape[1]
        top1 = probabilities.argmax(axis=1)
        top1_correct = top1 == labels
        if num_classes >= 5:
            top5 = np.argpartition(probabilities, -5, axis=1)[:, -5:]
            top5_correct = np.any(top5 == labels[:, None], axis=1)
        else:
            top5_correct = np.zeros_like(top1_correct)
        selected = probabilities[np.arange(len(labels)), labels]
        loss = float(-np.log(np.clip(selected, 1e-12, 1.0)).mean())
        metrics = ClassificationMetrics(
            num_examples=int(len(labels)),
            num_classes=int(num_classes),
            top1_correct=int(top1_correct.sum()),
            top5_correct=int(top5_correct.sum()),
            loss_sum=float(
                -np.log(np.clip(selected, 1e-12, 1.0)).sum()
            ),
            per_class_correct=None,
            per_class_count=None,
        )
        return {
            "num_examples": int(len(labels)),
            "num_classes": int(num_classes),
            "top1_accuracy": float(metrics.top1_accuracy()),
            "top1_error": float(metrics.top1_error()),
            "top5_accuracy": float(metrics.top5_accuracy()),
            "top5_error": float(metrics.top5_error()),
            "mean_loss": loss,
        }

    @staticmethod
    def _compute_disagreement(
        member_probabilities: Sequence[np.ndarray],
    ) -> dict[str, Any]:
        if len(member_probabilities) < 2:
            return {
                "mean_pairwise_js_divergence": 0.0,
                "mean_ensemble_entropy": 0.0,
                "mean_member_entropy": 0.0,
                "mean_top1_disagreement_fraction": 0.0,
            }

        entropies = []
        predictions = []
        for probabilities in member_probabilities:
            probabilities = np.clip(probabilities.astype(np.float64), 1e-12, 1.0)
            entropies.append(
                -np.sum(probabilities * np.log(probabilities), axis=1)
            )
            predictions.append(probabilities.argmax(axis=1))

        pairwise_divergences = []
        for first in range(len(member_probabilities)):
            for second in range(first + 1, len(member_probabilities)):
                p = np.clip(
                    member_probabilities[first].astype(np.float64), 1e-12, 1.0
                )
                q = np.clip(
                    member_probabilities[second].astype(np.float64), 1e-12, 1.0
                )
                m = 0.5 * (p + q)
                pairwise_divergences.append(
                    0.5
                    * (
                        np.sum(p * np.log(p / m), axis=1)
                        + np.sum(q * np.log(q / m), axis=1)
                    )
                )

        stacked = np.stack(member_probabilities, axis=0)
        ensemble = stacked.mean(axis=0)
        ensemble_entropy = -np.sum(
            np.clip(ensemble, 1e-12, 1.0)
            * np.log(np.clip(ensemble, 1e-12, 1.0)),
            axis=1,
        )
        disagreement_count = sum(
            int(
                np.count_nonzero(
                    predictions[first] != predictions[second]
                )
            )
            for first in range(len(predictions))
            for second in range(first + 1, len(predictions))
        )
        pair_count = len(labels) * (
            len(predictions) * (len(predictions) - 1) // 2
        )
        return {
            "mean_pairwise_js_divergence": float(
                np.mean(np.concatenate(pairwise_divergences))
            ),
            "mean_ensemble_entropy": float(np.mean(ensemble_entropy)),
            "mean_member_entropy": float(np.mean(np.concatenate(entropies))),
            "mean_top1_disagreement_fraction": (
                float(disagreement_count / pair_count)
                if pair_count
                else 0.0
            ),
        }

    def _class_names(self) -> list[str]:
        data = self.config.get("data", {})
        if isinstance(data, Mapping):
            class_names = data.get("class_names")
            if isinstance(class_names, Sequence) and not isinstance(
                class_names, (str, bytes)
            ):
                return [str(name) for name in class_names]
        mapping = self.config.get("class_mapping")
        if isinstance(mapping, Mapping):
            return [str(value) for _, value in sorted(mapping.items())]
        return []

    def _experiment_name(self) -> str:
        experiment = self.config.get("experiment", {})
        if isinstance(experiment, Mapping):
            name = experiment.get("name")
            if name:
                return str(name)
        return str(self.definition.ensemble_type)

    def _dataset_metadata(self) -> dict[str, Any]:
        data = self.config.get("data", {})
        if not isinstance(data, Mapping):
            return {}
        selected = {
            key: data[key]
            for key in ("name", "dataset", "split", "num_classes")
            if key in data
        }
        evaluation = self.config.get("evaluation", {})
        if isinstance(evaluation, Mapping) and "split" in evaluation:
            selected["split"] = evaluation["split"]
        return selected

    def _paper_reference(self) -> dict[str, float | None]:
        references = {
            "one_standard": {"top1_error": 0.407, "top5_error": 0.182},
            "five_standard": {"top1_error": 0.381, "top5_error": 0.164},
            "one_pretrained": {"top1_error": 0.390, "top5_error": 0.166},
            "seven": {"top1_error": 0.367, "top5_error": 0.154},
        }
        return references[self.definition.ensemble_type]

    @staticmethod
    def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")

    @staticmethod
    def _write_member_metrics(
        path: Path, member_metrics: Sequence[Mapping[str, Any]]
    ) -> None:
        fieldnames = [
            "member_index",
            "member_name",
            "num_examples",
            "num_classes",
            "top1_accuracy",
            "top1_error",
            "top5_accuracy",
            "top5_error",
            "mean_loss",
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for index, metrics in enumerate(member_metrics):
                row = {"member_index": index, "member_name": f"member_{index}"}
                row.update(metrics)
                writer.writerow(row)

    def _write_resolved_config(self, path: Path) -> None:
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError(
                "PyYAML is required to write config_resolved.yaml."
            ) from error
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.config, handle, sort_keys=False)


def make_five_cnn_definition(config: dict[str, Any]) -> CNNEnsembleDefinition:
    """Create a definition containing exactly five standard CNN checkpoints."""
    resolved = json.loads(json.dumps(config))
    ensemble = resolved.setdefault("ensemble", {})
    ensemble["type"] = "five_standard"
    ensemble.pop("pretrained_checkpoints", None)
    return CNNEnsembleDefinition(resolved)


def make_seven_cnn_definition(config: dict[str, Any]) -> CNNEnsembleDefinition:
    """Create a definition containing five standard and two pretrained CNNs."""
    resolved = json.loads(json.dumps(config))
    ensemble = resolved.setdefault("ensemble", {})
    ensemble["type"] = "seven"
    standard = ensemble.get("standard_checkpoints", [])
    pretrained = ensemble.get("pretrained_checkpoints", [])
    if not isinstance(standard, Sequence) or isinstance(standard, (str, bytes)):
        raise TypeError("standard_checkpoints must be a sequence.")
    if not isinstance(pretrained, Sequence) or isinstance(pretrained, (str, bytes)):
        raise TypeError("pretrained_checkpoints must be a sequence.")
    if len(standard) != 5:
        raise ValueError("The seven-CNN ensemble requires five standard CNNs.")
    if len(pretrained) != 2:
        raise ValueError("The seven-CNN ensemble requires two pretrained CNNs.")
    return CNNEnsembleDefinition(resolved)


def run_experiment(config_path: str, output_dir: str) -> dict[str, Any]:
    """Load a resolved ensemble configuration and execute evaluation."""
    config = load_config(config_path)
    if not isinstance(config, dict):
        raise TypeError("The resolved configuration must be a dictionary.")
    resolved = json.loads(json.dumps(config))
    resolved["output_dir"] = str(Path(output_dir).expanduser().resolve())
    experiment = CNNEnsembleExperiment(resolved, seed=int(resolved.get("seed", 0)))
    return experiment.run()


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for CNN ensemble evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate standard and pretrained CNN checkpoint ensembles."
    )
    parser.add_argument("--config", required=True, help="Resolved YAML config path.")
    parser.add_argument(
        "--output", required=True, help="Directory for ensemble artifacts."
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Fallback deterministic seed."
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if not isinstance(config, dict):
        raise TypeError("The resolved configuration must be a dictionary.")
    config["seed"] = args.seed
    result = run_experiment(args.config, args.output)
    evaluation = result.get("evaluation", {})
    print(
        json.dumps(
            {
                "top1_error": evaluation.get("top1_error"),
                "top5_error": evaluation.get("top5_error"),
                "num_members": len(result.get("model", {}).get("members", [])),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())