## baselines/sift_fisher_vectors.py
"""Two-feature SIFT/Fisher-Vector baseline for ILSVRC-2010.

The paper cites an external baseline that averages the predictions of two
classifiers trained on Fisher vectors computed from two densely sampled
feature types.  The cited implementation is not available in the supplied
material.  This module therefore implements a reproducible historical
approximation and records that limitation in its output metadata.

The implementation consists of two independently fitted members:

1. Grayscale SIFT Fisher vectors.
2. Color SIFT Fisher vectors computed independently in the H, S, and V
   channels and concatenated after per-channel Fisher-vector encoding.

Member probabilities are averaged with equal weight, matching the procedure
reported for the external baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image
from scipy.special import logsumexp
from utils.sklearn_compat import (
    ConvergenceWarning,
    GaussianMixture,
    LinearDiscriminantAnalysis,
    LinearSVC,
)


_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class SIFTFeatureConfig:
    """Configuration for dense SIFT sampling.

    These values are reconstructed because the cited baseline does not report
    its local-feature sampling parameters.
    """

    patch_size: int = 32
    stride: int = 8
    scales: tuple[float, ...] = (1.0, 1.5)
    contrast_threshold: float = 0.04
    edge_threshold: float = 10.0
    sigma: float = 1.6
    descriptor_length: int = 128

    def validate(self) -> None:
        if self.patch_size < 1:
            raise ValueError("patch_size must be positive")
        if self.stride < 1:
            raise ValueError("stride must be positive")
        if not self.scales:
            raise ValueError("at least one SIFT scale is required")
        if self.contrast_threshold < 0.0:
            raise ValueError("contrast_threshold must be non-negative")
        if self.descriptor_length not in (32, 64, 128):
            raise ValueError("descriptor_length must be one of 32, 64, or 128")


@dataclass(frozen=True)
class FisherVectorConfig:
    """Configuration for per-class Gaussian-mixture Fisher-vector coding."""

    codebook_size: int = 64
    covariance_type: str = "diag"
    max_iterations: int = 100
    regularization: float = 1.0e-6
    normalization: str = "l2"
    minimum_descriptors: int = 8

    def validate(self) -> None:
        if self.codebook_size < 1:
            raise ValueError("codebook_size must be positive")
        if self.covariance_type not in ("full", "tied", "diag", "spherical"):
            raise ValueError("unsupported GMM covariance type")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if self.regularization <= 0.0:
            raise ValueError("regularization must be positive")
        if self.normalization not in ("l2", "none"):
            raise ValueError("normalization must be 'l2' or 'none'")
        if self.minimum_descriptors < 2:
            raise ValueError("minimum_descriptors must be at least two")


@dataclass(frozen=True)
class ClassifierConfig:
    """Configuration for the linear classifier applied to Fisher vectors."""

    regularization: float = 1.0e-4
    max_iterations: int = 5000
    tolerance: float = 1.0e-4
    class_weight: str | None = None

    def validate(self) -> None:
        if self.regularization <= 0.0:
            raise ValueError("regularization must be positive")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")


@dataclass(frozen=True)
class SIFTBaselineConfig:
    """Complete configuration for the historical SIFT/Fisher-Vector baseline."""

    dataset_root: Path = Path("data/ilsvrc2010")
    train_dir: Path = Path("data/ilsvrc2010/train")
    validation_dir: Path = Path("data/ilsvrc2010/val")
    test_dir: Path = Path("data/ilsvrc2010/test")
    class_index_path: Path = Path("data/ilsvrc2010/meta/class_index.json")
    train_manifest: Path | None = None
    validation_manifest: Path | None = None
    test_manifest: Path | None = None
    num_classes: int = 1000
    preprocessing_size: int = 256
    feature: SIFTFeatureConfig = field(default_factory=SIFTFeatureConfig)
    fisher: FisherVectorConfig = field(default_factory=FisherVectorConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    feature_variants: tuple[str, ...] = ("grayscale_sift", "color_sift")
    prediction_average: str = "arithmetic_mean_probability"
    seed: int = 0
    cache_dir: Path | None = None
    use_validation_for_model_selection: bool = False

    def validate(self) -> None:
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least two")
        if self.preprocessing_size < 1:
            raise ValueError("preprocessing_size must be positive")
        if len(self.feature_variants) != 2:
            raise ValueError("the historical baseline requires exactly two members")
        if set(self.feature_variants) != {"grayscale_sift", "color_sift"}:
            raise ValueError("feature variants must be grayscale_sift and color_sift")
        if self.prediction_average != "arithmetic_mean_probability":
            raise ValueError("prediction_average must be arithmetic_mean_probability")
        self.feature.validate()
        self.fisher.validate()
        self.classifier.validate()


@dataclass(frozen=True)
class ImageRecord:
    """A labeled image and its contiguous class index."""

    path: Path
    label: int


@dataclass
class FisherVectorMember:
    """A fitted Fisher-vector encoding and classifier for one feature type."""

    variant: str
    gmm_models: list[GaussianMixture]
    classifier: LinearSVC | LinearDiscriminantAnalysis
    dimension: int

    def encode(self, descriptors: np.ndarray) -> np.ndarray:
        """Encode local descriptors with the fitted class-specific GMMs."""

        return encode_fisher_vector(
            descriptors,
            self.gmm_models,
            regularization=self._regularization,
            normalization=self._normalization,
        )

    def predict_probabilities(self, descriptors: np.ndarray) -> np.ndarray:
        """Return class probabilities for one image."""

        feature = self.encode(descriptors)
        feature = feature.reshape(1, -1)
        if isinstance(self.classifier, LinearSVC):
            scores = self.classifier.decision_function(feature)
            if scores.ndim == 1:
                scores = np.column_stack((-scores, scores))
            scores = scores - np.max(scores, axis=1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities /= np.sum(probabilities, axis=1, keepdims=True)
            return probabilities
        scores = self.classifier.predict_proba(feature)
        return scores / np.sum(scores, axis=1, keepdims=True)

    _regularization: float = field(default=1.0e-6, init=False)
    _normalization: str = field(default="l2", init=False)


def load_baseline_config(config: str | Path | Mapping[str, Any]) -> SIFTBaselineConfig:
    """Load and validate a baseline configuration.

    The mapping may use either flat canonical keys or a ``baseline`` section.
    Explicit values always override reconstructed defaults.
    """

    if isinstance(config, Mapping):
        raw = dict(config)
        nested = raw.get("baseline")
        if isinstance(nested, Mapping):
            merged = dict(nested)
            merged.update({key: value for key, value in raw.items() if key != "baseline"})
            raw = merged
    else:
        path = Path(config)
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, Mapping):
            raise ValueError("baseline configuration must be a JSON object")
        nested = raw.get("baseline")
        if isinstance(nested, Mapping):
            merged = dict(nested)
            merged.update({key: value for key, value in raw.items() if key != "baseline"})
            raw = merged

    feature_raw = raw.get("feature", {})
    fisher_raw = raw.get("fisher", {})
    classifier_raw = raw.get("classifier", {})

    feature = SIFTFeatureConfig(
        patch_size=int(feature_raw.get("patch_size", 32)),
        stride=int(feature_raw.get("stride", 8)),
        scales=tuple(float(value) for value in feature_raw.get("scales", (1.0, 1.5))),
        contrast_threshold=float(feature_raw.get("contrast_threshold", 0.04)),
        edge_threshold=float(feature_raw.get("edge_threshold", 10.0)),
        sigma=float(feature_raw.get("sigma", 1.6)),
        descriptor_length=int(feature_raw.get("descriptor_length", 128)),
    )
    fisher = FisherVectorConfig(
        codebook_size=int(fisher_raw.get("codebook_size", 64)),
        covariance_type=str(fisher_raw.get("covariance_type", "diag")),
        max_iterations=int(fisher_raw.get("max_iterations", 100)),
        regularization=float(fisher_raw.get("regularization", 1.0e-6)),
        normalization=str(fisher_raw.get("normalization", "l2")),
        minimum_descriptors=int(fisher_raw.get("minimum_descriptors", 8)),
    )
    classifier = ClassifierConfig(
        regularization=float(classifier_raw.get("regularization", 1.0e-4)),
        max_iterations=int(classifier_raw.get("max_iterations", 5000)),
        tolerance=float(classifier_raw.get("tolerance", 1.0e-4)),
        class_weight=classifier_raw.get("class_weight"),
    )

    resolved = SIFTBaselineConfig(
        dataset_root=Path(raw.get("dataset_root", "data/ilsvrc2010")),
        train_dir=Path(raw.get("train_dir", "data/ilsvrc2010/train")),
        validation_dir=Path(raw.get("validation_dir", "data/ilsvrc2010/val")),
        test_dir=Path(raw.get("test_dir", "data/ilsvrc2010/test")),
        class_index_path=Path(
            raw.get("class_index_path", "data/ilsvrc2010/meta/class_index.json")
        ),
        train_manifest=(
            Path(raw["train_manifest"]) if raw.get("train_manifest") is not None else None
        ),
        validation_manifest=(
            Path(raw["validation_manifest"])
            if raw.get("validation_manifest") is not None
            else None
        ),
        test_manifest=(
            Path(raw["test_manifest"]) if raw.get("test_manifest") is not None else None
        ),
        num_classes=int(raw.get("num_classes", 1000)),
        preprocessing_size=int(raw.get("preprocessing_size", 256)),
        feature=feature,
        fisher=fisher,
        classifier=classifier,
        feature_variants=tuple(
            str(value)
            for value in raw.get("feature_variants", ("grayscale_sift", "color_sift"))
        ),
        prediction_average=str(
            raw.get("prediction_average", "arithmetic_mean_probability")
        ),
        seed=int(raw.get("seed", 0)),
        cache_dir=Path(raw["cache_dir"]) if raw.get("cache_dir") is not None else None,
        use_validation_for_model_selection=bool(
            raw.get("use_validation_for_model_selection", False)
        ),
    )
    resolved.validate()
    return resolved


def _load_class_index(path: Path) -> dict[str, int]:
    """Load a class-name-to-index mapping."""

    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, Mapping):
        raise ValueError(f"class index must be an object: {path}")

    if "class_index" in raw and isinstance(raw["class_index"], Mapping):
        raw = raw["class_index"]

    mapping: dict[str, int] = {}
    for name, index in raw.items():
        mapping[str(name)] = int(index)
    if not mapping:
        raise ValueError(f"class index is empty: {path}")
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError(f"class indices must be contiguous from zero: {path}")
    return mapping


def _read_manifest(path: Path, class_index: Mapping[str, int]) -> list[ImageRecord]:
    """Read a manifest whose rows are ``relative/path<TAB>class_name``."""

    records: list[ImageRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            fields = stripped.split()
            if len(fields) < 2:
                raise ValueError(f"invalid manifest row at {path}:{line_number}")
            image_path = Path(fields[0])
            class_name = fields[1]
            if class_name not in class_index:
                raise ValueError(f"unknown class {class_name!r} at {path}:{line_number}")
            records.append(ImageRecord(path=image_path, label=class_index[class_name]))
    return records


def _discover_directory(
    split_dir: Path,
    class_index: Mapping[str, int],
) -> list[ImageRecord]:
    """Discover class-folder image records."""

    records: list[ImageRecord] = []
    for class_name in sorted(class_index):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS:
                records.append(ImageRecord(path=path, label=class_index[class_name]))
    return records


def load_split_records(
    split: str,
    config: SIFTBaselineConfig,
    class_index: Mapping[str, int],
) -> list[ImageRecord]:
    """Load records for a canonical train, validation, or test split."""

    normalized = "validation" if split == "val" else split
    if normalized == "train":
        directory = config.train_dir
        manifest = config.train_manifest
    elif normalized == "validation":
        directory = config.validation_dir
        manifest = config.validation_manifest
    elif normalized == "test":
        directory = config.test_dir
        manifest = config.test_manifest
    else:
        raise ValueError(f"unsupported split: {split}")

    if manifest is not None:
        records = _read_manifest(manifest, class_index)
    elif directory is not None and directory.is_dir():
        records = _discover_directory(directory, class_index)
    else:
        raise FileNotFoundError(
            f"no manifest or image directory is available for split {normalized!r}"
        )
    if not records:
        raise RuntimeError(f"split {normalized!r} contains no images")
    return records


def preprocess_image(path: Path, size: int) -> np.ndarray:
    """Resize the shorter side, center-crop, and return an RGB image."""

    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        scale = float(size) / float(min(width, height))
        new_width = max(size, int(round(width * scale)))
        new_height = max(size, int(round(height * scale)))
        image = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
        left = (new_width - size) // 2
        top = (new_height - size) // 2
        image = image.crop((left, top, left + size, top + size))
        return np.asarray(image, dtype=np.uint8)


def _sift_detector(config: SIFTFeatureConfig) -> cv2.SIFT:
    """Create an OpenCV SIFT detector with the requested descriptor length."""

    return cv2.SIFT_create(
        contrastThreshold=config.contrast_threshold,
        edgeThreshold=config.edge_threshold,
        sigma=config.sigma,
        nfeatures=0,
    )


def extract_sift_descriptors(
    image: np.ndarray,
    variant: str,
    config: SIFTFeatureConfig,
) -> np.ndarray:
    """Extract densely sampled SIFT descriptors from an RGB image.

    The ``color_sift`` member detects descriptors independently in the HSV
    channels.  The returned array has shape ``[N, descriptor_length]``.
    """

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape [height, width, 3]")

    detector = _sift_detector(config)
    descriptors: list[np.ndarray] = []
    patch_size = config.patch_size

    if variant == "grayscale_sift":
        channels = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)]
    elif variant == "color_sift":
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        channels = [hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]]
    else:
        raise ValueError(f"unsupported SIFT variant: {variant}")

    for channel in channels:
        height, width = channel.shape
        for scale in config.scales:
            scaled_height = max(patch_size, int(round(height * scale)))
            scaled_width = max(patch_size, int(round(width * scale)))
            scaled = cv2.resize(
                channel,
                (scaled_width, scaled_height),
                interpolation=cv2.INTER_LINEAR,
            )
            for top in range(0, scaled_height - patch_size + 1, config.stride):
                for left in range(0, scaled_width - patch_size + 1, config.stride):
                    patch = scaled[top : top + patch_size, left : left + patch_size]
                    keypoints = cv2.KeyPoint(
                        (patch_size / 2.0, patch_size / 2.0),
                        patch_size,
                    )
                    _, patch_descriptors = detector.compute(patch, [keypoints])
                    if patch_descriptors is not None and len(patch_descriptors):
                        descriptors.append(patch_descriptors)
                    elif config.descriptor_length == 128:
                        descriptors.append(np.zeros((1, 128), dtype=np.float32))

    if not descriptors:
        dimension = 128 if config.descriptor_length == 128 else config.descriptor_length
        return np.zeros((0, dimension), dtype=np.float32)

    result = np.concatenate(descriptors, axis=0).astype(np.float32, copy=False)
    if result.shape[1] != config.descriptor_length:
        raise RuntimeError(
            f"unexpected SIFT descriptor width {result.shape[1]}; "
            f"expected {config.descriptor_length}"
        )
    return result


def encode_fisher_vector(
    descriptors: np.ndarray,
    models: Sequence[GaussianMixture],
    *,
    regularization: float = 1.0e-6,
    normalization: str = "l2",
) -> np.ndarray:
    """Encode one image's local descriptors with class-specific GMMs."""

    if descriptors.ndim != 2:
        raise ValueError("descriptors must have shape [num_descriptors, dimension]")
    if not models:
        raise ValueError("at least one Gaussian mixture model is required")
    if descriptors.shape[0] == 0:
        vector = np.zeros(len(models) * models[0].n_components, dtype=np.float64)
    else:
        log_probabilities = np.column_stack(
            [model.score_samples(descriptors) for model in models]
        )
        responsibilities = np.exp(log_probabilities - logsumexp(log_probabilities, axis=1, keepdims=True))
        weights = np.asarray([model.weights_ for model in models], dtype=np.float64)
        pooled = responsibilities.T @ weights
        pooled /= float(descriptors.shape[0])
        means = np.concatenate(
            [model.means_.reshape(1, -1) for model in models], axis=0
        )
        variances = np.concatenate(
            [
                model.covariances_.reshape(1, -1)
                for model in models]
                if model.covariance_type == "diag"
                else [np.diag(model.covariances_).reshape(1, -1) for model in models],
            axis=0,
        )
        vector = np.concatenate(
            [
                pooled,
                pooled * means,
                pooled * means / np.sqrt(variances + regularization),
            ],
            axis=0,
        ).astype(np.float64, copy=False)

    if normalization == "l2":
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector /= norm
    elif normalization != "none":
        raise ValueError("normalization must be 'l2' or 'none'")
    return vector


def _fit_gmm(
    descriptors: np.ndarray,
    config: FisherVectorConfig,
    seed: int,
) -> GaussianMixture:
    """Fit one class-conditional Gaussian mixture."""

    sample_count = descriptors.shape[0]
    effective_components = min(config.codebook_size, max(1, sample_count // 4))
    model = GaussianMixture(
        n_components=effective_components,
        covariance_type=config.covariance_type,
        max_iter=config.max_iterations,
        reg_covar=config.regularization,
        random_state=seed,
        init_params="kmeans",
    )
    model.fit(np.asarray(descriptors, dtype=np.float64, copy=False))
    return model


def _fit_member(
    variant: str,
    train_records: Sequence[ImageRecord],
    feature_config: SIFTFeatureConfig,
    fisher_config: FisherVectorConfig,
    classifier_config: ClassifierConfig,
    num_classes: int,
    seed: int,
) -> FisherVectorMember:
    """Fit one SIFT/Fisher-vector classifier member."""

    descriptors_by_class: list[list[np.ndarray]] = [[] for _ in range(num_classes)]
    for record in train_records:
        image = preprocess_image(record.path, 256)
        descriptors = extract_sift_descriptors(image, variant, feature_config)
        if descriptors.shape[0]:
            descriptors_by_class[record.label].append(descriptors)

    gmm_models: list[GaussianMixture] = []
    fisher_vectors: list[np.ndarray] = []
    labels: list[int] = []
    for label, class_descriptors in enumerate(descriptors_by_class):
        if not class_descriptors:
            raise RuntimeError(f"class index {label} has no usable SIFT descriptors")
        stacked = np.concatenate(class_descriptors, axis=0)
        if stacked.shape[0] < fisher_config.minimum_descriptors:
            raise RuntimeError(
                f"class index {label} has {stacked.shape[0]} descriptors; "
                f"at least {fisher_config.minimum_descriptors} are required"
            )
        model = _fit_gmm(stacked, fisher_config, seed + label)
        gmm_models.append(model)
        fisher_vectors.append(
            encode_fisher_vector(
                stacked,
                [model],
                regularization=fisher_config.regularization,
                normalization=fisher_config.normalization,
            )
        )
        labels.append(label)

    feature_matrix = np.stack(fisher_vectors, axis=0)
    label_array = np.asarray(labels, dtype=np.int64)
    classifier = LinearSVC(
        C=classifier_config.regularization,
        max_iter=classifier_config.max_iterations,
        tol=classifier_config.tolerance,
        class_weight=classifier_config.class_weight,
        dual="auto",
        random_state=seed,
    )
    classifier.fit(feature_matrix, label_array)
    dimension = feature_matrix.shape[1]
    return FisherVectorMember(
        variant=variant,
        gmm_models=gmm_models,
        classifier=classifier,
        dimension=dimension,
        _regularization=fisher_config.regularization,
        _normalization=fisher_config.normalization,
    )


def _evaluate_records(
    records: Sequence[ImageRecord],
    members: Sequence[FisherVectorMember],
    feature_config: SIFTFeatureConfig,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Predict records and return averaged probabilities and optional labels."""

    averaged = np.zeros((len(records), len(members[0].gmm_models)), dtype=np.float64)
    labels: list[int] | None = []
    for row, record in enumerate(records):
        image = preprocess_image(record.path, 256)
        member_probabilities: list[np.ndarray] = []
        for member in members:
            descriptors = extract_sift_descriptors(image, member.variant, feature_config)
            member_probabilities.append(member.predict_probabilities(descriptors)[0])
        averaged[row] = np.mean(np.stack(member_probabilities, axis=0), axis=0)
        labels.append(record.label)
    label_array = np.asarray(labels, dtype=np.int64) if labels is not None else None
    return averaged, label_array, np.argmax(averaged, axis=1)


def compute_classification_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray | None,
) -> dict[str, float | int | None]:
    """Compute top-1 and top-5 errors and probability NLL."""

    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape [num_examples, num_classes]")
    metrics: dict[str, float | int | None] = {
        "num_examples": int(probabilities.shape[0]),
        "num_classes": int(probabilities.shape[1]),
        "top1_error": None,
        "top5_error": None,
        "mean_probability_nll": None,
    }
    if labels is None:
        return metrics

    if labels.shape[0] != probabilities.shape[0]:
        raise ValueError("labels and probabilities must contain the same number of rows")
    top5 = np.argpartition(probabilities, -5, axis=1)[:, -5:]
    top1_correct = np.argmax(probabilities, axis=1) == labels
    top5_correct = np.any(top5 == labels[:, None], axis=1)
    selected = probabilities[np.arange(labels.shape[0]), labels]
    metrics["top1_error"] = float(1.0 - np.mean(top1_correct))
    metrics["top5_error"] = float(1.0 - np.mean(top5_correct))
    metrics["mean_probability_nll"] = float(-np.mean(np.log(np.clip(selected, 1e-12, 1.0))))
    return metrics


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def run_sift_fisher_vectors_evaluation(
    config: str | Path | Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Fit the two baseline members and evaluate them on the test split.

    The returned dictionary contains measured metrics and paths to the cached
    test probabilities.  Model fitting uses only the training split.
    """

    start_time = time.time()
    resolved = load_baseline_config(config)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    class_index = _load_class_index(resolved.class_index_path)
    if len(class_index) != resolved.num_classes:
        raise ValueError(
            f"class index contains {len(class_index)} classes, expected "
            f"{resolved.num_classes}"
        )

    train_records = load_split_records("train", resolved, class_index)
    members: list[FisherVectorMember] = []
    for member_index, variant in enumerate(resolved.feature_variants):
        members.append(
            _fit_member(
                variant=variant,
                train_records=train_records,
                feature_config=resolved.feature,
                fisher_config=resolved.fisher,
                classifier_config=resolved.classifier,
                num_classes=resolved.num_classes,
                seed=resolved.seed + member_index,
            )
        )

    test_records = load_split_records("test", resolved, class_index)
    probabilities, labels, predictions = _evaluate_records(
        test_records,
        members,
        resolved.feature,
    )

    metrics = compute_classification_metrics(probabilities, labels)
    prediction_path = destination / "predictions.npz"
    np.savez_compressed(
        prediction_path,
        probabilities=probabilities.astype(np.float32),
        predictions=predictions.astype(np.int32),
        labels=labels.astype(np.int32) if labels is not None else np.empty(0, dtype=np.int32),
        paths=np.asarray([str(record.path) for record in test_records]),
    )

    result: dict[str, Any] = {
        "dataset": "ilsvrc2010",
        "split": "test",
        "baseline": "sift_fisher_vectors",
        "status": "historical_approximation",
        "provenance": "reconstructed",
        "prediction_protocol": "arithmetic mean of two member probabilities",
        "feature_members": list(resolved.feature_variants),
        "member_count": 2,
        "train_examples": len(train_records),
        "metrics": metrics,
        "predictions_path": str(prediction_path),
        "duration_seconds": time.time() - start_time,
        "configuration": asdict(resolved),
    }
    metrics_path = destination / "metrics.json"
    _write_json(metrics_path, result)
    result["metrics_path"] = str(metrics_path)
    return result


def run_baseline(
    config_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Compatibility entry point used by the experiment runner."""

    return run_sift_fisher_vectors_evaluation(config_path, output_dir)


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the ILSVRC-2010 SIFT/Fisher-Vector baseline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ilsvrc2010_sift_fisher_vectors.json"),
        help="Path to the baseline JSON configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/ilsvrc2010/baselines/sift_fv"),
        help="Directory in which metrics and predictions are written.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""

    args = _build_argument_parser().parse_args(argv)
    result = run_sift_fisher_vectors_evaluation(args.config, args.output_dir)
    print(json.dumps(result["metrics"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())