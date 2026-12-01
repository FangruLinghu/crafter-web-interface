## baselines/sift_fisher_vectors_ilsvrc2012.py
"""SIFT/Fisher-vector baseline for the ILSVRC-2012 experiment.

The paper cites a competition system that averaged several classifiers built
from Fisher vectors of different densely sampled features, but it does not
publish the feature geometries, Gaussian mixture dimensions, classifiers, or
training schedules.  This module therefore implements a fully reproducible
historical approximation whose reconstructed settings are explicit in
``BaselineConfig`` and can be overridden by a resolved configuration.

The implementation uses OpenCV SIFT, a Gaussian-mixture Fisher-vector
encoder, and scikit-learn logistic regression.  Multiple feature/classifier
variants are evaluated independently and their class-probability vectors are
averaged, matching the method described in the paper.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
from utils.sklearn_compat import GaussianMixture, SGDClassifier


DEFAULT_SEED = 0
DEFAULT_IMAGE_SIZE = 256
DEFAULT_SIFT_OCTAVES = 3
DEFAULT_SIFT_CONTRAST_THRESHOLD = 0.04
DEFAULT_SIFT_EDGE_THRESHOLD = 10.0
DEFAULT_SIFT_SIGMA = 1.6
DEFAULT_DENSE_GRID_STEP = 8
DEFAULT_DENSE_SCALES = (1.0, 2.0)
DEFAULT_MAX_DESCRIPTORS_PER_IMAGE = 4096
DEFAULT_GMM_COMPONENTS = 64
DEFAULT_GMM_MAX_ITERATIONS = 100
DEFAULT_GMM_TOLERANCE = 1e-3
DEFAULT_GMM_REGULARIZATION = 1e-6
DEFAULT_MAX_TRAIN_IMAGES = 1_281_167
DEFAULT_MAX_IMAGES_PER_CLASS = 1_000
DEFAULT_SGD_ALPHA = 1e-5
DEFAULT_SGD_MAX_ITERATIONS = 30
DEFAULT_SGD_TOLERANCE = 1e-4
DEFAULT_BATCH_SIZE = 256
DEFAULT_MAX_PREDICTION_IMAGES = 100_000
DEFAULT_VARIANT_SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class DenseFeatureConfig:
    """Geometry of one densely sampled SIFT variant."""

    name: str
    color_space: str = "gray"
    grid_step: int = DEFAULT_DENSE_GRID_STEP
    scales: tuple[float, ...] = DEFAULT_DENSE_SCALES
    max_descriptors: int = DEFAULT_MAX_DESCRIPTORS_PER_IMAGE
    contrast_threshold: float = DEFAULT_SIFT_CONTRAST_THRESHOLD
    edge_threshold: float = DEFAULT_SIFT_EDGE_THRESHOLD
    num_octave_layers: int = DEFAULT_SIFT_OCTAVES
    sigma: float = DEFAULT_SIFT_SIGMA


@dataclass(frozen=True)
class ClassifierConfig:
    """Configuration of the linear probability classifier."""

    name: str = "logistic_regression"
    alpha: float = DEFAULT_SGD_ALPHA
    max_iterations: int = DEFAULT_SGD_MAX_ITERATIONS
    tolerance: float = DEFAULT_SGD_TOLERANCE
    class_weight: str | None = None


@dataclass(frozen=True)
class VariantConfig:
    """One independently trained feature/classifier ensemble member."""

    name: str
    feature: DenseFeatureConfig
    classifier: ClassifierConfig
    seed: int = DEFAULT_SEED


@dataclass
class BaselineConfig:
    """Resolved configuration for the ILSVRC-2012 baseline.

    The numerical defaults are reconstruction choices rather than paper
    values.  They are exposed here so that every experiment can record and
    override them explicitly.
    """

    dataset: str = "ilsvrc2012"
    train_dir: Path = Path("data/ilsvrc2012/train")
    validation_dir: Path | None = Path("data/ilsvrc2012/val")
    test_dir: Path | None = Path("data/ilsvrc2012/test")
    class_index_path: Path | None = Path(
        "data/ilsvrc2012/meta/class_index.json"
    )
    train_manifest: Path | None = None
    validation_manifest: Path | None = None
    test_manifest: Path | None = None
    image_extensions: tuple[str, ...] = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    )
    num_classes: int = 1_000
    image_size: int = DEFAULT_IMAGE_SIZE
    gmm_components: int = DEFAULT_GMM_COMPONENTS
    gmm_max_iterations: int = DEFAULT_GMM_MAX_ITERATIONS
    gmm_tolerance: float = DEFAULT_GMM_TOLERANCE
    gmm_regularization: float = DEFAULT_GMM_REGULARIZATION
    max_descriptors_per_image: int = DEFAULT_MAX_DESCRIPTORS_PER_IMAGE
    max_train_images: int = DEFAULT_MAX_TRAIN_IMAGES
    max_images_per_class: int = DEFAULT_MAX_IMAGES_PER_CLASS
    batch_size: int = DEFAULT_BATCH_SIZE
    max_prediction_images: int = DEFAULT_MAX_PREDICTION_IMAGES
    seed: int = DEFAULT_SEED
    variants: tuple[VariantConfig, ...] = field(
        default_factory=lambda: (
            VariantConfig(
                name="dense_gray_sift",
                feature=DenseFeatureConfig(
                    name="dense_gray_sift",
                    color_space="gray",
                    grid_step=8,
                    scales=(1.0, 2.0),
                ),
                classifier=ClassifierConfig(name="logistic_regression"),
                seed=0,
            ),
            VariantConfig(
                name="dense_rgb_sift",
                feature=DenseFeatureConfig(
                    name="dense_rgb_sift",
                    color_space="rgb",
                    grid_step=12,
                    scales=(1.0, 2.0),
                ),
                classifier=ClassifierConfig(name="logistic_regression"),
                seed=1,
            ),
            VariantConfig(
                name="dense_opponent_sift",
                feature=DenseFeatureConfig(
                    name="dense_opponent_sift",
                    color_space="opponent",
                    grid_step=12,
                    scales=(1.0, 2.0),
                ),
                classifier=ClassifierConfig(name="logistic_regression"),
                seed=2,
            ),
        )
    )
    status: str = "historical_approximation"
    provenance: str = "reconstructed"

    def validate(self) -> None:
        """Validate settings before expensive feature extraction begins."""

        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if self.gmm_components <= 0:
            raise ValueError("gmm_components must be positive")
        if self.gmm_max_iterations <= 0:
            raise ValueError("gmm_max_iterations must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.max_descriptors_per_image <= 0:
            raise ValueError("max_descriptors_per_image must be positive")
        if not self.variants:
            raise ValueError("At least one classifier variant is required")
        names = [variant.name for variant in self.variants]
        if len(names) != len(set(names)):
            raise ValueError("Variant names must be unique")
        for variant in self.variants:
            variant.feature.validate()
            variant.classifier.validate()


def _default_variants() -> tuple[VariantConfig, ...]:
    """Return reconstructed variants without relying on mutable state."""

    return (
        VariantConfig(
            name="dense_gray_sift",
            feature=DenseFeatureConfig(
                name="dense_gray_sift",
                color_space="gray",
                grid_step=DEFAULT_DENSE_GRID_STEP,
                scales=DEFAULT_DENSE_SCALES,
            ),
            classifier=ClassifierConfig(name="logistic_regression"),
            seed=0,
        ),
        VariantConfig(
            name="dense_rgb_sift",
            feature=DenseFeatureConfig(
                name="dense_rgb_sift",
                color_space="rgb",
                grid_step=12,
                scales=DEFAULT_DENSE_SCALES,
            ),
            classifier=ClassifierConfig(name="logistic_regression"),
            seed=1,
        ),
        VariantConfig(
            name="dense_opponent_sift",
            feature=DenseFeatureConfig(
                name="dense_opponent_sift",
                color_space="opponent",
                grid_step=12,
                scales=DEFAULT_DENSE_SCALES,
            ),
            classifier=ClassifierConfig(name="logistic_regression"),
            seed=2,
        ),
    )


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and OpenCV pseudo-random generators."""

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    cv2.setRNGSeed(seed)


def _read_rgb(path: Path) -> np.ndarray:
    """Read an image as RGB and fail explicitly for corrupt files."""

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _resize_and_center_crop(
    image: np.ndarray,
    image_size: int,
) -> np.ndarray:
    """Resize the shorter side and crop the central square."""

    height, width = image.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("Image has an empty spatial dimension")
    scale = image_size / float(min(height, width))
    resized_height = max(image_size, int(round(height * scale)))
    resized_width = max(image_size, int(round(width * scale)))
    interpolation = (
        cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    top = max(0, (resized_height - image_size) // 2)
    left = max(0, (resized_width - image_size) // 2)
    return resized[top : top + image_size, left : left + image_size]


def _opponent_channels(image: np.ndarray) -> np.ndarray:
    """Construct a compact opponent-color representation of an RGB image."""

    image_float = image.astype(np.float32)
    red = image_float[..., 0]
    green = image_float[..., 1]
    blue = image_float[..., 2]
    opponent = np.stack(
        (
            0.5 * (red - green),
            0.5 * (red + green - 2.0 * blue),
            0.5 * (red + green + blue),
        ),
        axis=-1,
    )
    minimum = float(opponent.min())
    maximum = float(opponent.max())
    if maximum > minimum:
        opponent = (opponent - minimum) * (255.0 / (maximum - minimum))
    return opponent.astype(np.uint8)


def _sample_keypoints(
    height: int,
    width: int,
    grid_step: int,
    scales: Sequence[float],
) -> list[cv2.KeyPoint]:
    """Create a deterministic dense spatial and scale grid."""

    keypoints: list[cv2.KeyPoint] = []
    for scale in scales:
        octave_scale = 1.0 / max(scale, np.finfo(float).eps)
        for y in range(0, height, grid_step):
            for x in range(0, width, grid_step):
                keypoints.append(
                    cv2.KeyPoint(
                        float(x),
                        float(y),
                        float(scale * 16.0),
                        0.0,
                        0.0,
                        -1,
                        octave_scale,
                    )
                )
    return keypoints


def _extract_sift_descriptors(
    image: np.ndarray,
    feature_config: DenseFeatureConfig,
    extractor: cv2.SIFT,
) -> np.ndarray:
    """Extract SIFT descriptors on the configured dense grid."""

    if feature_config.color_space == "gray":
        source = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    elif feature_config.color_space == "rgb":
        source = image
    elif feature_config.color_space == "opponent":
        source = _opponent_channels(image)
    else:
        raise ValueError(
            f"Unsupported color space: {feature_config.color_space}"
        )

    keypoints = _sample_keypoints(
        source.shape[0],
        source.shape[1],
        feature_config.grid_step,
        feature_config.scales,
    )
    _, descriptors = extractor.compute(source, keypoints)
    if descriptors is None:
        return np.empty((0, 128), dtype=np.float32)
    return np.asarray(descriptors, dtype=np.float32)


def _class_directories(root: Path) -> dict[str, Path]:
    """Return sorted class-name-to-directory mappings."""

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    classes = {
        entry.name: entry
        for entry in root.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
    }
    if not classes:
        raise ValueError(f"No class directories found under: {root}")
    return dict(sorted(classes.items()))


def _image_paths(directory: Path, extensions: Sequence[str]) -> list[Path]:
    """Return recursively sorted image paths under a class directory."""

    allowed = {extension.lower() for extension in extensions}
    paths = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed
    ]
    return sorted(paths, key=lambda path: path.as_posix())


def _load_manifest(
    path: Path | None,
    root: Path,
    extensions: Sequence[str],
) -> list[tuple[Path, int]]:
    """Load ``relative_path label`` records from an optional manifest."""

    if path is None:
        return []
    if not path.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {path}")
    records: list[tuple[Path, int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 2:
                raise ValueError(
                    f"Malformed manifest record at {path}:{line_number}"
                )
            image_path = Path(fields[0])
            if not image_path.is_absolute():
                image_path = root / image_path
            try:
                label = int(fields[1])
            except ValueError as error:
                raise ValueError(
                    f"Invalid class label at {path}:{line_number}"
                ) from error
            records.append((image_path, label))
    return records


def _collect_labeled_images(
    root: Path,
    extensions: Sequence[str],
    max_images: int,
    max_images_per_class: int,
) -> list[tuple[Path, int]]:
    """Collect deterministic labeled images from a class-directory tree."""

    class_directories = _class_directories(root)
    records: list[tuple[Path, int]] = []
    for class_index, (class_name, class_directory) in enumerate(
        class_directories.items()
    ):
        paths = _image_paths(class_directory, extensions)
        if max_images_per_class > 0:
            paths = paths[:max_images_per_class]
        records.extend((path, class_index) for path in paths)
        if max_images > 0 and len(records) >= max_images:
            break
    if max_images > 0:
        records = records[:max_images]
    if not records:
        raise ValueError(f"No images found under: {root}")
    return records


def _collect_unlabeled_images(
    root: Path,
    extensions: Sequence[str],
    max_images: int,
) -> list[Path]:
    """Collect deterministic unlabeled images from a directory tree."""

    allowed = {extension.lower() for extension in extensions}
    paths = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in allowed
        ),
        key=lambda path: path.as_posix(),
    )
    if max_images > 0:
        paths = paths[:max_images]
    if not paths:
        raise ValueError(f"No images found under: {root}")
    return paths


def _fit_fisher_gmm(
    image_records: Sequence[tuple[Path, int]],
    feature_config: DenseFeatureConfig,
    config: BaselineConfig,
    extractor: cv2.SIFT,
) -> GaussianMixture:
    """Fit the local-descriptor Gaussian mixture on training images."""

    descriptors: list[np.ndarray] = []
    for image_path, _ in image_records:
        image = _read_rgb(image_path)
        image = _resize_and_center_crop(image, config.image_size)
        values = _extract_sift_descriptors(image, feature_config, extractor)
        if values.size:
            descriptors.append(values)

    if not descriptors:
        raise ValueError(
            f"No SIFT descriptors could be extracted for variant "
            f"{feature_config.name}"
        )
    training_descriptors = np.concatenate(descriptors, axis=0)
    if training_descriptors.shape[0] < config.gmm_components:
        raise ValueError(
            f"Variant {feature_config.name} produced "
            f"{training_descriptors.shape[0]} descriptors, fewer than the "
            f"configured {config.gmm_components} GMM components"
        )

    gmm = GaussianMixture(
        n_components=config.gmm_components,
        covariance_type="diag",
        max_iter=config.gmm_max_iterations,
        tol=config.gmm_tolerance,
        reg_covar=config.gmm_regularization,
        random_state=config.seed,
        init_params="kmeans",
        verbose=0,
    )
    gmm.fit(training_descriptors)
    return gmm


def _fisher_vector(
    descriptors: np.ndarray,
    gmm: GaussianMixture,
    normalized: bool = True,
) -> np.ndarray:
    """Encode local descriptors with the Fisher-vector formula."""

    if descriptors.shape[0] == 0:
        return np.zeros(
            gmm.means_.shape[0] * descriptors.shape[1], dtype=np.float32
        )
    responsibilities = gmm.predict_proba(descriptors)
    log_probabilities = gmm._estimate_weighted_log_probabilities(descriptors)
    log_responsibilities = np.log(np.maximum(responsibilities, 1e-12))
    fisher = (
        responsibilities[:, :, None] * (descriptors[:, None, :] - gmm.means_[None])
        + responsibilities[:, :, None]
        * log_probabilities[:, :, None]
    ).sum(axis=0)
    fisher = fisher.reshape(-1)
    if normalized:
        norm = float(np.linalg.norm(fisher))
        if norm > 0.0:
            fisher /= norm
    return np.asarray(fisher, dtype=np.float32)


def _extract_fisher_vectors(
    image_paths: Sequence[Path],
    feature_config: DenseFeatureConfig,
    gmm: GaussianMixture,
    config: BaselineConfig,
    extractor: cv2.SIFT,
    has_labels: bool,
    labels: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract a matrix of Fisher vectors and optional class labels."""

    feature_rows: list[np.ndarray] = []
    label_rows: list[int] = []
    for index, image_path in enumerate(image_paths):
        image = _read_rgb(image_path)
        image = _resize_and_center_crop(image, config.image_size)
        descriptors = _extract_sift_descriptors(image, feature_config, extractor)
        feature_rows.append(_fisher_vector(descriptors, gmm, normalized=True))
        if has_labels:
            if labels is None:
                raise ValueError("Labels were required but not supplied")
            label_rows.append(int(labels[index]))
    features = np.stack(feature_rows).astype(np.float32, copy=False)
    targets = np.asarray(label_rows, dtype=np.int64) if has_labels else None
    return features, targets


def _fit_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    classifier_config: ClassifierConfig,
    seed: int,
) -> SGDClassifier:
    """Fit the linear logistic-regression probability classifier."""

    classifier = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=classifier_config.alpha,
        max_iter=classifier_config.max_iterations,
        tol=classifier_config.tolerance,
        class_weight=classifier_config.class_weight,
        random_state=seed,
        average=True,
        n_jobs=-1,
    )
    classifier.fit(features, labels)
    return classifier


def _average_probabilities(
    probability_arrays: Sequence[np.ndarray],
) -> np.ndarray:
    """Average per-variant class probabilities."""

    if not probability_arrays:
        raise ValueError("No probability arrays were supplied")
    shape = probability_arrays[0].shape
    if any(array.shape != shape for array in probability_arrays):
        raise ValueError("All probability arrays must have the same shape")
    return np.mean(np.stack(probability_arrays), axis=0)


def _top_k_errors(
    probabilities: np.ndarray,
    labels: np.ndarray,
    top_k: int,
) -> tuple[float, float]:
    """Return top-k accuracy and error for a probability matrix."""

    if labels.ndim != 1 or probabilities.shape[0] != labels.shape[0]:
        raise ValueError("Probability and label dimensions do not agree")
    order = np.argsort(-probabilities, axis=1)[:, :top_k]
    correct = np.any(order == labels[:, None], axis=1)
    accuracy = float(correct.mean())
    return accuracy, 1.0 - accuracy


def _mean_probability_nll(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Compute NLL from the already averaged probability vectors."""

    selected = np.clip(probabilities[np.arange(labels.size), labels], 1e-12, 1.0)
    return float(-np.log(selected).mean())


def _load_class_index(path: Path | None) -> dict[str, str]:
    """Load the optional competition class-index JSON file."""

    if path is None or not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError("Class-index JSON must contain an object")
    result: dict[str, str] = {}
    for key, value in payload.items():
        if isinstance(value, Mapping):
            name = value.get("name", value.get("label", key))
        else:
            name = value
        result[str(key)] = str(name)
    return result


def _write_submission(
    path: Path,
    image_paths: Sequence[Path],
    probabilities: np.ndarray,
    class_index: Mapping[str, str],
) -> None:
    """Write a labeled CSV competition submission in deterministic order."""

    predictions = np.argmax(probabilities, axis=1)
    class_names = list(class_index.keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image_id", "class_index", "predicted_label"))
        for image_path, class_index_value in zip(image_paths, predictions):
            if class_index_value < len(class_names):
                label = class_names[class_index_value]
            else:
                label = str(class_index_value)
            writer.writerow((image_path.name, int(class_index_value), label))


def _json_ready(value: Any) -> Any:
    """Convert NumPy and path values to JSON-serializable objects."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _parse_dense_feature(payload: Mapping[str, Any]) -> DenseFeatureConfig:
    """Parse a dense-feature mapping with explicit defaults."""

    scales = tuple(float(scale) for scale in payload.get("scales", DEFAULT_DENSE_SCALES))
    return DenseFeatureConfig(
        name=str(payload.get("name", "dense_sift")),
        color_space=str(payload.get("color_space", "gray")),
        grid_step=int(payload.get("grid_step", DEFAULT_DENSE_GRID_STEP)),
        scales=scales,
        max_descriptors=int(
            payload.get("max_descriptors", DEFAULT_MAX_DESCRIPTORS_PER_IMAGE)
        ),
        contrast_threshold=float(
            payload.get(
                "contrast_threshold", DEFAULT_SIFT_CONTRAST_THRESHOLD
            )
        ),
        edge_threshold=float(
            payload.get("edge_threshold", DEFAULT_SIFT_EDGE_THRESHOLD)
        ),
        num_octave_layers=int(
            payload.get("num_octave_layers", DEFAULT_SIFT_OCTAVES)
        ),
        sigma=float(payload.get("sigma", DEFAULT_SIFT_SIGMA)),
    )


def _parse_classifier(payload: Mapping[str, Any]) -> ClassifierConfig:
    """Parse a classifier mapping with explicit defaults."""

    return ClassifierConfig(
        name=str(payload.get("name", "logistic_regression")),
        alpha=float(payload.get("alpha", DEFAULT_SGD_ALPHA)),
        max_iterations=int(
            payload.get("max_iterations", DEFAULT_SGD_MAX_ITERATIONS)
        ),
        tolerance=float(payload.get("tolerance", DEFAULT_SGD_TOLERANCE)),
        class_weight=(
            str(payload["class_weight"])
            if payload.get("class_weight") is not None
            else None
        ),
    )


def _parse_variant(
    payload: Mapping[str, Any],
    index: int,
) -> VariantConfig:
    """Parse one ensemble-member mapping."""

    feature_payload = payload.get("feature", payload)
    classifier_payload = payload.get("classifier", {})
    if not isinstance(feature_payload, Mapping):
        raise ValueError("Variant feature configuration must be a mapping")
    if not isinstance(classifier_payload, Mapping):
        raise ValueError("Variant classifier configuration must be a mapping")
    feature = _parse_dense_feature(feature_payload)
    feature = DenseFeatureConfig(
        name=str(payload.get("name", feature.name)),
        color_space=feature.color_space,
        grid_step=feature.grid_step,
        scales=feature.scales,
        max_descriptors=feature.max_descriptors,
        contrast_threshold=feature.contrast_threshold,
        edge_threshold=feature.edge_threshold,
        num_octave_layers=feature.num_octave_layers,
        sigma=feature.sigma,
    )
    return VariantConfig(
        name=str(payload.get("name", f"variant_{index}")),
        feature=feature,
        classifier=_parse_classifier(classifier_payload),
        seed=int(payload.get("seed", index)),
    )


def config_from_mapping(payload: Mapping[str, Any]) -> BaselineConfig:
    """Materialize a baseline configuration from a resolved experiment map.

    Both the canonical repository schema and the compact
    ``sift_fisher_vectors`` baseline schema are accepted.
    """

    baseline = payload.get("baseline", payload)
    if not isinstance(baseline, Mapping):
        raise ValueError("Baseline configuration must be a mapping")

    dataset_section = payload.get("data", {})
    if not isinstance(dataset_section, Mapping):
        dataset_section = {}

    def resolve_path(value: Any, fallback: Path | None) -> Path | None:
        if value is None:
            return fallback
        return Path(str(value))

    raw_variants = baseline.get("variants")
    if raw_variants is None:
        variants = _default_variants()
    elif isinstance(raw_variants, Sequence) and not isinstance(
        raw_variants, (str, bytes)
    ):
        variants = tuple(
            _parse_variant(item, index)
            for index, item in enumerate(raw_variants)
            if isinstance(item, Mapping)
        )
    else:
        raise ValueError("baseline.variants must be a sequence")

    config = BaselineConfig(
        dataset=str(payload.get("experiment", {}).get("dataset", "ilsvrc2012"))
        if isinstance(payload.get("experiment"), Mapping)
        else "ilsvrc2012",
        train_dir=resolve_path(
            baseline.get("train_dir", dataset_section.get("train_dir")),
            Path("data/ilsvrc2012/train"),
        ),
        validation_dir=resolve_path(
            baseline.get("validation_dir", dataset_section.get("validation_dir")),
            Path("data/ilsvrc2012/val"),
        ),
        test_dir=resolve_path(
            baseline.get("test_dir", dataset_section.get("test_dir")),
            Path("data/ilsvrc2012/test"),
        ),
        class_index_path=resolve_path(
            baseline.get("class_index_path", dataset_section.get("class_index_path")),
            Path("data/ilsvrc2012/meta/class_index.json"),
        ),
        train_manifest=resolve_path(
            baseline.get("train_manifest"), None
        ),
        validation_manifest=resolve_path(
            baseline.get("validation_manifest"), None
        ),
        test_manifest=resolve_path(baseline.get("test_manifest"), None),
        num_classes=int(
            baseline.get(
                "num_classes",
                dataset_section.get("num_classes", 1_000),
            )
        ),
        image_size=int(baseline.get("image_size", DEFAULT_IMAGE_SIZE)),
        gmm_components=int(
            baseline.get("gmm_components", DEFAULT_GMM_COMPONENTS)
        ),
        gmm_max_iterations=int(
            baseline.get("gmm_max_iterations", DEFAULT_GMM_MAX_ITERATIONS)
        ),
        gmm_tolerance=float(
            baseline.get("gmm_tolerance", DEFAULT_GMM_TOLERANCE)
        ),
        gmm_regularization=float(
            baseline.get(
                "gmm_regularization", DEFAULT_GMM_REGULARIZATION
            )
        ),
        max_descriptors_per_image=int(
            baseline.get(
                "max_descriptors_per_image",
                DEFAULT_MAX_DESCRIPTORS_PER_IMAGE,
            )
        ),
        max_train_images=int(
            baseline.get("max_train_images", DEFAULT_MAX_TRAIN_IMAGES)
        ),
        max_images_per_class=int(
            baseline.get(
                "max_images_per_class", DEFAULT_MAX_IMAGES_PER_CLASS
            )
        ),
        batch_size=int(baseline.get("batch_size", DEFAULT_BATCH_SIZE)),
        max_prediction_images=int(
            baseline.get(
                "max_prediction_images", DEFAULT_MAX_PREDICTION_IMAGES
            )
        ),
        seed=int(
            baseline.get(
                "seed",
                payload.get("experiment", {}).get("seed", DEFAULT_SEED)
                if isinstance(payload.get("experiment"), Mapping)
                else DEFAULT_SEED,
            )
        ),
        variants=variants,
        status=str(baseline.get("status", "historical_approximation")),
        provenance=str(baseline.get("provenance", "reconstructed")),
    )
    config.validate()
    return config


def _extract_samples(
    root: Path,
    manifest: Path | None,
    extensions: Sequence[str],
    max_images: int,
    max_images_per_class: int,
) -> list[tuple[Path, int]]:
    """Load labeled samples from a manifest or class-directory tree."""

    if manifest is not None:
        records = _load_manifest(manifest, root, extensions)
        if max_images > 0:
            records = records[:max_images]
        if not records:
            raise ValueError(f"Manifest contains no images: {manifest}")
        return records
    return _collect_labeled_images(
        root,
        extensions,
        max_images=max_images,
        max_images_per_class=max_images_per_class,
    )


def run_sift_fisher_vectors_ilsvrc2012_evaluation(
    config: Mapping[str, Any] | BaselineConfig,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Train, evaluate, and write the ILSVRC-2012 baseline artifacts.

    Validation probabilities are averaged across all reconstructed variants.
    Test predictions are also averaged and written to a competition CSV.
    Measured test error is ``None`` because the ILSVRC-2012 competition test
    labels are unavailable.
    """

    resolved = (
        config
        if isinstance(config, BaselineConfig)
        else config_from_mapping(config)
    )
    resolved.validate()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    _seed_everything(resolved.seed)

    train_root = resolved.train_dir
    if not isinstance(train_root, Path):
        raise TypeError("train_dir must resolve to a path")
    train_records = _extract_samples(
        train_root,
        resolved.train_manifest,
        resolved.image_extensions,
        resolved.max_train_images,
        resolved.max_images_per_class,
    )
    train_paths = [record[0] for record in train_records]
    train_labels = np.asarray(
        [record[1] for record in train_records], dtype=np.int64
    )

    validation_records: list[tuple[Path, int]] = []
    if resolved.validation_dir is not None:
        validation_records = _extract_samples(
            resolved.validation_dir,
            resolved.validation_manifest,
            resolved.image_extensions,
            resolved.max_prediction_images,
            resolved.max_images_per_class,
        )
    validation_paths = [record[0] for record in validation_records]
    validation_labels = np.asarray(
        [record[1] for record in validation_records], dtype=np.int64
    )

    test_paths: list[Path] = []
    if resolved.test_dir is not None:
        if resolved.test_manifest is not None:
            test_records = _load_manifest(
                resolved.test_manifest,
                resolved.test_dir,
                resolved.image_extensions,
            )
            test_paths = [record[0] for record in test_records]
        else:
            test_paths = _collect_unlabeled_images(
                resolved.test_dir,
                resolved.image_extensions,
                resolved.max_prediction_images,
            )

    variant_probabilities: dict[str, list[np.ndarray]] = {
        "validation": [],
        "test": [],
    }
    variant_metrics: dict[str, dict[str, Any]] = {}

    for variant in resolved.variants:
        _seed_everything(variant.seed)
        extractor = cv2.SIFT_create(
            contrastThreshold=variant.feature.contrast_threshold,
            edgeThreshold=variant.feature.edge_threshold,
            nOctaveLayers=variant.feature.num_octave_layers,
            sigma=variant.feature.sigma,
        )
        gmm = _fit_fisher_gmm(
            train_records,
            variant.feature,
            resolved,
            extractor,
        )
        train_features, extracted_train_labels = _extract_fisher_vectors(
            train_paths,
            variant.feature,
            gmm,
            resolved,
            extractor,
            has_labels=True,
            labels=train_labels,
        )
        classifier = _fit_classifier(
            train_features,
            extracted_train_labels,
            variant.classifier,
            variant.seed,
        )

        if validation_paths:
            validation_features, extracted_validation_labels = (
                _extract_fisher_vectors(
                    validation_paths,
                    variant.feature,
                    gmm,
                    resolved,
                    extractor,
                    has_labels=True,
                    labels=validation_labels,
                )
            )
            validation_probabilities = classifier.predict_proba(
                validation_features
            )
            variant_probabilities["validation"].append(
                validation_probabilities
            )
            top1_accuracy, top1_error = _top_k_errors(
                validation_probabilities, extracted_validation_labels, 1
            )
            top5_accuracy, top5_error = _top_k_errors(
                validation_probabilities, extracted_validation_labels, 5
            )
            variant_metrics[variant.name] = {
                "top1_accuracy": top1_accuracy,
                "top1_error": top1_error,
                "top5_accuracy": top5_accuracy,
                "top5_error": top5_error,
                "multinomial_nll": _mean_probability_nll(
                    validation_probabilities, extracted_validation_labels
                ),
            }

        if test_paths:
            test_features, _ = _extract_fisher_vectors(
                test_paths,
                variant.feature,
                gmm,
                resolved,
                extractor,
                has_labels=False,
            )
            variant_probabilities["test"].append(
                classifier.predict_proba(test_features)
            )

    metrics: dict[str, Any] = {
        "dataset": resolved.dataset,
        "split": "validation",
        "num_examples": int(len(validation_paths)),
        "num_classes": resolved.num_classes,
        "top1_accuracy": None,
        "top1_error": None,
        "top5_accuracy": None,
        "top5_error": None,
        "multinomial_nll": None,
        "prediction_protocol": "mean_probability_across_dense_sift_fv_variants",
        "class_mapping_hash": None,
        "checkpoint": None,
        "test": {
            "split": "test",
            "num_examples": int(len(test_paths)),
            "num_classes": resolved.num_classes,
            "top1_accuracy": None,
            "top1_error": None,
            "top5_accuracy": None,
            "top5_error": None,
            "multinomial_nll": None,
            "labels_available": False,
        },
        "status": resolved.status,
        "provenance": resolved.provenance,
        "variant_metrics": variant_metrics,
        "num_variants": len(resolved.variants),
    }

    averaged_validation: np.ndarray | None = None
    if variant_probabilities["validation"]:
        averaged_validation = _average_probabilities(
            variant_probabilities["validation"]
        )
        top1_accuracy, top1_error = _top_k_errors(
            averaged_validation, validation_labels, 1
        )
        top5_accuracy, top5_error = _top_k_errors(
            averaged_validation, validation_labels, 5
        )
        metrics.update(
            {
                "top1_accuracy": top1_accuracy,
                "top1_error": top1_error,
                "top5_accuracy": top5_accuracy,
                "top5_error": top5_error,
                "multinomial_nll": _mean_probability_nll(
                    averaged_validation, validation_labels
                ),
            }
        )

    averaged_test: np.ndarray | None = None
    if variant_probabilities["test"]:
        averaged_test = _average_probabilities(variant_probabilities["test"])

    prediction_payload: dict[str, np.ndarray] = {
        "validation_image_paths": np.asarray(
            [str(path) for path in validation_paths], dtype=str
        ),
        "test_image_paths": np.asarray(
            [str(path) for path in test_paths], dtype=str
        ),
        "validation_labels": validation_labels,
        "test_labels": np.empty((0,), dtype=np.int64),
    }
    if averaged_validation is not None:
        prediction_payload["validation_probabilities"] = averaged_validation
        prediction_payload["validation_predictions"] = np.argmax(
            averaged_validation, axis=1
        )
    if averaged_test is not None:
        prediction_payload["test_probabilities"] = averaged_test
        prediction_payload["test_predictions"] = np.argmax(averaged_test, axis=1)
    np.savez_compressed(
        output_path / "predictions.npz",
        **{key: value for key, value in prediction_payload.items()},
    )

    class_index = _load_class_index(resolved.class_index_path)
    if averaged_test is not None:
        _write_submission(
            output_path / "submission.csv",
            test_paths,
            averaged_test,
            class_index,
        )

    configuration = asdict(resolved)
    with (output_path / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(_json_ready(metrics), handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (output_path / "resolved_config.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(_json_ready(configuration), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return metrics


def run_baseline(
    config_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Compatibility entry point that loads a YAML experiment configuration."""

    import yaml

    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Configuration must contain a mapping: {path}")
    return run_sift_fisher_vectors_ilsvrc2012_evaluation(payload, output_dir)


def _build_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line interface."""

    parser = argparse.ArgumentParser(
        description="Run the historical SIFT/Fisher-vector ILSVRC-2012 baseline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/reproduce.yaml"),
        help="YAML configuration containing the resolved baseline settings.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/ilsvrc2012/baselines/sift_fv"),
        help="Directory in which metrics, predictions, and submission are written.",
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=None,
        help="Override the labeled training image root.",
    )
    parser.add_argument(
        "--validation-dir",
        type=Path,
        default=None,
        help="Override the labeled validation image root.",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=None,
        help="Override the unlabeled competition test image root.",
    )
    parser.add_argument(
        "--class-index",
        type=Path,
        default=None,
        help="Override the class-index JSON path.",
    )
    parser.add_argument(
        "--gmm-components",
        type=int,
        default=DEFAULT_GMM_COMPONENTS,
        help="Number of Gaussian components in each Fisher-vector codebook.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Global random seed.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Run the baseline from the command line."""

    args = _build_argument_parser().parse_args(argv)
    import yaml

    with args.config.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Configuration must contain a mapping: {args.config}")

    experiment = payload.get("experiment_catalog", {}).get(
        "sift_fv_ilsvrc2012", {}
    )
    if not isinstance(experiment, Mapping):
        experiment = {}
    baseline_payload = dict(payload)
    baseline_payload["baseline"] = {
        **dict(experiment.get("baseline", {})),
        **dict(payload.get("baseline", {})),
    }
    if args.train_dir is not None:
        baseline_payload["baseline"]["train_dir"] = str(args.train_dir)
    if args.validation_dir is not None:
        baseline_payload["baseline"]["validation_dir"] = str(
            args.validation_dir
        )
    if args.test_dir is not None:
        baseline_payload["baseline"]["test_dir"] = str(args.test_dir)
    if args.class_index is not None:
        baseline_payload["baseline"]["class_index_path"] = str(args.class_index)
    baseline_payload["baseline"]["gmm_components"] = args.gmm_components
    baseline_payload["baseline"]["seed"] = args.seed
    return run_sift_fisher_vectors_ilsvrc2012_evaluation(
        baseline_payload,
        args.output_dir,
    )


if __name__ == "__main__":
    main()