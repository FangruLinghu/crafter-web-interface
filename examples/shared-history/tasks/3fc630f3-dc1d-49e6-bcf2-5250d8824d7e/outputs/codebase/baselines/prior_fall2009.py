## baselines/prior_fall2009.py
"""Historical prior-method baseline for the ImageNet Fall 2009 experiment.

The paper cited by Krizhevsky et al. only reports the result of the prior
method; it does not describe enough implementation details to recreate that
method exactly.  This module therefore supports two explicit execution modes:

``external``
    Delegates evaluation to a reference implementation supplied by the
    experiment configuration.  The subprocess must write the canonical
    metrics JSON file used by the reproduction runner.

``fallback``
    Executes a deterministic, scalable supervised classifier based on compact
    image descriptors and stochastic-gradient classification.  This mode is a
    reproducible approximation, not a claim to reproduce the cited method.

No external command is run and no unreported hyperparameter is silently
selected unless the configuration explicitly requests the fallback mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from utils.sklearn_compat import LabelEncoder, SGDClassifier, top_k_accuracy_score


DEFAULT_NUM_CLASSES = 10_184
DEFAULT_BATCH_SIZE = 128
DEFAULT_MAX_TRAIN_IMAGES = 100_000
DEFAULT_MAX_TEST_IMAGES = 100_000
DEFAULT_IMAGE_SIZE = 64
DEFAULT_DESCRIPTOR_DIMENSION = 480
DEFAULT_MAX_ITERATIONS = 20
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_ALPHA = 0.0001
DEFAULT_LOSS = "modified_huber"
DEFAULT_RANDOM_STATE = 0


@dataclass(frozen=True)
class Sample:
    """A labeled image sample."""

    path: Path
    label: str


class ConfigurationError(ValueError):
    """Raised when the baseline configuration is incomplete or inconsistent."""


def _load_configuration(path: str | Path) -> dict[str, Any]:
    """Loads a JSON or YAML baseline configuration.

    Args:
        path: Path to the configuration file.

    Returns:
        The parsed configuration as a dictionary.

    Raises:
        ConfigurationError: If the file cannot be parsed or has no mapping at
            root.
    """

    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigurationError(f"Configuration file does not exist: {config_path}")

    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() == ".json":
        parsed = json.loads(text)
    else:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as error:
            raise ConfigurationError(
                f"YAML configuration {config_path} requires PyYAML"
            ) from error
        parsed = yaml.safe_load(text)

    if not isinstance(parsed, Mapping):
        raise ConfigurationError(
            f"Configuration root must be a mapping: {config_path}"
        )
    return dict(parsed)


def _baseline_section(config: Mapping[str, Any]) -> dict[str, Any]:
    """Returns the baseline-specific configuration section."""

    for key in ("prior_fall2009", "baseline"):
        section = config.get(key)
        if isinstance(section, Mapping):
            return dict(section)
    return {}


def _resolve_dataset_config(
    config: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolves Fall 2009 manifest, class-map, and preprocessing paths."""

    datasets = config.get("datasets")
    dataset_config: dict[str, Any] = {}
    if isinstance(datasets, Mapping):
        candidate = datasets.get("fall2009")
        if isinstance(candidate, Mapping):
            dataset_config = dict(candidate)

    train_manifest = baseline.get(
        "train_manifest",
        dataset_config.get(
            "train_manifest",
            config.get("data", {}).get("fall2009", {}).get("train_manifest"),
        ),
    )
    test_manifest = baseline.get(
        "test_manifest",
        dataset_config.get(
            "test_manifest",
            config.get("data", {}).get("fall2009", {}).get("test_manifest"),
        ),
    )
    class_index_path = baseline.get(
        "class_index_path",
        dataset_config.get(
            "class_index_path",
            config.get("data", {}).get("fall2009", {}).get("class_index_path"),
        ),
    )

    if not train_manifest or not test_manifest:
        raise ConfigurationError(
            "Fall 2009 train_manifest and test_manifest must both be configured"
        )
    if not class_index_path:
        raise ConfigurationError("Fall 2009 class_index_path must be configured")

    return {
        "train_manifest": str(Path(train_manifest).expanduser()),
        "test_manifest": str(Path(test_manifest).expanduser()),
        "class_index_path": str(Path(class_index_path).expanduser()),
        "num_classes": int(
            baseline.get("num_classes", dataset_config.get("num_classes", DEFAULT_NUM_CLASSES))
        ),
    }


def _load_class_mapping(path: str | Path) -> dict[str, int]:
    """Loads a class-name to contiguous-index mapping.

    The accepted JSON forms are ``{"class": index}`` and the common nested form
    ``{"class": {"index": index}}``.
    """

    mapping_path = Path(path).expanduser()
    if not mapping_path.is_file():
        raise ConfigurationError(f"Class index file does not exist: {mapping_path}")
    raw = json.loads(mapping_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ConfigurationError(f"Class index must contain a JSON object: {mapping_path}")

    mapping: dict[str, int] = {}
    for class_name, value in raw.items():
        if isinstance(value, Mapping):
            if "index" not in value:
                raise ConfigurationError(
                    f"Class {class_name!r} has no 'index' entry in {mapping_path}"
                )
            index = int(value["index"])
        else:
            index = int(value)
        mapping[str(class_name)] = index
    return mapping


def _parse_manifest_line(line: str, line_number: int) -> Sample:
    """Parses a manifest line.

    The canonical format is ``absolute_or_relative_image_path label``.  A tab
    is accepted as an unambiguous separator, and the final whitespace-separated
    token is treated as the label.
    """

    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        raise ValueError(f"Empty manifest line at line {line_number}")

    if "\t" in stripped:
        path_text, label = stripped.rsplit("\t", 1)
    else:
        parts = stripped.rsplit(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed manifest line at line {line_number}: {line!r}")
        path_text, label = parts
    return Sample(Path(path_text.strip()).expanduser(), label.strip())


def _read_manifest(
    path: str | Path,
    class_mapping: Mapping[str, int],
    limit: int | None,
) -> list[Sample]:
    """Reads and validates a labeled image manifest."""

    manifest_path = Path(path).expanduser()
    if not manifest_path.is_file():
        raise ConfigurationError(f"Manifest does not exist: {manifest_path}")

    samples: list[Sample] = []
    seen: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            sample = _parse_manifest_line(line, line_number)
            if sample.label not in class_mapping:
                raise ConfigurationError(
                    f"Unknown class {sample.label!r} in {manifest_path}, line {line_number}"
                )
            resolved = sample.path
            if not resolved.is_absolute():
                resolved = manifest_path.parent / resolved
            sample = Sample(resolved.resolve(), sample.label)
            if sample.path in seen:
                raise ConfigurationError(
                    f"Duplicate image in manifest {manifest_path}: {sample.path}"
                )
            seen.add(sample.path)
            samples.append(sample)
            if limit is not None and len(samples) >= limit:
                break

    if not samples:
        raise ConfigurationError(f"Manifest contains no samples: {manifest_path}")
    return samples


def _resize_gray(image: Image.Image, size: int) -> np.ndarray:
    """Converts an image to a deterministic square grayscale array."""

    grayscale = image.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(grayscale, dtype=np.float32) / 255.0


def _color_histogram(image: Image.Image, bins: int) -> np.ndarray:
    """Computes a normalized RGB histogram."""

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    indices = np.minimum((rgb * bins).astype(np.int64), bins - 1)
    histogram = np.empty((bins, bins, bins), dtype=np.float32)
    for red in range(bins):
        for green in range(bins):
            blue = indices[..., 2][(indices[..., 0] == red) & (indices[..., 1] == green)]
            histogram[red, green] = np.bincount(
                blue, minlength=bins
            ).astype(np.float32)
    histogram /= max(float(histogram.sum()), 1.0)
    return histogram.reshape(-1)


def _spatial_gradient_histogram(gray: np.ndarray, cells: int) -> np.ndarray:
    """Computes a normalized histogram of oriented spatial gradients."""

    horizontal = np.diff(gray, axis=1).ravel()
    vertical = np.diff(gray, axis=0).ravel()
    magnitude = np.sqrt(horizontal * horizontal + vertical * vertical)
    angle = np.arctan2(vertical, horizontal)
    angle = np.mod(angle, np.pi)

    cell_height = gray.shape[0] / cells
    cell_width = gray.shape[1] / cells
    histogram = np.zeros((cells * cells, 4), dtype=np.float32)
    bins = np.minimum((angle / (np.pi / 4.0)).astype(np.int64), 3)

    y_coordinates, x_coordinates = np.indices(horizontal.shape)
    cell_y = np.minimum((y_coordinates / cell_height).astype(np.int64), cells - 1)
    cell_x = np.minimum((x_coordinates / cell_width).astype(np.int64), cells - 1)
    cell_indices = cell_y * cells + cell_x
    np.add.at(histogram, (cell_indices, bins), magnitude)
    histogram /= np.maximum(np.linalg.norm(histogram, axis=1, keepdims=True), 1e-12)
    return histogram.reshape(-1)


def _descriptor(
    image: Image.Image,
    image_size: int,
    color_bins: int,
    gradient_cells: int,
) -> np.ndarray:
    """Builds the deterministic compact descriptor used by the fallback."""

    gray = _resize_gray(image, image_size)
    histogram = _color_histogram(image, color_bins)
    gradients = _spatial_gradient_histogram(gray, gradient_cells)
    descriptor = np.concatenate((histogram, gradients))
    descriptor -= np.mean(descriptor)
    scale = np.linalg.norm(descriptor)
    if scale > 0.0:
        descriptor /= scale
    return descriptor.astype(np.float32, copy=False)


def _extract_descriptors(
    samples: Sequence[Sample],
    image_size: int,
    color_bins: int,
    gradient_cells: int,
) -> np.ndarray:
    """Extracts descriptors in manifest order."""

    descriptors = np.empty((len(samples), DEFAULT_DESCRIPTOR_DIMENSION), dtype=np.float32)
    expected_dimension = color_bins**3 + gradient_cells * gradient_cells * 4
    if expected_dimension != DEFAULT_DESCRIPTOR_DIMENSION:
        raise ConfigurationError(
            "The fallback descriptor requires color_bins=6 and gradient_cells=4 "
            f"to produce {DEFAULT_DESCRIPTOR_DIMENSION} dimensions; got "
            f"{expected_dimension}"
        )
    for index, sample in enumerate(samples):
        try:
            with Image.open(sample.path) as image:
                image.load()
                descriptors[index] = _descriptor(
                    image, image_size, color_bins, gradient_cells
                )
        except (OSError, ValueError) as error:
            raise ConfigurationError(
                f"Unable to read image {sample.path}: {error}"
            ) from error
    return descriptors


def _sha256(path: str | Path) -> str:
    """Computes a file SHA-256 digest."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Atomically writes a JSON document."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, output_path)


def _canonical_metrics(
    *,
    num_examples: int,
    num_classes: int,
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray | None = None,
    method: str,
    checkpoint: str | None,
    class_mapping_hash: str,
) -> dict[str, Any]:
    """Computes the canonical classification metrics."""

    top1_accuracy = float(np.mean(labels == predictions))
    if num_classes == 1:
        top5_accuracy = top1_accuracy
    elif scores is not None:
        top5_accuracy = float(
            top_k_accuracy_score(labels, scores, k=min(5, num_classes))
        )
    else:
        top5_accuracy = top1_accuracy
    return {
        "dataset": "fall2009",
        "split": "test",
        "num_examples": int(num_examples),
        "num_classes": int(num_classes),
        "top1_accuracy": top1_accuracy,
        "top1_error": 1.0 - top1_accuracy,
        "top5_accuracy": top5_accuracy,
        "top5_error": 1.0 - top5_accuracy,
        "mean_loss": None,
        "prediction_protocol": "single_center_resized_image",
        "class_mapping_hash": class_mapping_hash,
        "checkpoint": checkpoint,
        "method": method,
        "reference_result": {
            "top1_error": 0.781,
            "top5_error": 0.609,
            "provenance": "paper_cited_prior_method",
        },
    }


def _run_external(
    baseline: Mapping[str, Any],
    output_dir: Path,
    dataset_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Runs a configured external reference implementation."""

    command = baseline.get("external_command")
    if not command:
        raise ConfigurationError(
            "Baseline mode 'external' requires baseline.prior_fall2009."
            "external_command"
        )
    if isinstance(command, str):
        arguments = [command]
    elif isinstance(command, Sequence):
        arguments = [str(argument) for argument in command]
    else:
        raise ConfigurationError("external_command must be a string or list of strings")

    metrics_path = output_dir / "metrics.json"
    environment = os.environ.copy()
    environment.update(
        {
            "FALL2009_TRAIN_MANIFEST": str(dataset_config["train_manifest"]),
            "FALL2009_TEST_MANIFEST": str(dataset_config["test_manifest"]),
            "FALL2009_CLASS_INDEX": str(dataset_config["class_index_path"]),
            "FALL2009_OUTPUT_DIR": str(output_dir),
            "FALL2009_METRICS_PATH": str(metrics_path),
        }
    )
    completed = subprocess.run(
        arguments,
        check=False,
        env=environment,
        cwd=os.getcwd(),
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"External prior-method implementation exited with status "
            f"{completed.returncode}"
        )
    if not metrics_path.is_file():
        raise RuntimeError(
            f"External prior-method implementation did not create {metrics_path}"
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(metrics, Mapping):
        raise RuntimeError("External implementation wrote an invalid metrics document")
    return dict(metrics)


def _run_fallback(
    baseline: Mapping[str, Any],
    output_dir: Path,
    dataset_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Runs the deterministic scalable supervised fallback classifier."""

    class_mapping = _load_class_mapping(str(dataset_config["class_index_path"]))
    expected_classes = int(dataset_config["num_classes"])
    if len(class_mapping) != expected_classes:
        raise ConfigurationError(
            f"Class index contains {len(class_mapping)} classes, expected "
            f"{expected_classes}"
        )

    max_train_images = int(
        baseline.get("max_train_images", DEFAULT_MAX_TRAIN_IMAGES)
    )
    max_test_images = int(baseline.get("max_test_images", DEFAULT_MAX_TEST_IMAGES))
    train_samples = _read_manifest(
        str(dataset_config["train_manifest"]), class_mapping, max_train_images
    )
    test_samples = _read_manifest(
        str(dataset_config["test_manifest"]), class_mapping, max_test_images
    )

    train_paths = {sample.path for sample in train_samples}
    test_paths = {sample.path for sample in test_samples}
    overlap = train_paths & test_paths
    if overlap:
        raise ConfigurationError(
            f"Fall 2009 train and test manifests overlap at {next(iter(overlap))}"
        )

    image_size = int(baseline.get("image_size", DEFAULT_IMAGE_SIZE))
    color_bins = int(baseline.get("color_histogram_bins", 6))
    gradient_cells = int(baseline.get("gradient_cells", 4))
    train_features = _extract_descriptors(
        train_samples, image_size, color_bins, gradient_cells
    )
    test_features = _extract_descriptors(
        test_samples, image_size, color_bins, gradient_cells
    )

    label_encoder = LabelEncoder()
    train_labels = label_encoder.fit_transform(
        [sample.label for sample in train_samples]
    )
    unknown_test_labels = set(sample.label for sample in test_samples) - set(
        label_encoder.classes_
    )
    if unknown_test_labels:
        raise ConfigurationError(
            "Test manifest contains classes absent from training: "
            + ", ".join(sorted(unknown_test_labels))
        )
    test_labels = label_encoder.transform([sample.label for sample in test_samples])

    loss = str(baseline.get("loss", DEFAULT_LOSS))
    classifier = SGDClassifier(
        loss=loss,
        penalty="l2",
        alpha=float(baseline.get("alpha", DEFAULT_ALPHA)),
        learning_rate="optimal",
        eta0=float(baseline.get("learning_rate", DEFAULT_LEARNING_RATE)),
        max_iter=int(baseline.get("max_iterations", DEFAULT_MAX_ITERATIONS)),
        tol=1e-4,
        shuffle=False,
        random_state=int(baseline.get("random_state", DEFAULT_RANDOM_STATE)),
        average=bool(baseline.get("average", True)),
    )
    classifier.fit(train_features, train_labels)
    predictions = classifier.predict(test_features)
    scores = np.asarray(classifier.decision_function(test_features), dtype=np.float64)
    if scores.ndim == 1:
        scores = np.column_stack((-scores, scores))

    class_mapping_hash = _sha256(str(dataset_config["class_index_path"]))
    return _canonical_metrics(
        num_examples=len(test_samples),
        num_classes=len(label_encoder.classes_),
        predictions=np.asarray(predictions, dtype=np.int64),
        scores=scores,
        method="deterministic_feature_fallback",
        checkpoint=None,
        class_mapping_hash=class_mapping_hash,
    )


def run_prior_fall2009_evaluation(
    config: Mapping[str, Any] | str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Runs the prior Fall 2009 baseline.

    Args:
        config: Resolved configuration mapping or path to a JSON/YAML file.
        output_dir: Directory in which ``metrics.json`` is written.

    Returns:
        The canonical metrics dictionary.

    Raises:
        ConfigurationError: If required configuration is absent or invalid.
        RuntimeError: If an external implementation fails.
    """

    if isinstance(config, (str, Path)):
        resolved_config = _load_configuration(config)
    else:
        resolved_config = dict(config)

    baseline = _baseline_section(resolved_config)
    dataset_config = _resolve_dataset_config(resolved_config, baseline)
    mode = str(baseline.get("mode", "external")).lower()
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    if mode == "external":
        metrics = _run_external(baseline, destination, dataset_config)
    elif mode == "fallback":
        metrics = _run_fallback(baseline, destination, dataset_config)
    else:
        raise ConfigurationError(
            f"Unsupported prior Fall 2009 baseline mode {mode!r}; expected "
            "'external' or 'fallback'"
        )

    metrics_path = destination / "metrics.json"
    _write_json(metrics_path, metrics)
    return metrics


def run_baseline(
    config_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Backward-compatible baseline entry point."""

    return run_prior_fall2009_evaluation(config_path, output_dir)


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Evaluate the prior-method baseline on ImageNet Fall 2009."
    )
    parser.add_argument("--config", required=True, help="Baseline YAML/JSON file")
    parser.add_argument("--output-dir", required=True, help="Metrics output directory")
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> int:
    """Command-line entry point."""

    args = _parse_args(arguments)
    try:
        run_prior_fall2009_evaluation(args.config, args.output_dir)
    except (ConfigurationError, RuntimeError) as error:
        print(f"prior_fall2009: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())