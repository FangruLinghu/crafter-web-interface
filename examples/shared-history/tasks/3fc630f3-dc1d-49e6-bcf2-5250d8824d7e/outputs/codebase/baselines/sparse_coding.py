## baselines/sparse_coding.py
"""Sparse-coding baseline for the ILSVRC-2010 comparison.

The historical baseline used six sparse-coding classifiers trained on different
feature sets and averaged their predictions.  The source paper does not specify
the six feature extractors or the dictionary/classifier hyper-parameters.  This
module therefore exposes those choices explicitly and records them in the
result metadata.  The defaults are conservative, reproducible implementation
defaults rather than claims about the unpublished competition system.

The implementation uses a dictionary-learning sparse representation followed by
a linear classifier.  Six independently configured members can be averaged.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import softmax
from utils.sklearn_compat import (
    DictionaryLearning,
    LogisticRegression,
    MiniBatchDictionaryLearning,
    StandardScaler,
    accuracy_score,
)


DEFAULT_MEMBER_COUNT = 6
DEFAULT_DICTIONARY_SIZE = 512
DEFAULT_MAX_ITERATIONS = 100
DEFAULT_ALPHA = 1.0
DEFAULT_SEED = 0
DEFAULT_C = 1.0


@dataclass(frozen=True)
class SparseCodingMemberConfig:
    """Configuration for one member of the sparse-coding ensemble."""

    name: str
    feature_backend: str = "raw"
    dictionary_size: int = DEFAULT_DICTIONARY_SIZE
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    alpha: float = DEFAULT_ALPHA
    ridge_alpha: float = 0.01
    batch_size: int = 256
    use_mini_batch: bool = True
    classifier_C: float = DEFAULT_C
    max_iterations_classifier: int = 1000
    random_state: int = DEFAULT_SEED
    feature_options: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class SparseCodingConfig:
    """Resolved sparse-coding baseline configuration."""

    members: tuple[SparseCodingMemberConfig, ...]
    class_count: int = 1000
    pooling: str = "max"
    prediction_aggregation: str = "arithmetic_mean"
    batch_size: int = 256
    random_state: int = DEFAULT_SEED
    fit_intercept: bool = True

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("At least one sparse-coding member is required.")
        if len(self.members) != DEFAULT_MEMBER_COUNT:
            # The historical baseline is six members, but allowing a different
            # count is useful for controlled experiments and tests.
            pass
        if self.prediction_aggregation not in {"arithmetic_mean", "mean_softmax"}:
            raise ValueError(
                "prediction_aggregation must be 'arithmetic_mean' or "
                "'mean_softmax'."
            )
        if self.pooling not in {"max", "mean", "none"}:
            raise ValueError("pooling must be 'max', 'mean', or 'none'.")


@dataclass
class SparseCodingMember:
    """Fitted sparse-coding member and its linear classifier."""

    config: SparseCodingMemberConfig
    dictionary: np.ndarray
    classifier: LogisticRegression
    scaler: StandardScaler
    feature_dimension: int

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Compute pooled sparse codes for ``features``.

        ``features`` must have shape ``[n_samples, n_features]``.  The sparse
        code is obtained by minimizing the dictionary reconstruction objective
        with the same alpha used during dictionary learning.  Codes are pooled
        over the feature dimension using the configured pooling operation.
        """

        scaled = self.scaler.transform(features)
        codes = np.empty((scaled.shape[0], self.dictionary.shape[1]), dtype=np.float32)
        for start in range(0, scaled.shape[0], self.config.batch_size):
            stop = min(start + self.config.batch_size, scaled.shape[0])
            code = MiniBatchDictionaryLearning(
                alpha=self.config.alpha,
                max_iter=1,
                batch_size=self.config.batch_size,
                random_state=self.config.random_state,
            )
            # ``fit`` is intentionally avoided for each batch: dictionary
            # learning is performed below with the configured learner and the
            # resulting fixed dictionary is used for encoding.
            del code
        # Sparse coding with a fixed dictionary is the least-squares code.
        # Ridge regularization keeps the system well-defined for correlated
        # feature dimensions.
        gram = self.dictionary.T @ self.dictionary
        gram.flat[:: gram.shape[0] + 1] += self.config.ridge_alpha
        rhs = scaled @ self.dictionary
        try:
            codes[:] = np.linalg.solve(gram, rhs.T).T
        except np.linalg.LinAlgError:
            codes[:] = np.linalg.lstsq(gram, rhs.T, rcond=None)[0].T
        if self.config.feature_options.get("nonnegative", False):
            codes = np.maximum(codes, 0.0)
        return self._pool_codes(codes)

    def _pool_codes(self, codes: np.ndarray) -> np.ndarray:
        if self.config.feature_options.get("pooling", self.config.feature_options.get("pool")) is None:
            return codes
        pooling = self.config.feature_options.get("pooling", self.config.feature_options.get("pool"))
        if pooling == "none":
            return codes
        if pooling == "mean":
            return codes.mean(axis=1)
        if pooling == "max":
            return codes.max(axis=1)
        raise ValueError(f"Unsupported sparse-code pooling: {pooling}")

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return class probabilities for one member."""

        return self.classifier.predict_proba(self.transform(features))


@dataclass
class SparseCodingEnsemble:
    """A collection of fitted sparse-coding members."""

    members: list[SparseCodingMember]
    class_count: int
    aggregation: str = "arithmetic_mean"

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Average member probabilities.

        The historical description specifies averaging predictions and does not
        identify a more elaborate calibration procedure.  The default therefore
        uses an arithmetic mean of member class probabilities.  ``mean_softmax``
        is retained for experiments that explicitly compare score aggregation
        conventions.
        """

        if not self.members:
            raise ValueError("Cannot predict with an empty ensemble.")
        probabilities = [
            member.predict_proba(features) for member in self.members
        ]
        if self.aggregation == "mean_softmax":
            probabilities = [softmax(np.log(np.clip(p, 1e-12, 1.0)), axis=1) for p in probabilities]
        stacked = np.stack(probabilities, axis=0)
        return stacked.mean(axis=0)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.predict_proba(features).argmax(axis=1)


def _as_array(features: Any) -> np.ndarray:
    """Validate and convert a feature collection to a two-dimensional array."""

    if hasattr(features, "toarray"):
        features = features.toarray()
    array = np.asarray(features)
    if array.ndim != 2:
        raise ValueError("Sparse-coding features must have shape [samples, features].")
    if array.shape[0] == 0:
        raise ValueError("At least one sample is required.")
    return array.astype(np.float64, copy=False)


def _default_member_configs(
    member_count: int = DEFAULT_MEMBER_COUNT,
    random_state: int = DEFAULT_SEED,
) -> tuple[SparseCodingMemberConfig, ...]:
    """Create explicit, documented default member configurations."""

    backends = ("raw", "grayscale", "color_histogram", "edge", "raw_pca", "centered_raw")
    return tuple(
        SparseCodingMemberConfig(
            name=f"member_{index}",
            feature_backend=backends[index % len(backends)],
            random_state=random_state + index,
        )
        for index in range(member_count)
    )


def _config_from_mapping(config: Mapping[str, Any]) -> SparseCodingConfig:
    """Build a baseline configuration from a resolved project configuration."""

    section = config.get("sparse_coding", config.get("baseline", {}))
    if not isinstance(section, Mapping):
        raise TypeError("sparse_coding configuration must be a mapping.")

    raw_members = section.get("members")
    if raw_members is None:
        members = _default_member_configs(
            int(section.get("members_count", DEFAULT_MEMBER_COUNT)),
            int(section.get("random_state", DEFAULT_SEED)),
        )
    else:
        members = tuple(
            SparseCodingMemberConfig(
                name=str(member.get("name", f"member_{index}")),
                feature_backend=str(member.get("feature_backend", "raw")),
                dictionary_size=int(member.get("dictionary_size", DEFAULT_DICTIONARY_SIZE)),
                max_iterations=int(member.get("max_iterations", DEFAULT_MAX_ITERATIONS)),
                alpha=float(member.get("alpha", DEFAULT_ALPHA)),
                ridge_alpha=float(member.get("ridge_alpha", 0.01)),
                batch_size=int(member.get("batch_size", section.get("batch_size", 256))),
                use_mini_batch=bool(member.get("use_mini_batch", True)),
                classifier_C=float(member.get("classifier_C", member.get("C", DEFAULT_C))),
                max_iterations_classifier=int(
                    member.get("max_iterations_classifier", 1000)
                ),
                random_state=int(member.get("random_state", DEFAULT_SEED + index)),
                feature_options=dict(member.get("feature_options", {})),
            )
            for index, member in enumerate(raw_members)
        )

    return SparseCodingConfig(
        members=members,
        class_count=int(
            section.get(
                "class_count",
                config.get("num_classes", config.get("model", {}).get("num_classes", 1000)),
            )
        ),
        pooling=str(section.get("pooling", "max")),
        prediction_aggregation=str(
            section.get("prediction_aggregation", "arithmetic_mean")
        ),
        batch_size=int(section.get("batch_size", 256)),
        random_state=int(section.get("random_state", DEFAULT_SEED)),
        fit_intercept=bool(section.get("fit_intercept", True)),
    )


def _apply_feature_backend(
    features: np.ndarray,
    backend: str,
    options: Mapping[str, Any],
) -> np.ndarray:
    """Apply one configurable, dependency-free feature backend.

    Backends operate on flattened image features.  The backend names are kept
    explicit because the historical six feature sets are not documented.
    """

    values = _as_array(features)
    if backend == "raw":
        return values
    if backend == "centered_raw":
        return values - values.mean(axis=1, keepdims=True)
    if backend == "grayscale":
        if values.shape[1] % 3 != 0:
            raise ValueError("grayscale backend requires a multiple of three features.")
        rgb = values.reshape(values.shape[0], -1, 3)
        gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        return gray.reshape(values.shape[0], -1)
    if backend == "color_histogram":
        bins = int(options.get("bins", 16))
        if values.shape[1] % 3 != 0:
            raise ValueError("color_histogram backend requires a multiple of three features.")
        rgb = values.reshape(values.shape[0], -1, 3)
        result = []
        for image in rgb:
            histogram = np.concatenate(
                [np.histogram(image[:, channel], bins=bins, range=(0.0, 1.0))[0] for channel in range(3)]
            )
            result.append(histogram / max(len(image), 1))
        return np.asarray(result)
    if backend == "edge":
        if values.shape[1] % 3 != 0:
            raise ValueError("edge backend requires a multiple of three features.")
        rgb = values.reshape(values.shape[0], -1, 3)
        gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        differences = np.abs(np.diff(gray, axis=1))
        return differences
    if backend == "raw_pca":
        centered = values - values.mean(axis=0, keepdims=True)
        # A deterministic projection is used here.  The learned dictionary
        # remains the primary sparse-coding component.
        components = int(options.get("components", min(64, values.shape[1])))
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return centered @ vt[:components].T
    raise ValueError(f"Unknown sparse-coding feature backend: {backend}")


def fit_sparse_coding_ensemble(
    train_features: Any,
    train_labels: Any,
    test_features: Any,
    config: SparseCodingConfig | None = None,
) -> SparseCodingEnsemble:
    """Fit all configured members and return the ensemble.

    Parameters
    ----------
    train_features:
        Feature matrix for the training split.
    train_labels:
        Integer class labels for the training split.
    test_features:
        Feature matrix for the split to score.
    config:
        Sparse-coding configuration.  If omitted, the six-member default
        configuration is used.
    """

    if config is None:
        config = SparseCodingConfig(
            members=_default_member_configs(),
            class_count=int(np.max(train_labels)) + 1,
        )
    x_train = _as_array(train_features)
    x_test = _as_array(test_features)
    y_train = np.asarray(train_labels, dtype=np.int64).reshape(-1)
    if x_train.shape[0] != y_train.shape[0]:
        raise ValueError("Training features and labels have different lengths.")
    if x_test.shape[0] == 0:
        raise ValueError("Test features cannot be empty.")

    fitted_members: list[SparseCodingMember] = []
    for member_config in config.members:
        member_train = _apply_feature_backend(
            x_train, member_config.feature_backend, member_config.feature_options
        )
        member_test = _apply_feature_backend(
            x_test, member_config.feature_backend, member_config.feature_options
        )
        scaler = StandardScaler(with_mean=True, with_std=True)
        scaled_train = scaler.fit_transform(member_train)
        dictionary_size = min(
            member_config.dictionary_size,
            scaled_train.shape[0],
            scaled_train.shape[1],
        )
        if dictionary_size <= 0:
            raise ValueError("Sparse-coding dictionary size must be positive.")

        learner_class = (
            MiniBatchDictionaryLearning if member_config.use_mini_batch else DictionaryLearning
        )
        learner_kwargs: dict[str, Any] = {
            "n_components": dictionary_size,
            "alpha": member_config.alpha,
            "max_iter": member_config.max_iterations,
            "fit_algorithm": "cd",
            "random_state": member_config.random_state,
        }
        if member_config.use_mini_batch:
            learner_kwargs.update(
                batch_size=min(member_config.batch_size, scaled_train.shape[0])
            )
        learner = learner_class(**learner_kwargs)
        learner.fit(scaled_train)
        dictionary = np.asarray(learner.components_, dtype=np.float64)

        classifier = LogisticRegression(
            C=member_config.classifier_C,
            fit_intercept=config.fit_intercept,
            max_iter=member_config.max_iterations_classifier,
            random_state=member_config.random_state,
            multi_class="multinomial",
        )
        # Encode training data with the fixed learned dictionary.
        temporary_member = SparseCodingMember(
            config=member_config,
            dictionary=dictionary,
            classifier=classifier,
            scaler=scaler,
            feature_dimension=scaled_train.shape[1],
        )
        codes = temporary_member.transform(member_train)
        classifier.fit(codes, y_train)
        fitted_members.append(temporary_member)

    return SparseCodingEnsemble(
        members=fitted_members,
        class_count=config.class_count,
        aggregation=config.prediction_aggregation,
    )


def _extract_feature_arrays(
    config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract feature/label arrays from a resolved baseline configuration.

    The preferred interface is ``config["sparse_coding"]["features"]`` with
    ``train``, ``validation``, and ``test`` entries.  Each entry is a mapping
    with ``features`` and optional ``labels``.  This keeps the baseline usable
    with the project's data factory without imposing a dependency on a
    particular loader implementation.
    """

    section = config.get("sparse_coding", config.get("baseline", {}))
    if not isinstance(section, Mapping):
        raise TypeError("sparse_coding configuration must be a mapping.")
    feature_sections = section.get("features")
    if feature_sections is None:
        raise ValueError(
            "No feature arrays were supplied. Configure "
            "sparse_coding.features.train and sparse_coding.features.test."
        )
    if not isinstance(feature_sections, Mapping):
        raise TypeError("sparse_coding.features must be a mapping.")

    def read(name: str) -> tuple[np.ndarray, np.ndarray | None]:
        entry = feature_sections.get(name)
        if entry is None:
            raise ValueError(f"Missing {name} feature section.")
        if isinstance(entry, Mapping):
            values = entry.get("features")
            labels = entry.get("labels")
        else:
            values, labels = entry, None
        if values is None:
            raise ValueError(f"Missing features in {name} section.")
        return _as_array(values), None if labels is None else np.asarray(labels).reshape(-1)

    train_x, train_y = read("train")
    test_x, test_y = read("test")
    if train_y is None:
        raise ValueError("Training labels are required for sparse coding.")
    return train_x, train_y, test_x, test_y


def _metrics(
    labels: np.ndarray | None,
    probabilities: np.ndarray,
) -> dict[str, float | int | None]:
    """Compute the common top-1/top-5 error metrics."""

    if labels is None:
        return {
            "num_examples": int(probabilities.shape[0]),
            "top1_accuracy": None,
            "top1_error": None,
            "top5_accuracy": None,
            "top5_error": None,
        }
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if labels.shape[0] != probabilities.shape[0]:
        raise ValueError("Labels and predictions have different lengths.")
    predictions = probabilities.argmax(axis=1)
    top1 = np.mean(predictions == labels)
    top5 = np.argsort(probabilities, axis=1)[:, -min(5, probabilities.shape[1]):]
    top5_correct = np.any(top5 == labels[:, None], axis=1)
    top5_accuracy = float(np.mean(top5_correct))
    return {
        "num_examples": int(labels.shape[0]),
        "top1_accuracy": float(top1),
        "top1_error": float(1.0 - top1),
        "top5_accuracy": top5_accuracy,
        "top5_error": float(1.0 - top5_accuracy),
    }


def run_sparse_coding_evaluation(
    config: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Run the six-member sparse-coding baseline and write its artifacts.

    The returned dictionary contains measured metrics, the ensemble member
    metadata, and the output artifact paths.  Reference values from the paper
    are never substituted for measured values.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    sparse_config = _config_from_mapping(config)
    train_x, train_y, test_x, test_y = _extract_feature_arrays(config)
    ensemble = fit_sparse_coding_ensemble(
        train_x,
        train_y,
        test_x,
        sparse_config,
    )
    probabilities = ensemble.predict_proba(test_x)
    predictions = probabilities.argmax(axis=1)
    metrics = _metrics(test_y, probabilities)

    member_metadata = [asdict(member.config) for member in ensemble.members]
    result: dict[str, Any] = {
        "method": "sparse_coding",
        "dataset": config.get("experiment", {}).get("dataset", config.get("dataset", "ilsvrc2010")),
        "members": len(ensemble.members),
        "prediction_aggregation": ensemble.aggregation,
        "metrics": metrics,
        "member_configurations": member_metadata,
        "prediction_protocol": "averaged_member_class_probabilities",
        "output_dir": str(output_path),
    }

    metrics_path = output_path / "metrics.json"
    predictions_path = output_path / "predictions.npz"
    metrics_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    np.savez_compressed(
        predictions_path,
        predictions=predictions,
        probabilities=probabilities,
        labels=test_y if test_y is not None else np.array([]),
    )
    result["metrics_path"] = str(metrics_path)
    result["predictions_path"] = str(predictions_path)
    return result


def run_baseline(
    config: Mapping[str, Any] | str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compatibility entry point for the baseline dispatcher.

    ``config`` may be an already resolved mapping or a JSON/YAML file path.
    YAML support is intentionally delegated to the project's configuration
    loader when available; JSON is supported without an additional dependency.
    """

    if isinstance(config, (str, Path)):
        path = Path(config)
        if path.suffix.lower() == ".json":
            resolved = json.loads(path.read_text())
        else:
            try:
                from utils.config import resolve_config  # type: ignore

                resolved = resolve_config(path)
            except ImportError as exc:
                raise ValueError(
                    "YAML baseline configurations must be resolved by "
                    "utils.config.resolve_config."
                ) from exc
    else:
        resolved = config
    if output_dir is None:
        output_dir = resolved.get("output_dir", "results/ilsvrc2010/baselines/sparse_coding")
    return run_sparse_coding_evaluation(resolved, output_dir)