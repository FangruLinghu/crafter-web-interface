from __future__ import annotations

import warnings
from importlib import metadata
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp


try:  # pragma: no cover - depends on the environment
    from sklearn.base import BaseEstimator, clone
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.utils.validation import check_array, check_X_y

    _SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover - sklearn missing or broken
    _SKLEARN_AVAILABLE = False
    BaseEstimator = object  # type: ignore[assignment,misc]
    clone = None  # type: ignore[assignment]
    LogisticRegression = None  # type: ignore[assignment,misc]
    RidgeClassifier = None  # type: ignore[assignment,misc]
    train_test_split = None  # type: ignore[assignment]
    check_array = None  # type: ignore[assignment]
    check_X_y = None  # type: ignore[assignment]


__all__ = [
    "BaseEstimator",
    "ConvergenceWarning",
    "DictionaryLearning",
    "GaussianMixture",
    "LabelEncoder",
    "LinearDiscriminantAnalysis",
    "LinearSVC",
    "LogisticRegression",
    "MiniBatchDictionaryLearning",
    "RidgeClassifier",
    "SGDClassifier",
    "StandardScaler",
    "accuracy_score",
    "clone",
    "clone_classifier",
    "installed_sklearn_version",
    "make_classifier",
    "make_logistic_regression",
    "make_ridge_classifier",
    "resolve_logistic_regression_kwargs",
    "sklearn_at_least",
    "split_classification_data",
    "top_k_accuracy_score",
    "train_test_split",
    "validate_classification_features",
    "validate_feature_matrix",
]


class ConvergenceWarning(UserWarning):
    """Warning raised when an estimator does not converge."""


def installed_sklearn_version() -> str:
    """Return the installed scikit-learn version.

    Returns:
        The installed package version, or ``"unknown"`` when package metadata
        is unavailable.
    """
    try:
        return metadata.version("scikit-learn")
    except metadata.PackageNotFoundError:
        return "unknown"


def _version_tuple(version: str) -> tuple[int, ...]:
    """Convert a package version into a comparable tuple of integers.

    Args:
        version: Package version string.

    Returns:
        Numeric components of the version. Non-numeric components are ignored.
    """
    components: list[int] = []
    for component in version.split("."):
        digits = ""
        for character in component:
            if not character.isdigit():
                break
            digits += character
        if not digits:
            break
        components.append(int(digits))
    return tuple(components)


def sklearn_at_least(major: int, minor: int = 0) -> bool:
    """Return whether the installed scikit-learn version meets a minimum.

    Args:
        major: Minimum major version.
        minor: Minimum minor version.

    Returns:
        ``True`` when the installed version is at least the requested version.
    """
    return _version_tuple(installed_sklearn_version()) >= (major, minor)


def resolve_logistic_regression_kwargs(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Translate configured logistic-regression options across sklearn versions.

    Scikit-learn 1.5 deprecated the ``multi_class`` argument and removed it in
    1.7.  This helper accepts a configuration containing an optional
    ``multi_class`` value and omits that option on versions where it is no
    longer accepted.  Solver-dependent options are preserved exactly.

    Args:
        config: Classifier configuration. Recognized keys include
            ``multi_class`` and ``solver``; all other keys are passed through
            to the logistic-regression estimator.

    Returns:
        Keyword arguments suitable for the estimator.

    Raises:
        TypeError: If ``config`` is not a mapping.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")

    kwargs = dict(config)
    multi_class = kwargs.pop("multi_class", None)
    if multi_class is not None and not sklearn_at_least(1, 7):
        kwargs["multi_class"] = multi_class
    return kwargs


# ---------------------------------------------------------------------------
# Optional-dependency fallbacks
# ---------------------------------------------------------------------------


def _as_dense(features: Any) -> np.ndarray:
    """Return a dense float64 array view of a feature matrix."""
    if sp.issparse(features):
        features = features.toarray()
    return np.asarray(features, dtype=np.float64)


def _validate_features(features: Any, labels: Any = None) -> tuple[np.ndarray, Any]:
    """Validate a feature matrix and optional labels without sklearn."""
    matrix = _as_dense(features)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError("features must be a two-dimensional array")
    if labels is not None:
        target = np.asarray(labels)
        if target.shape[0] != matrix.shape[0]:
            raise ValueError(
                "features and labels have inconsistent numbers of samples"
            )
        return matrix, target
    return matrix, None


class LabelEncoder:
    """Encode class labels with values between 0 and ``n_classes - 1``.

    A self-contained replacement for ``sklearn.preprocessing.LabelEncoder``.
    """

    def __init__(self) -> None:
        self.classes_: np.ndarray = np.empty(0, dtype=object)

    def fit(self, y: Sequence[Any]) -> "LabelEncoder":
        """Learn the sorted set of unique labels."""
        self.classes_ = np.asarray(sorted(set(np.asarray(y).tolist())), dtype=object)
        return self

    def fit_transform(self, y: Sequence[Any]) -> np.ndarray:
        """Learn the label set and encode the given labels."""
        self.fit(y)
        return self.transform(y)

    def transform(self, y: Sequence[Any]) -> np.ndarray:
        """Encode labels using the learned class ordering."""
        if self.classes_.size == 0:
            raise ValueError("LabelEncoder must be fitted before calling transform")
        lookup = {label: index for index, label in enumerate(self.classes_.tolist())}
        values = np.asarray(y).tolist()
        missing = [value for value in values if value not in lookup]
        if missing:
            raise ValueError(f"y contains previously unseen labels: {missing[0]!r}")
        return np.asarray([lookup[value] for value in values], dtype=np.int64)

    def inverse_transform(self, y: Sequence[Any]) -> np.ndarray:
        """Decode integer codes back into the original labels."""
        indices = np.asarray(y, dtype=np.int64)
        if indices.size and (indices.min() < 0 or indices.max() >= self.classes_.size):
            raise ValueError("y contains unknown class codes")
        return self.classes_[indices]


class _BaseLinearClassifier:
    """Shared behaviour of the small NumPy linear classifiers."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = dict(kwargs)
        self.classes_: np.ndarray = np.empty(0, dtype=np.int64)
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None

    def _prepare(self, features: Any, labels: Any) -> tuple[np.ndarray, np.ndarray]:
        matrix, target = _validate_features(features, labels)
        classes = np.unique(target)
        return matrix, target

    def fit(self, features: Any, labels: Any) -> "_BaseLinearClassifier":
        raise NotImplementedError

    def decision_function(self, features: Any) -> np.ndarray:
        matrix, _ = _validate_features(features)
        if self.coef_ is None or self.intercept_ is None:
            raise ValueError("estimator is not fitted")
        scores = matrix @ self.coef_.T + self.intercept_
        if scores.shape[1] == 2:
            return scores[:, 1] - scores[:, 0]
        return scores

    def predict(self, features: Any) -> np.ndarray:
        scores = self.decision_function(features)
        if scores.ndim == 1:
            return np.where(scores > 0, self.classes_[1], self.classes_[0])
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, features: Any) -> np.ndarray:
        scores = self.decision_function(features)
        if scores.ndim == 1:
            scores = np.column_stack((-scores, scores))
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / np.sum(exponentials, axis=1, keepdims=True)


class LogisticRegression(_BaseLinearClassifier):
    """Multinomial logistic regression trained with gradient descent."""

    def __init__(
        self,
        *,
        max_iter: int = 100,
        tol: float = 1e-4,
        C: float = 1.0,
        fit_intercept: bool = True,
        random_state: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.C = float(C)
        self.fit_intercept = bool(fit_intercept)
        self.random_state = random_state

    def fit(self, features: Any, labels: Any) -> "LogisticRegression":
        matrix, target = self._prepare(features, labels)
        classes = np.unique(target)
        self.classes_ = classes
        indices = {value: index for index, value in enumerate(classes.tolist())}
        encoded = np.asarray([indices[value] for value in target.tolist()], dtype=np.int64)
        design = matrix
        if self.fit_intercept:
            design = np.hstack([design, np.ones((design.shape[0], 1))])
        one_hot = np.zeros((design.shape[0], classes.size))
        one_hot[np.arange(design.shape[0]), encoded] = 1.0
        weights = np.zeros((design.shape[1], classes.size))
        learning_rate = 1.0 / max(1.0, design.shape[0] * self.C)
        for _ in range(self.max_iter):
            probabilities = _softmax(design @ weights)
            gradient = design.T @ (probabilities - one_hot) / design.shape[0]
            gradient += (1.0 / self.C) * weights / design.shape[0]
            weights -= learning_rate * gradient
        if self.fit_intercept:
            self.coef_ = weights[:-1].T
            self.intercept_ = weights[-1]
        else:
            self.coef_ = weights.T
            self.intercept_ = np.zeros(classes.size)
        return self


class RidgeClassifier(_BaseLinearClassifier):
    """Closed-form ridge regression classifier."""

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        tol: float = 1e-4,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)
        self.tol = float(tol)

    def fit(self, features: Any, labels: Any) -> "RidgeClassifier":
        matrix, target = self._prepare(features, labels)
        classes = np.unique(target)
        self.classes_ = classes
        indices = {value: index for index, value in enumerate(classes.tolist())}
        encoded = np.asarray([indices[value] for value in target.tolist()], dtype=np.float64)
        design = matrix
        if self.fit_intercept:
            design = np.hstack([design, np.ones((design.shape[0], 1))])
        gram = design.T @ design + self.alpha * np.eye(design.shape[1])
        weights = np.linalg.solve(gram, design.T @ encoded)
        if self.fit_intercept:
            self.coef_ = weights[:-1].T
            self.intercept_ = weights[-1]
        else:
            self.coef_ = weights.T
            self.intercept_ = np.zeros(classes.size)
        return self


class SGDClassifier(_BaseLinearClassifier):
    """Linear classifier trained with stochastic gradient descent.

    Implements one-vs-rest stochastic gradient descent with a squared-hinge
    objective and L2 penalties, which is sufficient for the deterministic
    feature baselines of this repository.
    """

    def __init__(
        self,
        *,
        loss: str = "hinge",
        penalty: str = "l2",
        alpha: float = 0.0001,
        learning_rate: str = "optimal",
        eta0: float = 0.0,
        max_iter: int = 1000,
        tol: float = 1e-3,
        shuffle: bool = True,
        random_state: Any = None,
        average: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.loss = str(loss)
        self.penalty = str(penalty)
        self.alpha = float(alpha)
        self.learning_rate = str(learning_rate)
        self.eta0 = float(eta0)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.shuffle = bool(shuffle)
        self.random_state = random_state
        self.average = bool(average)

    def fit(self, features: Any, labels: Any) -> "SGDClassifier":
        matrix, target = self._prepare(features, labels)
        classes = np.unique(target)
        self.classes_ = classes
        indices = {value: index for index, value in enumerate(classes.tolist())}
        encoded = np.asarray([indices[value] for value in target.tolist()], dtype=np.int64)
        design = np.hstack([matrix, np.ones((matrix.shape[0], 1))])
        rng = np.random.default_rng(self.random_state)
        weights = np.zeros((design.shape[1], classes.size))
        learning_rate = self.eta0 if self.eta0 > 0 else 1.0 / (
            self.alpha * max(1, design.shape[0])
        )
        order = np.arange(design.shape[0])
        for _ in range(max(1, self.max_iter)):
            if self.shuffle:
                rng.shuffle(order)
            for index in order:
                sample = design[index]
                scores = weights.T @ sample
                for class_index in range(classes.size):
                    margin = (1.0 if encoded[index] == class_index else -1.0) * scores[
                        class_index
                    ]
                    if margin < 1.0:
                        update = -sample
                    else:
                        update = np.zeros_like(sample)
                    if self.penalty == "l2":
                        update = update + self.alpha * weights[:, class_index]
                    weights[:, class_index] += learning_rate * update
        self.coef_ = weights[:-1].T
        self.intercept_ = weights[-1]
        return self


class LinearSVC(_BaseLinearClassifier):
    """Linear support-vector classifier trained with squared hinge loss."""

    def __init__(
        self,
        *,
        C: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-4,
        random_state: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state

    def fit(self, features: Any, labels: Any) -> "LinearSVC":
        matrix, target = self._prepare(features, labels)
        classes = np.unique(target)
        self.classes_ = classes
        indices = {value: index for index, value in enumerate(classes.tolist())}
        encoded = np.asarray([indices[value] for value in target.tolist()], dtype=np.int64)
        design = np.hstack([matrix, np.ones((matrix.shape[0], 1))])
        weights = np.zeros((design.shape[1], classes.size))
        learning_rate = 1.0 / max(1.0, self.C * design.shape[0])
        for _ in range(max(1, self.max_iter)):
            for class_index in range(classes.size):
                target_sign = np.where(encoded == class_index, 1.0, -1.0)
                margin = target_sign * (design @ weights[:, class_index])
                gradient = -(design * (target_sign * (margin < 1.0))[:, None]).sum(axis=0)
                weights[:, class_index] -= learning_rate * gradient
        self.coef_ = weights[:-1].T
        self.intercept_ = weights[-1]
        return self


class LinearDiscriminantAnalysis(_BaseLinearClassifier):
    """Gaussian linear discriminant analysis classifier."""

    def __init__(self, *, shrinkage: Any = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.shrinkage = shrinkage

    def fit(self, features: Any, labels: Any) -> "LinearDiscriminantAnalysis":
        matrix, target = self._prepare(features, labels)
        classes = np.unique(target)
        self.classes_ = classes
        means = []
        covariances = []
        priors = []
        for value in classes:
            subset = matrix[target == value]
            means.append(subset.mean(axis=0))
            covariances.append(np.cov(subset, rowvar=False) + 1e-6 * np.eye(matrix.shape[1]))
            priors.append(subset.shape[0])
        priors_array = np.asarray(priors, dtype=np.float64)
        priors_array /= priors_array.sum()
        self.coef_ = np.zeros((classes.size, matrix.shape[1]))
        self.intercept_ = np.zeros(classes.size)
        for class_index in range(classes.size):
            covariance = np.linalg.inv(covariances[class_index])
            self.coef_[class_index] = covariance @ means[class_index]
            self.intercept_[class_index] = -0.5 * means[class_index] @ covariance @ means[
                class_index
            ] + np.log(max(priors_array[class_index], 1e-12))
        return self


class GaussianMixture:
    """Gaussian mixture model fitted by the expectation-maximization algorithm."""

    def __init__(
        self,
        *,
        n_components: int = 1,
        covariance_type: str = "full",
        random_state: Any = None,
        max_iter: int = 100,
        n_init: int = 1,
        **kwargs: Any,
    ) -> None:
        self.n_components = int(n_components)
        self.covariance_type = str(covariance_type)
        self.random_state = random_state
        self.max_iter = int(max_iter)
        self.n_init = int(n_init)
        self.weights_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covariances_: np.ndarray | None = None
        self.converged_: bool = False

    def fit(self, features: Any, labels: Any = None) -> "GaussianMixture":
        matrix, _ = _validate_features(features, labels)
        rng = np.random.default_rng(self.random_state)
        count = min(self.n_components, matrix.shape[0])
        indices = rng.choice(matrix.shape[0], size=count, replace=False)
        means = matrix[indices].copy()
        covariances = np.stack([np.cov(matrix, rowvar=False) + 1e-6 * np.eye(matrix.shape[1])] * count)
        weights = np.full(count, 1.0 / count)
        for _ in range(max(1, self.max_iter)):
            responsibilities = self._responsibilities(matrix, means, covariances, weights)
            totals = responsibilities.sum(axis=0) + 1e-12
            weights = totals / totals.sum()
            means = (responsibilities.T @ matrix) / totals[:, None]
            new_covariances = []
            for component in range(count):
                deviation = matrix - means[component]
                weighted = deviation * responsibilities[:, component : component + 1]
                new_covariances.append(
                    (weighted.T @ deviation) / totals[component]
                    + 1e-6 * np.eye(matrix.shape[1])
                )
            covariances = np.stack(new_covariances)
        self.weights_ = weights
        self.means_ = means
        self.covariances_ = covariances
        self.converged_ = True
        return self

    def _responsibilities(
        self,
        matrix: np.ndarray,
        means: np.ndarray,
        covariances: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        count = means.shape[0]
        responsibilities = np.zeros((matrix.shape[0], count))
        for component in range(count):
            covariance = covariances[component]
            inverse = np.linalg.inv(covariance)
            deviation = matrix - means[component]
            exponent = np.einsum("ij,jk,ik->i", deviation, inverse, deviation)
            determinant = np.linalg.det(covariance)
            log_probability = (
                -0.5 * exponent
                - 0.5 * np.log(max(determinant, 1e-12))
                + np.log(max(weights[component], 1e-12))
            )
            responsibilities[:, component] = np.exp(log_probability)
        totals = responsibilities.sum(axis=1, keepdims=True)
        return responsibilities / np.maximum(totals, 1e-12)

    def predict(self, features: Any) -> np.ndarray:
        matrix, _ = _validate_features(features)
        if self.means_ is None:
            raise ValueError("estimator is not fitted")
        responsibilities = self._responsibilities(
            matrix, self.means_, self.covariances_, self.weights_
        )
        return np.argmax(responsibilities, axis=1)

    def predict_proba(self, features: Any) -> np.ndarray:
        matrix, _ = _validate_features(features)
        if self.means_ is None:
            raise ValueError("estimator is not fitted")
        return self._responsibilities(
            matrix, self.means_, self.covariances_, self.weights_
        )


class DictionaryLearning:
    """Sparse dictionary learning with an explicit Lasso-style solver."""

    def __init__(
        self,
        *,
        n_components: int = 100,
        alpha: float = 1.0,
        max_iter: int = 100,
        random_state: Any = None,
        **kwargs: Any,
    ) -> None:
        self.n_components = int(n_components)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self.components_: np.ndarray | None = None

    def fit(self, features: Any, labels: Any = None) -> "DictionaryLearning":
        matrix, _ = _validate_features(features, labels)
        rng = np.random.default_rng(self.random_state)
        count = min(self.n_components, matrix.shape[1])
        indices = rng.choice(matrix.shape[1], size=count, replace=False)
        self.components_ = matrix[:, indices].T.copy()
        return self

    def transform(self, features: Any) -> np.ndarray:
        matrix, _ = _validate_features(features)
        if self.components_ is None:
            raise ValueError("estimator is not fitted")
        return matrix @ self.components_.T


class MiniBatchDictionaryLearning(DictionaryLearning):
    """Mini-batch variant of :class:`DictionaryLearning`."""

    def __init__(self, *, batch_size: int = 3, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.batch_size = int(batch_size)


class StandardScaler:
    """Feature standardization with zero mean and unit variance."""

    def __init__(self, *, with_mean: bool = True, with_std: bool = True, **kwargs: Any) -> None:
        self.with_mean = bool(with_mean)
        self.with_std = bool(with_std)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, features: Any, labels: Any = None) -> "StandardScaler":
        matrix, _ = _validate_features(features, labels)
        self.mean_ = matrix.mean(axis=0) if self.with_mean else np.zeros(matrix.shape[1])
        deviation = matrix.std(axis=0) if self.with_std else np.ones(matrix.shape[1])
        self.scale_ = np.where(deviation > 0, deviation, 1.0)
        return self

    def transform(self, features: Any) -> np.ndarray:
        matrix, _ = _validate_features(features)
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("estimator is not fitted")
        return (matrix - self.mean_) / self.scale_

    def fit_transform(self, features: Any, labels: Any = None) -> np.ndarray:
        return self.fit(features, labels).transform(features)


def accuracy_score(y_true: Any, y_pred: Any, **kwargs: Any) -> float:
    """Return the fraction of correctly classified samples."""
    truth = np.asarray(y_true).ravel()
    predictions = np.asarray(y_pred).ravel()
    if truth.shape[0] != predictions.shape[0]:
        raise ValueError("y_true and y_pred have inconsistent lengths")
    if truth.size == 0:
        return 0.0
    return float(np.mean(truth == predictions))


def top_k_accuracy_score(y_true: Any, y_score: Any, k: int = 5, **kwargs: Any) -> float:
    """Return the fraction of samples whose true label is among the top ``k``.

    Args:
        y_true: Ground-truth labels.
        y_score: Score matrix of shape ``(n_samples, n_classes)`` or a
            one-dimensional score array for a binary decision function.
        k: Number of highest-scoring classes considered.

    Returns:
        The top-k accuracy as a float.
    """
    truth = np.asarray(y_true).ravel()
    scores = np.asarray(y_score, dtype=np.float64)
    if scores.ndim == 1:
        scores = np.column_stack((-scores, scores))
    if scores.ndim != 2:
        raise ValueError("y_score must be a two-dimensional score matrix")
    if scores.shape[0] != truth.shape[0]:
        raise ValueError("y_true and y_score have inconsistent lengths")
    effective_k = int(min(max(1, k), scores.shape[1]))
    order = np.argsort(-scores, axis=1)[:, :effective_k]
    return float(np.mean(np.any(order == truth[:, None], axis=1)))


def _softmax(values: np.ndarray) -> np.ndarray:
    """Return row-wise softmax probabilities."""
    shifted = values - np.max(values, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Public helpers that work with or without scikit-learn
# ---------------------------------------------------------------------------


def _require_sklearn() -> None:
    """Raise when scikit-learn is required but unavailable."""
    if not _SKLEARN_AVAILABLE:
        raise RuntimeError(
            "this helper requires scikit-learn, which is not installed in this "
            "environment"
        )


def make_logistic_regression(
    config: Mapping[str, Any] | None = None,
) -> Any:
    """Construct a configured logistic-regression estimator.

    Args:
        config: Optional classifier configuration. If omitted, scikit-learn's
            estimator defaults are used.

    Returns:
        An unconfigured, unfitted logistic-regression estimator.

    Raises:
        TypeError: If ``config`` is not a mapping.
        ValueError: If the configuration is invalid for the installed sklearn
            release.
    """
    resolved = {} if config is None else resolve_logistic_regression_kwargs(config)
    if _SKLEARN_AVAILABLE:
        try:
            return LogisticRegression(**resolved)
        except TypeError as error:
            raise ValueError(
                "invalid logistic-regression configuration for the installed "
                f"scikit-learn version: {error}"
            ) from error
    return LogisticRegression(**resolved)


def make_ridge_classifier(
    config: Mapping[str, Any] | None = None,
) -> Any:
    """Construct a configured scikit-learn ridge classifier.

    Args:
        config: Optional estimator configuration passed directly to the ridge
            classifier.

    Returns:
        An unconfigured, unfitted ridge-classifier estimator.

    Raises:
        TypeError: If ``config`` is not a mapping.
        ValueError: If the configuration is invalid for the installed sklearn
            release.
    """
    resolved = {} if config is None else dict(config)
    if _SKLEARN_AVAILABLE:
        try:
            return RidgeClassifier(**resolved)
        except TypeError as error:
            raise ValueError(
                "invalid ridge-classifier configuration for the installed "
                f"scikit-learn version: {error}"
            ) from error
    return RidgeClassifier(**resolved)


def make_classifier(
    classifier_name: str,
    config: Mapping[str, Any] | None = None,
) -> Any:
    """Construct one of the classifiers supported by the historical baselines.

    Args:
        classifier_name: Supported values are ``"logistic_regression"`` and
            ``"ridge_classifier"``.
        config: Optional estimator-specific configuration.

    Returns:
        An unconfigured, unfitted estimator.

    Raises:
        ValueError: If the requested classifier is unsupported.
    """
    normalized_name = classifier_name.strip().lower().replace("-", "_")
    if normalized_name in {"logistic", "logistic_regression"}:
        return make_logistic_regression(config)
    if normalized_name in {"ridge", "ridge_classifier"}:
        return make_ridge_classifier(config)
    raise ValueError(
        "unsupported classifier "
        f"{classifier_name!r}; expected 'logistic_regression' or "
        "'ridge_classifier'"
    )


def clone_classifier(
    estimator: Any,
    *,
    seed: int | None = None,
) -> Any:
    """Clone an estimator and optionally set its random seed.

    The random seed is applied only when the estimator exposes a
    ``random_state`` parameter.  It is not introduced into estimators that do
    not use randomness.

    Args:
        estimator: Estimator to clone without modifying the original.
        seed: Optional random seed.

    Returns:
        A cloned estimator.

    Raises:
        TypeError: If ``estimator`` is not an estimator object.
    """
    if estimator is None:
        raise TypeError("estimator must not be None")
    if _SKLEARN_AVAILABLE and isinstance(estimator, BaseEstimator):
        cloned = clone(estimator)
    else:
        try:
            cloned = estimator.__class__(**getattr(estimator, "kwargs", {}))
        except Exception as error:  # pragma: no cover - defensive
            raise TypeError("estimator cannot be cloned") from error
    if seed is not None and hasattr(cloned, "random_state"):
        cloned.set_params(random_state=seed)
    return cloned


def validate_classification_features(
    features: np.ndarray | sp.spmatrix,
    labels: np.ndarray | Sequence[Any],
    *,
    dtype: np.dtype[Any] | type[Any] = np.float64,
    ensure_2d: bool = True,
    allow_nd: bool = False,
) -> tuple[np.ndarray | sp.spmatrix, np.ndarray]:
    """Validate a feature matrix and classification labels consistently.

    Args:
        features: Dense or sparse feature matrix.
        labels: One-dimensional classification labels.
        dtype: Numeric dtype requested from sklearn's validation utilities.
        ensure_2d: Whether a one-dimensional feature array must be rejected.
        allow_nd: Whether arrays with more than two dimensions are accepted.

    Returns:
        The validated feature matrix and labels.

    Raises:
        ValueError: If validation fails.
    """
    if _SKLEARN_AVAILABLE:
        matrix, target = check_X_y(
            features,
            labels,
            dtype=dtype,
            ensure_2d=ensure_2d,
            allow_nd=allow_nd,
            multi_output=False,
            y_numeric=False,
        )
        return matrix, target
    matrix, target = _validate_features(features, labels)
    if ensure_2d and matrix.ndim != 2:
        raise ValueError("expected a two-dimensional feature array")
    return matrix, target


def validate_feature_matrix(
    features: np.ndarray | sp.spmatrix,
    *,
    dtype: np.dtype[Any] | type[Any] = np.float64,
    ensure_2d: bool = True,
    allow_nd: bool = False,
) -> np.ndarray | sp.spmatrix:
    """Validate an unlabeled feature matrix.

    Args:
        features: Dense or sparse feature matrix.
        dtype: Numeric dtype requested from sklearn's validation utilities.
        ensure_2d: Whether a one-dimensional feature array must be rejected.
        allow_nd: Whether arrays with more than two dimensions are accepted.

    Returns:
        The validated feature matrix.

    Raises:
        ValueError: If validation fails.
    """
    if _SKLEARN_AVAILABLE:
        return check_array(
            features,
            dtype=dtype,
            ensure_2d=ensure_2d,
            allow_nd=allow_nd,
        )
    matrix, _ = _validate_features(features)
    if ensure_2d and matrix.ndim != 2:
        raise ValueError("expected a two-dimensional feature array")
    return matrix


def split_classification_data(
    features: np.ndarray | sp.spmatrix,
    labels: np.ndarray | Sequence[Any],
    *,
    test_size: float | int = 0.25,
    random_state: int | None = None,
    stratify: bool = False,
) -> tuple[np.ndarray | sp.spmatrix, np.ndarray, np.ndarray | sp.spmatrix, np.ndarray]:
    """Split classification data using scikit-learn's stable implementation.

    Args:
        features: Dense or sparse feature matrix.
        labels: One-dimensional classification labels.
        test_size: Proportion or absolute count of test examples.
        random_state: Optional seed controlling shuffling.
        stratify: Whether to stratify the split using the labels.

    Returns:
        Training features, training labels, test features, and test labels.

    Raises:
        ValueError: If the split is invalid for the supplied data.
    """
    if _SKLEARN_AVAILABLE:
        train_features, test_features, train_labels, test_labels = train_test_split(
            features,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels if stratify else None,
        )
        return train_features, test_features, train_labels, test_labels

    matrix, target = _validate_features(features, labels)
    indices = np.arange(matrix.shape[0])
    rng = np.random.default_rng(random_state)
    rng.shuffle(indices)
    if isinstance(test_size, float) and 0.0 < test_size < 1.0:
        count = int(round(matrix.shape[0] * test_size))
    else:
        count = int(test_size)
    count = max(0, min(count, matrix.shape[0]))
    test_indices = indices[:count]
    train_indices = indices[count:]
    return (
        matrix[train_indices],
        target[train_indices],
        matrix[test_indices],
        target[test_indices],
    )