## baselines/standard_tanh.py
"""Standard tanh neural-network baseline for the CIFAR-10 comparison.

This module implements the saturating ``tanh`` counterpart of the ReLU
network used in the paper's Figure 1 comparison:

* a four-layer convolutional network (three convolutional layers followed by
  one fully connected output layer),
* ``tanh`` neurons, i.e. ``f(x) = tanh(x)``, after every convolutional layer,
* no regularization by default (no augmentation, no dropout, no local
  response normalization, no weight decay),
* an independently configurable learning-rate search space, because the paper
  states that "the learning rates for each network were chosen independently
  to make training as fast as possible".

The exact four-layer architecture, initialization constants, pooling geometry,
momentum, batch size and learning-rate grid used by the authors are not
specified in the paper.  Every such quantity is therefore exposed as an
explicit constructor/configuration argument with a documented reconstruction
default, and the provenance of the default is recorded in the emitted
configuration metadata so that it is never confused with a paper value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import Tensor, nn

from model.activations import Activation, Tanh

__all__ = [
    "DEFAULT_ARCHITECTURE",
    "DEFAULT_LEARNING_RATE_CANDIDATES",
    "DEFAULT_WEIGHT_INIT_STD",
    "DEFAULT_BIAS_INIT_HIDDEN",
    "DEFAULT_BIAS_INIT_OUTPUT",
    "LocalResponseNormalization",
    "StandardTanhCNN",
    "LearningRateSearchSpace",
    "LearningRateTrial",
    "build_standard_tanh_cnn",
    "build_learning_rate_search_space",
    "iterations_to_target_training_error",
    "select_learning_rate",
    "run_standard_tanh_baseline",
]

# ---------------------------------------------------------------------------
# Reconstructed defaults.
#
# None of the constants below is stated by the paper for the CIFAR-10
# four-layer network.  They are reconstruction choices and are reported as
# such in the metadata written by :func:`run_standard_tanh_baseline`.
# ---------------------------------------------------------------------------

#: Reconstruction of the four-layer CIFAR-10 convolutional network used for
#: the ReLU-versus-tanh comparison.  The layer sizes follow the classical
#: four-layer CIFAR-10 convolutional network used by the authors.
DEFAULT_ARCHITECTURE: dict[str, Any] = {
    "conv1_channels": 32,
    "conv1_kernel": 3,
    "conv2_channels": 32,
    "conv2_kernel": 3,
    "conv3_channels": 64,
    "conv3_kernel": 3,
    "num_classes": 10,
    "pool_window": 2,
    "pool_stride": 2,
    "input_size": 32,
    "input_channels": 3,
}

#: Reconstruction of the independently searched learning-rate grid.  The
#: paper only states that the learning rates were chosen independently for
#: each network; the candidate values themselves are not published.
DEFAULT_LEARNING_RATE_CANDIDATES: tuple[float, ...] = (
    0.001,
    0.005,
    0.01,
    0.05,
    0.1,
    0.2,
    0.5,
)

#: Reconstruction of the weight initialization standard deviation.
DEFAULT_WEIGHT_INIT_STD: float = 0.01

#: Reconstruction of the hidden-layer bias initialization (constant one keeps
#: the tanh units away from the saturated negative regime early in training).
DEFAULT_BIAS_INIT_HIDDEN: float = 1.0

#: Reconstruction of the output-layer bias initialization.
DEFAULT_BIAS_INIT_OUTPUT: float = 0.0

#: Reconstruction of the (unpublished) SGD momentum used for the comparison.
DEFAULT_MOMENTUM: float = 0.9

#: Reconstruction of the (unpublished) batch size used for the comparison.
DEFAULT_BATCH_SIZE: int = 128

#: Target training error used by the paper's Figure 1 comparison.
DEFAULT_TARGET_TRAINING_ERROR: float = 0.25


# ---------------------------------------------------------------------------
# Local response normalization (optional; disabled for the Figure 1 baseline).
# ---------------------------------------------------------------------------

try:  # pragma: no cover - exercised only when model/lrn.py is unavailable.
    from model.lrn import LocalResponseNormalization as _SharedLRN
except Exception:  # noqa: BLE001 - fallback keeps this module self-contained.

    class _SharedLRN(nn.Module):
        """Fixed-channel-order local response normalization.

        Implements the paper's equation

        .. math::

            b^i_{x,y} =
            \\frac{a^i_{x,y}}
            {\\left(k + \\alpha \\sum_{j} (a^j_{x,y})^2\\right)^{\\beta}}

        where the sum runs over the ``n`` kernel maps centred on ``i``.
        """

        def __init__(
            self,
            num_features: int,
            k: float = 2.0,
            n: int = 5,
            alpha: float = 1e-4,
            beta: float = 0.75,
        ) -> None:
            super().__init__()
            if n % 2 == 0:
                raise ValueError("Local response normalization requires an odd 'n'.")
            self.num_features = int(num_features)
            self.k = float(k)
            self.n = int(n)
            self.alpha = float(alpha)
            self.beta = float(beta)

        def forward(self, x: Tensor) -> Tensor:
            """Normalize ``x`` of shape ``[B, C, H, W]``."""
            if x.ndim != 4:
                raise ValueError(
                    "Local response normalization expects a [B, C, H, W] tensor, "
                    f"received shape {tuple(x.shape)}."
                )
            if x.shape[1] != self.num_features:
                raise ValueError(
                    f"Expected {self.num_features} channels, received {x.shape[1]}."
                )
            channels = x.shape[1]
            radius = self.n // 2
            squares = x.pow(2)
            padded = torch.nn.functional.pad(
                squares, (0, 0, 0, 0, radius, radius), mode="constant", value=0.0
            )
            window = padded.unfold(2, self.n, 1).unfold(3, self.n, 1)
            # [B, C, H, W, n, n] -> sum over the window axes.
            divisor = window.sum(dim=(-1, -2))
            scale = torch.pow(self.k + self.alpha * divisor, self.beta)
            return x / scale


# ---------------------------------------------------------------------------
# Model.
# ---------------------------------------------------------------------------


class StandardTanhCNN(nn.Module):
    """Four-layer CIFAR-10 convolutional network with ``tanh`` neurons.

    The network consists of three convolutional layers (each followed by
    ``tanh`` and max pooling) and one fully connected output layer, i.e.
    exactly four weight-bearing layers as stated in the Figure 1 caption.

    The module returns the canonical model output mapping used throughout the
    project::

        {"logits": Tensor[B, num_classes], "features": Tensor[B, D]}
    """

    def __init__(
        self,
        architecture: Mapping[str, Any] | None = None,
        *,
        num_classes: int = 10,
        input_channels: int = 3,
        input_size: int = 32,
        conv1_channels: int = 32,
        conv1_kernel: int = 3,
        conv2_channels: int = 32,
        conv2_kernel: int = 3,
        conv3_channels: int = 64,
        conv3_kernel: int = 3,
        pool_window: int = 2,
        pool_stride: int = 2,
        lrn_enabled: bool = False,
        lrn_placement: Sequence[str] = (),
        lrn_k: float = 2.0,
        lrn_n: int = 5,
        lrn_alpha: float = 1e-4,
        lrn_beta: float = 0.75,
        dropout_probability: float = 0.0,
        weight_init_std: float = DEFAULT_WEIGHT_INIT_STD,
        bias_init_hidden: float = DEFAULT_BIAS_INIT_HIDDEN,
        bias_init_output: float = DEFAULT_BIAS_INIT_OUTPUT,
    ) -> None:
        super().__init__()

        arch: dict[str, Any] = dict(DEFAULT_ARCHITECTURE)
        if architecture:
            arch.update(dict(architecture))

        # Explicit arguments take precedence over the architecture mapping.
        resolved = {
            "num_classes": num_classes,
            "input_channels": input_channels,
            "input_size": input_size,
            "conv1_channels": conv1_channels,
            "conv1_kernel": conv1_kernel,
            "conv2_channels": conv2_channels,
            "conv2_kernel": conv2_kernel,
            "conv3_channels": conv3_channels,
            "conv3_kernel": conv3_kernel,
            "pool_window": pool_window,
            "pool_stride": pool_stride,
        }
        for key, value in resolved.items():
            if key in arch and arch[key] != value and architecture is not None:
                # The explicit keyword argument wins by construction.
                arch[key] = value
            else:
                arch[key] = value

        self.architecture = arch
        self.num_classes = int(arch["num_classes"])
        self.weight_init_std = float(weight_init_std)
        self.bias_init_hidden = float(bias_init_hidden)
        self.bias_init_output = float(bias_init_output)
        self.lrn_enabled = bool(lrn_enabled)
        self.lrn_placement = tuple(lrn_placement)
        self.dropout_probability = float(dropout_probability)

        self.activation: Activation = Tanh()

        self.conv1 = nn.Conv2d(
            int(arch["input_channels"]),
            int(arch["conv1_channels"]),
            kernel_size=int(arch["conv1_kernel"]),
            padding=int(arch["conv1_kernel"]) // 2,
        )
        self.conv2 = nn.Conv2d(
            int(arch["conv1_channels"]),
            int(arch["conv2_channels"]),
            kernel_size=int(arch["conv2_kernel"]),
            padding=int(arch["conv2_kernel"]) // 2,
        )
        self.conv3 = nn.Conv2d(
            int(arch["conv2_channels"]),
            int(arch["conv3_channels"]),
            kernel_size=int(arch["conv3_kernel"]),
            padding=int(arch["conv3_kernel"]) // 2,
        )

        pool_window = int(arch["pool_window"])
        pool_stride = int(arch["pool_stride"])
        self.pool1 = nn.MaxPool2d(pool_window, pool_stride)
        self.pool2 = nn.MaxPool2d(pool_window, pool_stride)
        self.pool3 = nn.MaxPool2d(pool_window, pool_stride)

        self.lrn1 = _SharedLRN(
            int(arch["conv1_channels"]), k=lrn_k, n=lrn_n, alpha=lrn_alpha, beta=lrn_beta
        )
        self.lrn2 = _SharedLRN(
            int(arch["conv2_channels"]), k=lrn_k, n=lrn_n, alpha=lrn_alpha, beta=lrn_beta
        )
        self.lrn3 = _SharedLRN(
            int(arch["conv3_channels"]), k=lrn_k, n=lrn_n, alpha=lrn_alpha, beta=lrn_beta
        )

        self.dropout = nn.Dropout(p=self.dropout_probability) if self.dropout_probability > 0 else None

        with torch.no_grad():
            spatial = int(arch["input_size"])
            for _ in range(3):
                spatial = spatial // pool_stride
            self.feature_dim = int(arch["conv3_channels"]) * spatial * spatial

        self.fc = nn.Linear(self.feature_dim, self.num_classes)

        self.reset_parameters()

    # -- initialization ----------------------------------------------------
    def reset_parameters(self) -> None:
        """Initialize weights from ``N(0, std^2)`` and biases as configured."""
        for module in (self.conv1, self.conv2, self.conv3, self.fc):
            nn.init.normal_(module.weight, mean=0.0, std=self.weight_init_std)
        nn.init.constant_(self.conv1.bias, self.bias_init_output)
        nn.init.constant_(self.conv2.bias, self.bias_init_hidden)
        nn.init.constant_(self.conv3.bias, self.bias_init_hidden)
        nn.init.constant_(self.fc.bias, self.bias_init_output)

    # -- helpers -----------------------------------------------------------
    def _maybe_lrn(self, x: Tensor, placement: str, module: nn.Module) -> Tensor:
        """Apply local response normalization when enabled at ``placement``."""
        if self.lrn_enabled and placement in self.lrn_placement:
            return module(x)
        return x

    # -- forward -----------------------------------------------------------
    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Run the forward pass.

        Args:
            x: Input tensor of shape ``[B, 3, 32, 32]``.

        Returns:
            Mapping with ``"logits"`` of shape ``[B, num_classes]`` and
            ``"features"`` of shape ``[B, feature_dim]`` (the flattened
            output of the third convolutional stage).
        """
        if x.ndim != 4:
            raise ValueError(
                f"Expected a [B, C, H, W] input tensor, received {tuple(x.shape)}."
            )
        features = self.activation(self.conv1(x))
        features = self._maybe_lrn(features, "after_conv1", self.lrn1)
        features = self.pool1(features)
        features = self.activation(self.conv2(features))
        features = self._maybe_lrn(features, "after_conv2", self.lrn2)
        features = self.pool2(features)
        features = self.activation(self.conv3(features))
        features = self._maybe_lrn(features, "after_conv3", self.lrn3)
        features = self.pool3(features)
        flat = torch.flatten(features, 1)
        if self.dropout is not None:
            flat = self.dropout(flat)
        logits = self.fc(flat)
        return {"logits": logits, "features": flat}

    def forward_features(self, x: Tensor) -> Tensor:
        """Return the flattened third-stage activation (feature vector)."""
        return self.forward(x)["features"]

    # Alias kept for compatibility with the evaluation feature extractor.
    extract_features = forward_features


# ---------------------------------------------------------------------------
# Learning-rate search space.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LearningRateSearchSpace:
    """Independently searched learning rates for one activation variant.

    Attributes:
        candidates: Candidate learning rates to try.
        selection_metric: Metric minimized during selection.
        tie_breaker: Secondary criterion applied on ties.
        target_training_error: Training error defining the Figure 1 target.
    """

    candidates: tuple[float, ...] = DEFAULT_LEARNING_RATE_CANDIDATES
    selection_metric: str = "iterations_to_target_training_error"
    tie_breaker: str = "lowest_training_error_at_target_iteration"
    target_training_error: float = DEFAULT_TARGET_TRAINING_ERROR

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError("The learning-rate search space must contain candidates.")
        if any(float(value) <= 0.0 for value in self.candidates):
            raise ValueError("Learning-rate candidates must be strictly positive.")
        if not 0.0 < float(self.target_training_error) < 1.0:
            raise ValueError("The target training error must lie strictly in (0, 1).")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable description of the search space."""
        return {
            "candidates": [float(value) for value in self.candidates],
            "selection_metric": self.selection_metric,
            "tie_breaker": self.tie_breaker,
            "target_training_error": float(self.target_training_error),
        }


@dataclass
class LearningRateTrial:
    """Outcome of training one candidate learning rate to the target error.

    Attributes:
        learning_rate: The tested learning rate.
        records: Per-iteration records containing at least ``"iteration"``
            and ``"training_top1_error"`` entries.
        final_training_error: Training error reached at the last record.
    """

    learning_rate: float
    records: list[dict[str, Any]] = field(default_factory=list)
    final_training_error: float = float("nan")

    @property
    def iterations_to_target(self) -> int | None:
        """First iteration at which the training error reaches the target."""
        return iterations_to_target_training_error(
            self.records, target_training_error=DEFAULT_TARGET_TRAINING_ERROR
        )


def iterations_to_target_training_error(
    records: Iterable[Mapping[str, Any]],
    target_training_error: float = DEFAULT_TARGET_TRAINING_ERROR,
) -> int | None:
    """Return the first iteration whose training top-1 error meets the target.

    Args:
        records: Iterable of mappings with ``"iteration"`` and
            ``"training_top1_error"`` keys.
        target_training_error: Target error, ``0.25`` in the paper.

    Returns:
        The first qualifying iteration, or ``None`` if the target is never
        reached.
    """
    if not 0.0 < float(target_training_error) < 1.0:
        raise ValueError("The target training error must lie strictly in (0, 1).")
    for record in records:
        error = float(record["training_top1_error"])
        if error <= float(target_training_error):
            return int(record["iteration"])
    return None


def select_learning_rate(
    trials: Sequence[LearningRateTrial],
    target_training_error: float = DEFAULT_TARGET_TRAINING_ERROR,
) -> dict[str, Any]:
    """Select the fastest learning rate according to the paper's criterion.

    The paper chooses the learning rate that makes training "as fast as
    possible", i.e. the candidate reaching the 25% training error in the
    fewest iterations.  Ties are broken by the lower training error at the
    target iteration.

    Args:
        trials: Completed candidate trials.
        target_training_error: Target training error.

    Returns:
        Mapping with the selected learning rate, its iteration count and the
        full ranking of candidates.
    """
    if not trials:
        raise ValueError("At least one learning-rate trial is required.")

    scored: list[dict[str, Any]] = []
    for trial in trials:
        iteration = iterations_to_target_training_error(
            trial.records, target_training_error=target_training_error
        )
        error_at_target: float | None = None
        if iteration is not None:
            for record in trial.records:
                if int(record["iteration"]) == iteration:
                    error_at_target = float(record["training_top1_error"])
                    break
        scored.append(
            {
                "learning_rate": float(trial.learning_rate),
                "iterations_to_target": iteration,
                "training_error_at_target": error_at_target,
                "final_training_error": float(trial.final_training_error),
            }
        )

    def sort_key(entry: Mapping[str, Any]) -> tuple[float, float, float]:
        iteration = entry["iterations_to_target"]
        if iteration is None:
            return (float("inf"), float("inf"), float(entry["learning_rate"]))
        error = entry["training_error_at_target"]
        error_value = float("inf") if error is None else float(error)
        return (float(iteration), error_value, float(entry["learning_rate"]))

    ranking = sorted(scored, key=sort_key)
    best = ranking[0]
    return {
        "selected_learning_rate": best["learning_rate"],
        "iterations_to_target": best["iterations_to_target"],
        "target_training_error": float(target_training_error),
        "ranking": ranking,
    }


# ---------------------------------------------------------------------------
# Factory helpers.
# ---------------------------------------------------------------------------


def build_standard_tanh_cnn(config: Mapping[str, Any] | None = None) -> StandardTanhCNN:
    """Construct the four-layer ``tanh`` network from a resolved configuration.

    The configuration may specify the architecture under
    ``model.architecture`` (as in ``configs/cifar10.yaml``) and optional
    local-response-normalization settings under
    ``model.local_response_normalization``.  Any value that the configuration
    leaves unresolved falls back to the documented reconstruction defaults.

    Args:
        config: Resolved configuration mapping, or ``None`` for defaults.

    Returns:
        A configured :class:`StandardTanhCNN`.
    """
    config = dict(config or {})
    model_cfg = dict(config.get("model") or {})
    architecture = dict(model_cfg.get("architecture") or {})

    num_classes = int(
        model_cfg.get("num_classes")
        or (config.get("experiment") or {}).get("num_classes")
        or (config.get("data") or {}).get("num_classes")
        or DEFAULT_ARCHITECTURE["num_classes"]
    )

    lrn_cfg = dict(model_cfg.get("local_response_normalization") or {})
    lrn_enabled = bool(lrn_cfg.get("enabled", False))
    lrn_placement = tuple(lrn_cfg.get("placement") or ())

    init_cfg = dict(model_cfg.get("initialization") or {})
    weights_cfg = dict(init_cfg.get("weights") or {})
    bias_cfg = dict(init_cfg.get("biases") or {})

    weight_std = weights_cfg.get("std")
    weight_std = (
        float(weight_std) if weight_std is not None else DEFAULT_WEIGHT_INIT_STD
    )
    bias_hidden = bias_cfg.get("hidden")
    bias_hidden = (
        float(bias_hidden) if bias_hidden is not None else DEFAULT_BIAS_INIT_HIDDEN
    )
    bias_output = bias_cfg.get("output")
    bias_output = (
        float(bias_output) if bias_output is not None else DEFAULT_BIAS_INIT_OUTPUT
    )

    dropout_cfg = dict(model_cfg.get("dropout") or {})
    dropout_probability = float(dropout_cfg.get("probability", 0.0) or 0.0)

    return StandardTanhCNN(
        architecture,
        num_classes=num_classes,
        lrn_enabled=lrn_enabled,
        lrn_placement=lrn_placement,
        lrn_k=float(lrn_cfg.get("k", 2.0)),
        lrn_n=int(lrn_cfg.get("n", 5)),
        lrn_alpha=float(lrn_cfg.get("alpha", 1e-4)),
        lrn_beta=float(lrn_cfg.get("beta", 0.75)),
        dropout_probability=dropout_probability,
        weight_init_std=weight_std,
        bias_init_hidden=bias_hidden,
        bias_init_output=bias_output,
    )


def build_learning_rate_search_space(
    config: Mapping[str, Any] | None = None,
) -> LearningRateSearchSpace:
    """Build the independent learning-rate search space from a configuration.

    Args:
        config: Resolved configuration mapping, or ``None`` for defaults.

    Returns:
        The configured :class:`LearningRateSearchSpace`.
    """
    config = dict(config or {})
    search_cfg = dict(config.get("learning_rate_search") or {})

    candidates = search_cfg.get("candidates")
    if candidates:
        resolved_candidates = tuple(float(value) for value in candidates)
    else:
        resolved_candidates = DEFAULT_LEARNING_RATE_CANDIDATES

    training_cfg = dict(config.get("training") or {})
    target = training_cfg.get("target_training_error")
    target = (
        float(target) if target is not None else DEFAULT_TARGET_TRAINING_ERROR
    )

    return LearningRateSearchSpace(
        candidates=resolved_candidates,
        selection_metric=str(
            search_cfg.get("selection_metric", "iterations_to_target_training_error")
        ),
        tie_breaker=str(
            search_cfg.get("tie_breaker", "lowest_training_error_at_target_iteration")
        ),
        target_training_error=target,
    )


def run_standard_tanh_baseline(
    config: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Materialize the tanh baseline configuration and model summary.

    This entry point performs the deterministic part of the baseline: it
    builds the network, resolves the independent learning-rate search space,
    records the provenance of every reconstructed constant and writes a
    machine-readable summary of the baseline to ``output_dir``.

    Args:
        config: Resolved configuration mapping, or ``None`` for defaults.
        output_dir: Directory that receives ``standard_tanh_baseline.json``.

    Returns:
        The summary mapping that was written to disk.
    """
    resolved_config = dict(config or {})
    model = build_standard_tanh_cnn(resolved_config)
    search_space = build_learning_rate_search_space(resolved_config)

    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    summary: dict[str, Any] = {
        "baseline": "standard_tanh",
        "activation": {"name": "tanh", "equation": "f(x) = tanh(x)"},
        "weighted_layers": 4,
        "architecture": model.architecture,
        "feature_dim": model.feature_dim,
        "parameter_count": parameter_count,
        "learning_rate_search": search_space.to_dict(),
        "regularization": {
            "augmentation": False,
            "dropout": model.dropout_probability,
            "local_response_normalization": model.lrn_enabled,
            "weight_decay": 0.0,
        },
        "provenance": {
            "four_layer_architecture": "reconstructed",
            "weight_initialization_std": "reconstructed",
            "bias_initialization": "reconstructed",
            "pooling_geometry": "reconstructed",
            "optimizer_momentum": "reconstructed",
            "optimizer_batch_size": "reconstructed",
            "learning_rate_grid": "reconstructed",
            "tanh_activation": "paper",
            "target_training_error": "paper",
            "no_regularization": "paper",
        },
    }

    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / "standard_tanh_baseline.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        summary["written_to"] = str(path)

    return summary