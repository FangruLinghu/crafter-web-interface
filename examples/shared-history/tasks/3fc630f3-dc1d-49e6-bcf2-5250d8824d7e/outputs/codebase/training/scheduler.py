## training/scheduler.py
"""Validation-plateau learning-rate scheduler.

This module implements the paper's manually controlled learning-rate policy:
when validation error stops improving, the common learning rate is divided
by ten.  Patience and the stagnation criterion are obtained from the
resolved configuration rather than being silently hard-coded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from training.optimizer import MomentumSGD


__all__ = ["SchedulerDecision", "ValidationPlateauScheduler"]


@dataclass(frozen=True)
class SchedulerDecision:
    """Immutable record of a learning-rate reduction."""

    epoch: int
    iteration: int
    metric_name: str
    metric_value: float
    best_metric_value: float
    previous_learning_rate: float
    new_learning_rate: float
    reason: str


def _get_mapping(config: Any, *names: str) -> Optional[Mapping[str, Any]]:
    """Return the first mapping-valued configuration entry in ``names``."""
    for name in names:
        if isinstance(config, Mapping):
            value = config.get(name)
        else:
            value = getattr(config, name, None)
        if isinstance(value, Mapping):
            return value
    return None


def _get_value(config: Any, *names: str) -> Any:
    """Return the first present configuration value in ``names``."""
    for name in names:
        if isinstance(config, Mapping):
            if name in config:
                return config[name]
        elif hasattr(config, name):
            return getattr(config, name)
    return None


class ValidationPlateauScheduler:
    """Divide a common learning rate after validation stagnation.

    Args:
        optimizer: Momentum-SGD optimizer whose parameter groups receive the
            updated common learning rate.
        config: Resolved project configuration.  Scheduler settings are read
            from ``scheduler``, ``training.scheduler``, or
            ``training.learning_rate_schedule``.  Patience must be present in
            one of these sections.
    """

    _REASON = "validation error stopped improving"

    def __init__(self, optimizer: MomentumSGD, config: Any) -> None:
        if not isinstance(optimizer, MomentumSGD):
            raise TypeError(
                "optimizer must be an instance of training.optimizer.MomentumSGD"
            )
        if config is None:
            raise ValueError("config must be provided")

        self.optimizer = optimizer
        self.config = config

        scheduler_config = _get_mapping(
            config, "scheduler", "lr_scheduler", "learning_rate_scheduler"
        )
        training_config = _get_mapping(config, "training")
        if scheduler_config is None and training_config is not None:
            scheduler_config = _get_mapping(
                training_config, "scheduler", "lr_scheduler", "learning_rate_schedule"
            )
        if scheduler_config is None:
            scheduler_config = _get_mapping(
                training_config, "learning_rate_schedule"
            )

        self.scheduler_config: Mapping[str, Any] = (
            scheduler_config if scheduler_config is not None else {}
        )

        self.monitor: str = str(
            _get_value(self.scheduler_config, "monitor")
            or "validation_top1_error"
        )
        self.factor: float = float(
            _get_value(self.scheduler_config, "factor")
            if _get_value(self.scheduler_config, "factor") is not None
            else 0.1
        )
        self.min_delta: float = float(
            _get_value(self.scheduler_config, "min_delta")
            if _get_value(self.scheduler_config, "min_delta") is not None
            else 0.0
        )
        self.min_lr: float = float(
            _get_value(self.scheduler_config, "min_lr")
            if _get_value(self.scheduler_config, "min_lr") is not None
            else 0.0
        )

        patience_value = _get_value(self.scheduler_config, "patience")
        if patience_value is None:
            raise ValueError(
                "Scheduler patience must be provided in the resolved "
                "configuration (scheduler.patience or an equivalent section)."
            )
        self.patience: int = int(patience_value)

        mode_value = _get_value(self.scheduler_config, "mode")
        self.mode: str = str(
            mode_value if mode_value is not None else "manual_divide_by_10"
        ).lower()

        if self.patience < 1:
            raise ValueError("Scheduler patience must be at least 1.")
        if self.factor <= 0.0:
            raise ValueError("Scheduler factor must be positive.")
        if self.min_delta < 0.0:
            raise ValueError("Scheduler min_delta must be non-negative.")
        if self.min_lr < 0.0:
            raise ValueError("Scheduler min_lr must be non-negative.")

        if self.mode in {"max", "accuracy", "maximize"}:
            self._greater_is_better = True
        elif self.mode in {"min", "error", "minimize"}:
            self._greater_is_better = False
        else:
            metric_lower = self.monitor.lower()
            self._greater_is_better = any(
                token in metric_lower
                for token in ("accuracy", "acc", "precision", "recall", "f1")
            )

        self.best_metric_value: float = float("inf")
        self.num_bad_epochs: int = 0
        self.last_epoch: int = -1
        self.global_step: int = 0
        self.learning_rate_reduction_count: int = 0
        self._history: list[SchedulerDecision] = []

        self._record_criterion()

    def _record_criterion(self) -> None:
        """Record the resolved improvement criterion in mutable config state."""
        target: Any
        if isinstance(self.config, dict):
            target = self.config.setdefault("scheduler", {})
        else:
            target = getattr(self.config, "scheduler", None)
            if not isinstance(target, dict):
                target = {}
                try:
                    setattr(self.config, "scheduler", target)
                except (AttributeError, TypeError):
                    target = None
        if not isinstance(target, dict):
            return

        target.setdefault("monitor", self.monitor)
        target.setdefault("factor", self.factor)
        target.setdefault("patience", self.patience)
        target.setdefault("min_delta", self.min_delta)
        target.setdefault("min_lr", self.min_lr)
        target.setdefault("mode", self.mode)
        target["improvement_direction"] = (
            "max" if self._greater_is_better else "min"
        )
        target["improvement_rule"] = (
            "current > best + min_delta"
            if self._greater_is_better
            else "current < best - min_delta"
        )

    def step(
        self,
        metric_value: float,
        epoch: Optional[int] = None,
        iteration: Optional[int] = None,
    ) -> Optional[SchedulerDecision]:
        """Process one validation metric and reduce the learning rate if needed.

        Args:
            metric_value: Current validation metric.
            epoch: Epoch associated with the validation result.  When omitted,
                the next epoch number is used.
            iteration: Iteration associated with the validation result.  When
                omitted, the current global step is used.

        Returns:
            A :class:`SchedulerDecision` when the learning rate is reduced;
            otherwise ``None``.
        """
        value = float(metric_value)
        if value != value:
            raise ValueError("metric_value must not be NaN.")

        current_epoch = self.last_epoch + 1 if epoch is None else int(epoch)
        current_iteration = self.global_step if iteration is None else int(iteration)
        self.last_epoch = current_epoch
        self.global_step += 1

        if self._greater_is_better:
            improved = value > self.best_metric_value + self.min_delta
        else:
            improved = value < self.best_metric_value - self.min_delta

        if improved:
            self.best_metric_value = value
            self.num_bad_epochs = 0
            return None

        self.num_bad_epochs += 1
        if self.num_bad_epochs < self.patience:
            return None

        previous_learning_rate = self.optimizer.get_learning_rate()
        new_learning_rate = max(
            self.min_lr, previous_learning_rate * self.factor
        )
        self.optimizer.set_learning_rate(new_learning_rate)
        self.learning_rate_reduction_count += 1
        self.num_bad_epochs = 0

        decision = SchedulerDecision(
            epoch=current_epoch,
            iteration=current_iteration,
            metric_name=self.monitor,
            metric_value=value,
            best_metric_value=self.best_metric_value,
            previous_learning_rate=previous_learning_rate,
            new_learning_rate=new_learning_rate,
            reason=self._REASON,
        )
        self._history.append(decision)
        return decision

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable scheduler and learning-rate state."""
        return {
            "best_metric_value": self.best_metric_value,
            "num_bad_epochs": self.num_bad_epochs,
            "last_epoch": self.last_epoch,
            "global_step": self.global_step,
            "learning_rate_reduction_count": self.learning_rate_reduction_count,
            "learning_rate": self.optimizer.get_learning_rate(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore scheduler state and synchronize the optimizer learning rate."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping.")

        required = (
            "best_metric_value",
            "num_bad_epochs",
            "last_epoch",
            "global_step",
            "learning_rate_reduction_count",
            "learning_rate",
        )
        missing = [key for key in required if key not in state]
        if missing:
            raise ValueError(
                f"Scheduler state is missing required keys: {', '.join(missing)}"
            )

        self.best_metric_value = float(state["best_metric_value"])
        self.num_bad_epochs = int(state["num_bad_epochs"])
        self.last_epoch = int(state["last_epoch"])
        self.global_step = int(state["global_step"])
        self.learning_rate_reduction_count = int(
            state["learning_rate_reduction_count"]
        )
        self.optimizer.set_learning_rate(float(state["learning_rate"]))

    def history(self) -> list[SchedulerDecision]:
        """Return learning-rate reductions in chronological order."""
        return list(self._history)