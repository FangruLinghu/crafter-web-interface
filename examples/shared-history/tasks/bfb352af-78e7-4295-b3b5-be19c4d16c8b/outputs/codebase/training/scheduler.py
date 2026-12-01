## training/scheduler.py
"""Validation-monitored learning-rate scheduling for AlexNet training.

The schedule follows the paper's manual learning-rate policy: when the
validation error has stopped improving, the learning rate is divided by ten.
The number of reductions is bounded, while training itself is not terminated by
this scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional

import torch

from training.sgd import SGDWithMomentum, SGDSettings


@dataclass
class SchedulerConfig:
    """Configuration for the manual validation-monitored schedule.

    Attributes:
        initial_learning_rate: Learning rate used at the beginning of training.
        factor: Multiplicative factor applied after a reduction.
        max_reductions: Maximum number of allowed learning-rate reductions.
        patience: Number of consecutive non-improving observations required
            before reducing the learning rate.
        monitor: Key identifying the monitored validation metric in the metrics
            dictionary. The canonical monitor is ``top1_error``.
        min_delta: Minimum absolute improvement required to reset the patience
            counter. For a lower-is-better metric, improvement is defined as
            ``value < best_value - min_delta``.
    """

    initial_learning_rate: float
    factor: float = 0.1
    max_reductions: int = 3
    patience: int
    monitor: str = "top1_error"
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        """Validate scheduler configuration values."""
        if not math.isfinite(self.initial_learning_rate):
            raise ValueError("initial_learning_rate must be finite.")
        if self.initial_learning_rate <= 0.0:
            raise ValueError("initial_learning_rate must be positive.")
        if not math.isfinite(self.factor):
            raise ValueError("factor must be finite.")
        if self.factor <= 0.0:
            raise ValueError("factor must be positive.")
        if self.max_reductions < 0:
            raise ValueError("max_reductions must be non-negative.")
        if self.patience <= 0:
            raise ValueError("patience must be positive.")
        if not self.monitor:
            raise ValueError("monitor must be a non-empty metric name.")
        if not math.isfinite(self.min_delta):
            raise ValueError("min_delta must be finite.")
        if self.min_delta < 0.0:
            raise ValueError("min_delta must be non-negative.")


@dataclass
class SchedulerState:
    """Checkpointable state maintained by :class:`ManualDivideByTenScheduler`."""

    current_learning_rate: float
    best_value: Optional[float] = None
    num_bad_epochs: int = 0
    num_reductions: int = 0
    last_reduction_step: Optional[int] = None
    last_reduction_epoch: Optional[int] = None
    history: list[dict] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Normalize mutable state and validate its values."""
        if self.history is None:
            self.history = []
        if not math.isfinite(self.current_learning_rate):
            raise ValueError("current_learning_rate must be finite.")
        if self.current_learning_rate <= 0.0:
            raise ValueError("current_learning_rate must be positive.")
        if self.best_value is not None and not math.isfinite(self.best_value):
            raise ValueError("best_value must be finite when provided.")
        if self.num_bad_epochs < 0:
            raise ValueError("num_bad_epochs must be non-negative.")
        if self.num_reductions < 0:
            raise ValueError("num_reductions must be non-negative.")


class ManualDivideByTenScheduler:
    """Reduce the learning rate after validation metric plateaus.

    The scheduler accepts either :class:`SGDWithMomentum` or
    :class:`SGDSettings`. When an optimizer object is supplied, the current
    learning rate is updated through ``set_learning_rate`` so that the
    optimizer and scheduler remain synchronized.
    """

    def __init__(
        self,
        optimizer: SGDSettings | SGDWithMomentum,
        config: SchedulerConfig,
    ) -> None:
        """Initialize the scheduler and synchronize its learning rate.

        Args:
            optimizer: The custom optimizer or its settings object.
            config: Scheduler configuration.

        Raises:
            TypeError: If ``optimizer`` has an unsupported type.
            ValueError: If the optimizer's current learning rate is invalid.
        """
        if not isinstance(config, SchedulerConfig):
            raise TypeError("config must be a SchedulerConfig instance.")
        if not isinstance(optimizer, (SGDSettings, SGDWithMomentum)):
            raise TypeError(
                "optimizer must be an SGDSettings or SGDWithMomentum instance."
            )

        self.optimizer = optimizer
        self.config = config

        if isinstance(optimizer, SGDWithMomentum):
            optimizer.set_learning_rate(config.initial_learning_rate)
            current_learning_rate = optimizer.settings.learning_rate
        else:
            optimizer.learning_rate = config.initial_learning_rate
            current_learning_rate = optimizer.learning_rate

        self.state = SchedulerState(current_learning_rate=current_learning_rate)

    def state_dict(self) -> Dict[str, Any]:
        """Return the complete checkpointable scheduler state.

        Returns:
            A dictionary containing all scheduler state fields and the full
            learning-rate reduction history.
        """
        return {
            "current_learning_rate": self.state.current_learning_rate,
            "best_value": self.state.best_value,
            "num_bad_epochs": self.state.num_bad_epochs,
            "num_reductions": self.state.num_reductions,
            "last_reduction_step": self.state.last_reduction_step,
            "last_reduction_epoch": self.state.last_reduction_epoch,
            "history": [dict(record) for record in self.state.history],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore scheduler state and synchronize the optimizer learning rate.

        Args:
            state: State previously produced by :meth:`state_dict`.

        Raises:
            TypeError: If ``state`` is not a mapping.
            KeyError: If a required state field is missing.
            ValueError: If the stored state is invalid.
        """
        if not isinstance(state, dict):
            raise TypeError("state must be a dictionary.")

        required_fields = (
            "current_learning_rate",
            "best_value",
            "num_bad_epochs",
            "num_reductions",
            "last_reduction_step",
            "last_reduction_epoch",
            "history",
        )
        missing_fields = [field for field in required_fields if field not in state]
        if missing_fields:
            raise KeyError(
                "Scheduler state is missing required fields: "
                + ", ".join(missing_fields)
            )

        history = state["history"]
        if not isinstance(history, list):
            raise ValueError("Scheduler history must be a list.")
        copied_history: list[dict] = []
        for record in history:
            if not isinstance(record, dict):
                raise ValueError("Each scheduler history entry must be a dictionary.")
            copied_history.append(dict(record))

        restored_state = SchedulerState(
            current_learning_rate=float(state["current_learning_rate"]),
            best_value=(
                None
                if state["best_value"] is None
                else float(state["best_value"])
            ),
            num_bad_epochs=int(state["num_bad_epochs"]),
            num_reductions=int(state["num_reductions"]),
            last_reduction_step=(
                None
                if state["last_reduction_step"] is None
                else int(state["last_reduction_step"])
            ),
            last_reduction_epoch=(
                None
                if state["last_reduction_epoch"] is None
                else int(state["last_reduction_epoch"])
            ),
            history=copied_history,
        )

        self.state = restored_state
        self._set_optimizer_learning_rate(restored_state.current_learning_rate)

    def _set_optimizer_learning_rate(self, learning_rate: float) -> None:
        """Set the learning rate on either supported optimizer interface."""
        if isinstance(self.optimizer, SGDWithMomentum):
            self.optimizer.set_learning_rate(learning_rate)
        else:
            if not math.isfinite(learning_rate) or learning_rate <= 0.0:
                raise ValueError("learning_rate must be positive and finite.")
            self.optimizer.learning_rate = learning_rate

    def _record_history(
        self,
        old_learning_rate: float,
        new_learning_rate: float,
        metric_value: float,
        epoch: Optional[int],
        global_step: Optional[int],
    ) -> None:
        """Append a learning-rate reduction record."""
        self.state.history.append(
            {
                "old_learning_rate": old_learning_rate,
                "new_learning_rate": new_learning_rate,
                "metric": self.config.monitor,
                "metric_value": metric_value,
                "best_value": self.state.best_value,
                "epoch": epoch,
                "global_step": global_step,
                "num_bad_epochs": self.state.num_bad_epochs,
            }
        )

    def step(
        self,
        metrics: Dict[str, float],
        epoch: Optional[int] = None,
        global_step: Optional[int] = None,
    ) -> bool:
        """Observe a validation metric and reduce the learning rate if needed.

        The monitored metric is interpreted as a lower-is-better metric. The
        first observation establishes the baseline and never causes a
        reduction. A later value is an improvement exactly when it is
        strictly less than ``best_value - min_delta``.

        Args:
            metrics: Validation metrics. Must contain ``config.monitor``.
            epoch: Optional epoch identifier associated with the observation.
            global_step: Optional global step associated with the observation.

        Returns:
            ``True`` if a learning-rate reduction occurred, otherwise ``False``.

        Raises:
            TypeError: If ``metrics`` is not a dictionary.
            KeyError: If the monitored metric is absent.
            ValueError: If the monitored metric is not finite.
        """
        if not isinstance(metrics, dict):
            raise TypeError("metrics must be a dictionary.")
        if self.config.monitor not in metrics:
            raise KeyError(
                f"Validation metrics do not contain monitored key "
                f"'{self.config.monitor}'."
            )

        metric_value = float(metrics[self.config.monitor])
        if not math.isfinite(metric_value):
            raise ValueError(
                f"Monitored metric '{self.config.monitor}' must be finite."
            )

        if self.state.best_value is None:
            self.state.best_value = metric_value
            self.state.num_bad_epochs = 0
            return False

        if metric_value < self.state.best_value - self.config.min_delta:
            self.state.best_value = metric_value
            self.state.num_bad_epochs = 0
            return False

        self.state.num_bad_epochs += 1

        if (
            self.state.num_bad_epochs >= self.config.patience
            and self.state.num_reductions < self.config.max_reductions
        ):
            old_learning_rate = self.state.current_learning_rate
            new_learning_rate = old_learning_rate * self.config.factor
            self._set_optimizer_learning_rate(new_learning_rate)
            self.state.current_learning_rate = new_learning_rate
            self.state.num_reductions += 1
            self.state.last_reduction_step = global_step
            self.state.last_reduction_epoch = epoch
            self._record_history(
                old_learning_rate=old_learning_rate,
                new_learning_rate=new_learning_rate,
                metric_value=metric_value,
                epoch=epoch,
                global_step=global_step,
            )
            self.state.num_bad_epochs = 0
            return True

        return False

    def get_last_lr(self) -> float:
        """Return the current learning rate."""
        return self.state.current_learning_rate

    def get_lr_history(self) -> list[dict]:
        """Return a copy of the learning-rate reduction history."""
        return [dict(record) for record in self.state.history]