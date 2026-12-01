## training/trainer.py
"""Training and validation loops for the paper-faithful CNN procedure."""

from __future__ import annotations

import contextlib
import math
import os
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from model.factory import build_model
from training.objective import classification_loss
from training.optimizer import MomentumSGD, build_optimizer
from training.scheduler import SchedulerDecision, ValidationPlateauScheduler
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.logging import get_logger


try:
    from utils.logging import log_metrics as _log_metrics
except ImportError:  # Compatibility with older logging implementations.
    _log_metrics = None


__all__ = [
    "EpochMetrics",
    "Trainer",
    "topk_errors_from_logits",
    "train_model",
]


@dataclass(frozen=True)
class EpochMetrics:
    """Sample-weighted metrics collected during one training epoch."""

    epoch: int
    iteration: int
    loss: float
    top1_error: float
    top5_error: float
    learning_rate: float
    duration_seconds: float
    samples: int


def _get_value(config: Any, *names: str, default: Any = None) -> Any:
    """Read the first present value from a mapping or attribute-style object."""
    for name in names:
        if isinstance(config, Mapping):
            if name in config:
                return config[name]
        elif hasattr(config, name):
            return getattr(config, name)
    return default


def _get_section(config: Any, *names: str) -> Mapping[str, Any]:
    """Return the first mapping-valued configuration section."""
    for name in names:
        value = _get_value(config, name)
        if isinstance(value, Mapping):
            return value
    return {}


def _extract_logits(output: Any) -> torch.Tensor:
    """Extract logits from the repository's standard model-output mapping."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, Mapping):
        try:
            logits = output["logits"]
        except KeyError as exc:
            raise KeyError("Model output is missing the 'logits' entry.") from exc
        if not isinstance(logits, torch.Tensor):
            raise TypeError("Model output 'logits' must be a torch.Tensor.")
        return logits
    raise TypeError(
        "Model output must be a logits tensor or a mapping containing 'logits'."
    )


def _model_parameters(model: torch.nn.Module) -> Iterable[torch.nn.Parameter]:
    """Yield trainable parameters from an unwrapped or DDP model."""
    module = model.module if isinstance(model, DistributedDataParallel) else model
    return (parameter for parameter in module.parameters() if parameter.requires_grad)


def _model_weight_norm(model: torch.nn.Module) -> float:
    """Return the global L2 norm of model weights."""
    squared_norm = 0.0
    for parameter in _model_parameters(model):
        squared_norm += float(torch.sum(parameter.detach().float() ** 2).item())
    return math.sqrt(squared_norm)


def _logger_info(logger: Any, message: str, *args: Any) -> None:
    """Emit an informational message through either supported logger type."""
    info = getattr(logger, "info", None)
    if not callable(info):
        raise TypeError("logger must provide an 'info' method.")
    info(message, *args)


def _logger_metric(logger: Any, name: str, value: Any) -> None:
    """Record a metric when the logger supports structured metrics."""
    metric = getattr(logger, "metric", None)
    if callable(metric):
        metric(name, value)


def _log_metric_records(
    logger: Any,
    records: Iterable[Mapping[str, Any]],
) -> None:
    """Log metric records using the repository adapter when available."""
    materialized = [dict(record) for record in records]
    if _log_metrics is not None:
        _log_metrics(logger, materialized)
        return

    for record in materialized:
        name = str(record.get("name", "metric"))
        value = record.get("value")
        epoch = record.get("epoch")
        step = record.get("step")
        _logger_info(
            logger,
            "metric | name=%s | value=%s | epoch=%s | step=%s",
            name,
            value,
            epoch,
            step,
        )
        _logger_metric(logger, name, value)


def topk_errors_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: Tuple[int, ...] = (1, 5),
) -> Dict[int, torch.Tensor]:
    """Return per-example correctness tensors for the requested top-k ranks.

    Softmax is not applied because it is strictly monotonic and therefore
    preserves the ordering of logits. A requested ``k`` larger than the number
    of classes is interpreted as selecting all available classes.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor.")
    if not isinstance(targets, torch.Tensor):
        raise TypeError("targets must be a torch.Tensor.")
    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch_size, num_classes].")
    if targets.ndim != 1:
        raise ValueError("targets must have shape [batch_size].")
    if logits.shape[0] != targets.shape[0]:
        raise ValueError("logits and targets must have the same batch size.")
    if targets.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError("targets must have an integer dtype.")
    if not topk:
        raise ValueError("topk must contain at least one requested rank.")

    num_classes = logits.shape[1]
    results: Dict[int, torch.Tensor] = {}
    for requested_k in topk:
        k = int(requested_k)
        if k <= 0:
            raise ValueError("Every requested top-k rank must be positive.")
        effective_k = min(k, num_classes)
        predictions = logits.topk(effective_k, dim=1, largest=True, sorted=True).indices
        correct = predictions.eq(targets.to(device=predictions.device).unsqueeze(1))
        results[k] = correct.any(dim=1).to(dtype=torch.float32)
    return results


class Trainer:
    """Implement CNN training, validation, scheduling, and checkpointing."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        optimizer: MomentumSGD,
        scheduler: ValidationPlateauScheduler,
        config: Any,
        output_dir: Optional[Path] = None,
        distributed: bool = False,
        logger: Optional[Any] = None,
    ) -> None:
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model must be a torch.nn.Module.")
        if not isinstance(train_loader, DataLoader):
            raise TypeError("train_loader must be a torch DataLoader.")
        if not isinstance(validation_loader, DataLoader):
            raise TypeError("validation_loader must be a torch DataLoader.")
        if not isinstance(optimizer, MomentumSGD):
            raise TypeError("optimizer must be a MomentumSGD instance.")
        if not isinstance(scheduler, ValidationPlateauScheduler):
            raise TypeError(
                "scheduler must be a ValidationPlateauScheduler instance."
            )
        if config is None:
            raise ValueError("config must be provided.")

        self.model = model
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.output_dir = (
            Path(output_dir).expanduser().resolve()
            if output_dir is not None
            else Path.cwd().resolve()
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.distributed = bool(distributed)
        self.logger = logger if logger is not None else get_logger("training.trainer")

        self.device = self._resolve_device()
        self.current_epoch = 0
        self.global_iteration = 0
        self.best_validation_top1_error = math.inf
        self.training_duration = 0.0
        self._best_checkpoint_path: Optional[Path] = None
        self._final_checkpoint_path: Optional[Path] = None

        self._log_interval = self._required_positive_integer(
            config,
            ("training.logging_interval", "logging_interval", "logging.log_interval"),
            "training/logging interval",
        )
        self._checkpoint_interval = self._required_positive_integer(
            config,
            (
                "training.checkpoint_interval",
                "checkpoint_interval",
                "checkpointing.interval",
                "checkpoints.interval",
            ),
            "training/checkpoint interval",
        )

        if self.distributed and dist.is_available() and dist.is_initialized():
            if not isinstance(model, DistributedDataParallel):
                self.model = DistributedDataParallel(
                    model,
                    device_ids=[self.device.index] if self.device.type == "cuda" else None,
                    output_device=self.device.index if self.device.type == "cuda" else None,
                )
        self.model.to(self.device)

    def _resolve_device(self) -> torch.device:
        """Resolve the local device from configuration and distributed state."""
        configured = _get_value(
            self.config,
            "device",
            "training.device",
            default=None,
        )
        if configured is not None:
            device = torch.device(str(configured))
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            return device

        if self.distributed and dist.is_available() and dist.is_initialized():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
                return torch.device("cuda", local_rank)
            return torch.device("cpu")

        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    @staticmethod
    def _required_positive_integer(
        config: Any,
        paths: Tuple[str, ...],
        description: str,
    ) -> int:
        """Read a positive cadence setting from the resolved configuration."""
        value: Any = None
        for path in paths:
            current: Any = config
            for component in path.split("."):
                current = _get_value(current, component)
                if current is None:
                    break
            if current is not None:
                value = current
                break
        if value is None:
            raise ValueError(
                f"The resolved configuration must provide {description} "
                f"through one of: {', '.join(paths)}."
            )
        interval = int(value)
        if interval <= 0:
            raise ValueError(f"{description.capitalize()} must be positive.")
        return interval

    def _checkpoint_path(self, kind: str) -> Path:
        """Resolve an explicit or default checkpoint path."""
        checkpoint_config = _get_section(
            self.config, "checkpoints", "checkpoint", "training.checkpoints"
        )
        configured = _get_value(checkpoint_config, f"{kind}_path")
        if configured is not None:
            path = Path(str(configured)).expanduser()
            if not path.is_absolute():
                path = self.output_dir / path
            return path.resolve()

        checkpoint_directory = _get_value(checkpoint_config, "directory")
        directory = (
            Path(str(checkpoint_directory)).expanduser()
            if checkpoint_directory is not None
            else self.output_dir
        )
        if not directory.is_absolute():
            directory = self.output_dir / directory
        filename = {
            "best": "checkpoint_best.pt",
            "latest": "checkpoint_latest.pt",
            "final": "checkpoint_final.pt",
        }[kind]
        return (directory / filename).resolve()

    def _unwrap_model(self) -> torch.nn.Module:
        """Return the underlying model without a DDP wrapper."""
        if isinstance(self.model, DistributedDataParallel):
            return self.model.module
        return self.model

    def _log_epoch_metrics(self, metrics: EpochMetrics) -> None:
        """Log the aggregate metrics for one completed training epoch."""
        _logger_info(
            self.logger,
            (
                "epoch=%d | iteration=%d | learning_rate=%.8g | "
                "loss=%.6f | top1_error=%.6f | top5_error=%.6f | "
                "duration_seconds=%.3f | samples=%d"
            ),
            metrics.epoch,
            metrics.iteration,
            metrics.learning_rate,
            metrics.loss,
            metrics.top1_error,
            metrics.top5_error,
            metrics.duration_seconds,
            metrics.samples,
        )
        records = [
            {
                "name": "training_loss",
                "value": metrics.loss,
                "epoch": metrics.epoch,
                "step": metrics.iteration,
            },
            {
                "name": "training_top1_error",
                "value": metrics.top1_error,
                "epoch": metrics.epoch,
                "step": metrics.iteration,
            },
            {
                "name": "training_top5_error",
                "value": metrics.top5_error,
                "epoch": metrics.epoch,
                "step": metrics.iteration,
            },
        ]
        _log_metric_records(self.logger, records)

    def train_epoch(self, epoch: int) -> EpochMetrics:
        """Run one training epoch using mean multinomial logistic loss."""
        self.model.train()
        epoch_start = time.monotonic()
        loss_sum = 0.0
        top1_correct_sum = 0.0
        top5_correct_sum = 0.0
        sample_count = 0
        recent_loss_sum = 0.0
        recent_sample_count = 0

        for batch_index, batch in enumerate(self.train_loader):
            if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                raise ValueError(
                    "Each training batch must contain images and integer targets."
                )

            batch_start = time.monotonic()
            images, targets = batch[0], batch[1]
            if images.ndim != 4:
                raise ValueError(
                    "Training images must have shape [batch_size, 3, height, width]."
                )
            if targets.ndim != 1:
                raise ValueError("Training targets must have shape [batch_size].")
            if images.shape[0] != targets.shape[0]:
                raise ValueError("Training images and targets must have equal length.")

            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            output = self.model(images)
            logits = _extract_logits(output)
            loss = classification_loss(logits, targets)
            loss.backward()
            self.optimizer.step()

            self.global_iteration += 1
            batch_size = int(targets.shape[0])
            correctness = topk_errors_from_logits(logits.detach(), targets)
            batch_top1_correct = float(correctness[1].sum().item())
            batch_top5_correct = float(correctness[5].sum().item())
            batch_loss = float(loss.detach().item())

            loss_sum += batch_loss * batch_size
            top1_correct_sum += batch_top1_correct
            top5_correct_sum += batch_top5_correct
            sample_count += batch_size
            recent_loss_sum += batch_loss * batch_size
            recent_sample_count += batch_size

            if self.global_iteration % self._log_interval == 0:
                step_duration = time.monotonic() - batch_start
                mean_loss = (
                    recent_loss_sum / recent_sample_count
                    if recent_sample_count > 0
                    else math.nan
                )
                gpu_memory = 0
                if self.device.type == "cuda":
                    gpu_memory = int(torch.cuda.memory_allocated(self.device))

                _logger_info(
                    self.logger,
                    (
                        "epoch=%d | iteration=%d | learning_rate=%.8g | "
                        "mean_loss=%.6f | top1_error=%.6f | top5_error=%.6f | "
                        "data_load_seconds=%.6f | step_seconds=%.6f | "
                        "momentum_norm=%.6f | weight_norm=%.6f | "
                        "gpu_memory_bytes=%d"
                    ),
                    epoch,
                    self.global_iteration,
                    self.optimizer.get_learning_rate(),
                    mean_loss,
                    1.0 - (batch_top1_correct / batch_size),
                    1.0 - (batch_top5_correct / batch_size),
                    0.0,
                    step_duration,
                    self.optimizer.velocity_norm(),
                    _model_weight_norm(self.model),
                    gpu_memory,
                )
                _log_metric_records(
                    self.logger,
                    [
                        {
                            "name": "batch_loss",
                            "value": mean_loss,
                            "epoch": epoch,
                            "step": self.global_iteration,
                        },
                        {
                            "name": "batch_top1_error",
                            "value": 1.0 - (batch_top1_correct / batch_size),
                            "epoch": epoch,
                            "step": self.global_iteration,
                        },
                        {
                            "name": "batch_top5_error",
                            "value": 1.0 - (batch_top5_correct / batch_size),
                            "epoch": epoch,
                            "step": self.global_iteration,
                        },
                    ],
                )
                recent_loss_sum = 0.0
                recent_sample_count = 0

        duration = time.monotonic() - epoch_start
        if sample_count == 0:
            raise ValueError("The training loader produced no samples.")

        metrics = EpochMetrics(
            epoch=int(epoch),
            iteration=self.global_iteration,
            loss=loss_sum / sample_count,
            top1_error=1.0 - (top1_correct_sum / sample_count),
            top5_error=1.0 - (top5_correct_sum / sample_count),
            learning_rate=self.optimizer.get_learning_rate(),
            duration_seconds=duration,
            samples=sample_count,
        )
        self._log_epoch_metrics(metrics)
        return metrics

    def validate(
        self,
        epoch: Optional[int] = None,
        loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """Evaluate mean loss and top-k errors over a complete data loader."""
        evaluation_loader = loader if loader is not None else self.validation_loader
        if not isinstance(evaluation_loader, DataLoader):
            raise TypeError("loader must be a torch DataLoader.")

        self.model.eval()
        loss_sum = 0.0
        top1_correct_sum = 0.0
        top5_correct_sum = 0.0
        sample_count = 0

        with torch.no_grad():
            for batch in evaluation_loader:
                if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                    raise ValueError(
                        "Each validation batch must contain images and targets."
                    )
                images, targets = batch[0], batch[1]
                images = images.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                output = self.model(images)
                logits = _extract_logits(output)
                loss = classification_loss(logits, targets)
                correctness = topk_errors_from_logits(logits, targets)
                batch_size = int(targets.shape[0])

                loss_sum += float(loss.item()) * batch_size
                top1_correct_sum += float(correctness[1].sum().item())
                top5_correct_sum += float(correctness[5].sum().item())
                sample_count += batch_size

        if sample_count == 0:
            raise ValueError("The validation loader produced no samples.")

        metrics: Dict[str, float] = {
            "validation_loss": loss_sum / sample_count,
            "validation_top1_error": 1.0 - (top1_correct_sum / sample_count),
            "validation_top5_error": 1.0 - (top5_correct_sum / sample_count),
            "samples": sample_count,
        }
        _logger_info(
            self.logger,
            (
                "validation | epoch=%s | loss=%.6f | top1_error=%.6f | "
                "top5_error=%.6f | samples=%d"
            ),
            "n/a" if epoch is None else epoch,
            metrics["validation_loss"],
            metrics["validation_top1_error"],
            metrics["validation_top5_error"],
            sample_count,
        )
        _log_metric_records(
            self.logger,
            [
                {
                    "name": name,
                    "value": value,
                    "epoch": epoch,
                    "step": self.global_iteration,
                }
                for name, value in metrics.items()
                if name != "samples"
            ],
        )
        return metrics

    def maybe_step_scheduler(
        self,
        validation_metrics: Mapping[str, float],
        epoch: int,
    ) -> Optional[SchedulerDecision]:
        """Advance the configured validation-plateau scheduler."""
        monitor = self.scheduler.monitor
        if monitor not in validation_metrics:
            raise KeyError(
                f"Validation metrics do not contain scheduler monitor {monitor!r}."
            )
        decision = self.scheduler.step(
            float(validation_metrics[monitor]),
            epoch=int(epoch),
            iteration=self.global_iteration,
        )
        if decision is None:
            return None

        _logger_info(
            self.logger,
            (
                "learning-rate reduction | epoch=%d | iteration=%d | metric=%s | "
                "value=%.8g | best=%.8g | previous_lr=%.8g | new_lr=%.8g | "
                "reason=%s"
            ),
            decision.epoch,
            decision.iteration,
            decision.metric_name,
            decision.metric_value,
            decision.best_metric_value,
            decision.previous_learning_rate,
            decision.new_learning_rate,
            decision.reason,
        )
        return decision

    def _checkpoint_payload(self) -> Dict[str, Any]:
        """Construct a complete, serializable training checkpoint."""
        try:
            from utils.seed import capture_rng_state

            rng_state = capture_rng_state()
        except ImportError:
            rng_state = {
                "python": None,
                "numpy": None,
                "torch": None,
                "torch_cuda": None,
            }

        scheduler_history = [asdict(item) for item in self.scheduler.history()]
        return {
            "format_version": 1,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scheduler_history": scheduler_history,
            "epoch": self.current_epoch,
            "iteration": self.global_iteration,
            "learning_rate": self.optimizer.get_learning_rate(),
            "best_validation_error": self.best_validation_top1_error,
            "best_validation_step": self.global_iteration,
            "rng_state": rng_state,
            "config": self.config,
            "extra": {
                "best_validation_top1_error": self.best_validation_top1_error,
                "scheduler_history": scheduler_history,
            },
        }

    def _save_checkpoint(self, kind: str) -> Path:
        """Atomically save a complete checkpoint at the configured path."""
        path = self._checkpoint_path(kind)
        save_checkpoint(self._checkpoint_payload(), path)
        _logger_info(self.logger, "checkpoint | kind=%s | path=%s", kind, path)
        return path

    def save_best_checkpoint(
        self,
        epoch: int,
        validation_metrics: Mapping[str, float],
    ) -> Optional[Path]:
        """Save the best checkpoint when top-1 validation error improves."""
        current_error = float(validation_metrics["validation_top1_error"])
        min_delta = float(self.scheduler.min_delta)
        improved = current_error < self.best_validation_top1_error - min_delta
        if not improved:
            return None

        self.best_validation_top1_error = current_error
        self.current_epoch = int(epoch) + 1
        path = self._save_checkpoint("best")
        self._best_checkpoint_path = path
        _logger_info(
            self.logger,
            (
                "best checkpoint | epoch=%d | validation_top1_error=%.8g | path=%s"
            ),
            epoch,
            current_error,
            path,
        )
        return path

    def train(self, max_epochs: Optional[int] = None) -> Dict[str, Any]:
        """Train for the configured epoch budget and return a run summary."""
        if max_epochs is None:
            training_config = _get_section(self.config, "training")
            max_epochs = _get_value(
                training_config,
                "epochs",
                "max_epochs",
                default=None,
            )
            if max_epochs is None:
                max_epochs = _get_value(self.config, "epochs", default=None)
        if max_epochs is None:
            raise ValueError(
                "The epoch budget must be supplied or configured as "
                "training.epochs."
            )
        epoch_budget = int(max_epochs)
        if epoch_budget < 0:
            raise ValueError("The epoch budget must be non-negative.")

        run_start = time.monotonic()
        epochs_completed = 0
        for epoch in range(self.current_epoch, epoch_budget):
            self.current_epoch = epoch
            self.train_epoch(epoch)
            validation_metrics = self.validate(epoch=epoch)
            self.save_best_checkpoint(epoch, validation_metrics)
            self.maybe_step_scheduler(validation_metrics, epoch)
            self.current_epoch = epoch + 1

            if (epoch + 1) % self._checkpoint_interval == 0:
                self._save_checkpoint("latest")

            epochs_completed += 1

        self.training_duration += time.monotonic() - run_start
        if epoch_budget > 0:
            self._final_checkpoint_path = self._save_checkpoint("final")
            self._save_checkpoint("latest")

        return {
            "epochs": epochs_completed,
            "iterations": self.global_iteration,
            "best_validation_top1_error": self.best_validation_top1_error,
            "final_learning_rate": self.optimizer.get_learning_rate(),
            "learning_rate_reduction_history": [
                asdict(decision) for decision in self.scheduler.history()
            ],
            "total_duration_seconds": self.training_duration,
            "best_checkpoint_path": (
                str(self._best_checkpoint_path)
                if self._best_checkpoint_path is not None
                else None
            ),
            "final_checkpoint_path": (
                str(self._final_checkpoint_path)
                if self._final_checkpoint_path is not None
                else None
            ),
        }

    def state_dict(self) -> Dict[str, Any]:
        """Return all state required to resume training."""
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": self.current_epoch,
            "iteration": self.global_iteration,
            "best_metric": self.best_validation_top1_error,
            "rng_state": self._checkpoint_payload()["rng_state"],
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        strict: bool = True,
    ) -> None:
        """Restore training state and synchronize scheduler and optimizer rates."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping.")
        required = ("model", "optimizer", "scheduler")
        missing = [key for key in required if key not in state]
        if missing:
            raise KeyError(
                f"Training state is missing required keys: {', '.join(missing)}"
            )

        self.model.load_state_dict(state["model"], strict=strict)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.current_epoch = int(state.get("epoch", 0))
        self.global_iteration = int(state.get("iteration", 0))
        self.best_validation_top1_error = float(
            state.get("best_metric", math.inf)
        )

        saved_lr = state.get("learning_rate")
        if saved_lr is not None:
            self.optimizer.set_learning_rate(float(saved_lr))

        rng_state = state.get("rng_state")
        if isinstance(rng_state, Mapping):
            try:
                from utils.seed import restore_rng_state

                restore_rng_state(rng_state)
            except ImportError:
                pass


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: Any,
    output_dir: Optional[Path] = None,
    distributed: bool = False,
) -> Dict[str, Any]:
    """Construct the paper training components and run the training loop."""
    optimizer = build_optimizer(model, config)
    scheduler = ValidationPlateauScheduler(optimizer, config)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        output_dir=output_dir,
        distributed=distributed,
    )
    return trainer.train()