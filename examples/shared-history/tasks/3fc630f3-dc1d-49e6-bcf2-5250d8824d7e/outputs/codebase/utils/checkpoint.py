## utils/checkpoint.py
"""Atomic checkpoint persistence and restoration utilities."""

from __future__ import annotations

import copy
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from utils.seed import capture_rng_state, restore_rng_state


__all__ = [
    "AtomicFileWriter",
    "CheckpointManager",
    "checkpoint_metadata",
    "extract_rng_state",
    "load_checkpoint",
    "save_checkpoint",
]


_FORMAT_VERSION = 1
_LATEST_FILENAME = "checkpoint_latest.pt"
_BEST_FILENAME = "checkpoint_best.pt"


def _clone_to_cpu(value: Any) -> Any:
    """Recursively move tensors in a nested state dictionary to CPU.

    The returned object is detached from the live model or optimizer so later
    training updates cannot mutate an already-created checkpoint.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu").clone()
    if isinstance(value, Mapping):
        return {key: _clone_to_cpu(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_clone_to_cpu(child) for child in value]
    if isinstance(value, tuple):
        return tuple(_clone_to_cpu(child) for child in value)
    return copy.deepcopy(value)


def _atomic_torch_save(payload: Mapping[str, Any], destination: Path) -> Path:
    """Serialize a mapping to ``destination`` using an atomic replacement."""
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            torch.save(dict(payload), temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    try:
        directory_fd = os.open(destination.parent, os.O_RDONLY)
    except OSError:
        return destination
    try:
        os.fsync(directory_fd)
    except OSError:
        pass
    finally:
        os.close(directory_fd)
    return destination


def _safe_checkpoint_filename(filename: str) -> str:
    """Validate a checkpoint filename before placing it in an output directory."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Checkpoint filename must be a non-empty string.")
    candidate = Path(filename)
    if candidate.is_absolute() or candidate.name != filename:
        raise ValueError(
            "Checkpoint filename must be a plain filename without path components."
        )
    if filename in {".", ".."}:
        raise ValueError("Checkpoint filename must name a file.")
    return filename


class CheckpointManager:
    """Save and restore complete training checkpoints."""

    def __init__(
        self,
        output_dir: str | Path,
        config: Optional[Mapping[str, Any]] = None,
        save_optimizer: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = copy.deepcopy(dict(config)) if config is not None else {}
        self.save_optimizer = bool(save_optimizer)

    def build_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        epoch: int = 0,
        iteration: int = 0,
        learning_rate: Optional[float] = None,
        best_validation_error: Optional[float] = None,
        best_validation_step: Optional[int] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Build a complete, CPU-resident checkpoint dictionary."""
        if learning_rate is None and optimizer is not None:
            group_lrs = [
                group.get("lr")
                for group in optimizer.param_groups
                if group.get("lr") is not None
            ]
            if group_lrs:
                learning_rate = float(group_lrs[0])

        checkpoint: dict[str, Any] = {
            "format_version": _FORMAT_VERSION,
            "model_state_dict": _clone_to_cpu(model.state_dict()),
            "epoch": int(epoch),
            "iteration": int(iteration),
            "learning_rate": (
                float(learning_rate) if learning_rate is not None else None
            ),
            "best_validation_error": (
                float(best_validation_error)
                if best_validation_error is not None
                else None
            ),
            "best_validation_step": (
                int(best_validation_step)
                if best_validation_step is not None
                else None
            ),
            "rng_state": copy.deepcopy(capture_rng_state()),
            "config": copy.deepcopy(self.config),
            "extra": copy.deepcopy(dict(extra)) if extra is not None else {},
        }

        if self.save_optimizer and optimizer is not None:
            checkpoint["optimizer_state_dict"] = _clone_to_cpu(
                optimizer.state_dict()
            )
        if scheduler is not None:
            scheduler_state = getattr(scheduler, "state_dict", None)
            if callable(scheduler_state):
                checkpoint["scheduler_state_dict"] = copy.deepcopy(scheduler_state())

        return checkpoint

    def save(
        self,
        checkpoint: Mapping[str, Any],
        filename: str = _LATEST_FILENAME,
        is_best: bool = False,
    ) -> Path:
        """Atomically save a checkpoint and optionally its best-model copy."""
        filename = _safe_checkpoint_filename(filename)
        destination = self.output_dir / filename
        _atomic_torch_save(checkpoint, destination)

        if is_best:
            best_destination = self.output_dir / _BEST_FILENAME
            _atomic_torch_save(checkpoint, best_destination)
        return destination

    def save_state(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        epoch: int = 0,
        iteration: int = 0,
        learning_rate: Optional[float] = None,
        best_validation_error: Optional[float] = None,
        best_validation_step: Optional[int] = None,
        extra: Optional[Mapping[str, Any]] = None,
        filename: str = _LATEST_FILENAME,
        is_best: bool = False,
    ) -> Path:
        """Build and atomically save a checkpoint in one operation."""
        checkpoint = self.build_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            iteration=iteration,
            learning_rate=learning_rate,
            best_validation_error=best_validation_error,
            best_validation_step=best_validation_step,
            extra=extra,
        )
        return self.save(checkpoint, filename=filename, is_best=is_best)

    def load(
        self,
        path: str | Path,
        map_location: str | torch.device = "cpu",
        load_optimizer: bool = True,
        load_scheduler: bool = True,
    ) -> dict[str, Any]:
        """Load and minimally validate a checkpoint without discarding fields."""
        checkpoint = load_checkpoint(path, map_location=map_location)
        if load_optimizer:
            checkpoint = dict(checkpoint)
        if not load_scheduler:
            checkpoint = dict(checkpoint)
            checkpoint.pop("scheduler_state_dict", None)
        return checkpoint

    def restore_model(
        self,
        model: torch.nn.Module,
        checkpoint: Mapping[str, Any],
        strict: bool = True,
    ) -> None:
        """Restore model weights while preserving the model's Conv1 order.

        ``load_state_dict`` matches checkpoint keys to the parameters already
        present in the model.  No kernel reordering is performed, so Conv1
        kernels 0--47 and 48--95 retain their original model assignment.
        """
        if "model_state_dict" not in checkpoint:
            raise KeyError("Checkpoint does not contain 'model_state_dict'.")
        model.load_state_dict(checkpoint["model_state_dict"], strict=strict)

    def restore_optimizer(
        self,
        optimizer: torch.optim.Optimizer,
        checkpoint: Mapping[str, Any],
    ) -> None:
        """Restore optimizer parameters and momentum buffers."""
        if "optimizer_state_dict" not in checkpoint:
            raise KeyError(
                "Checkpoint does not contain 'optimizer_state_dict'; "
                "optimizer restoration was explicitly requested."
            )
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    def restore_scheduler(
        self,
        scheduler: Any,
        checkpoint: Mapping[str, Any],
    ) -> None:
        """Restore scheduler history while preserving the effective learning rate."""
        if "scheduler_state_dict" not in checkpoint:
            raise KeyError(
                "Checkpoint does not contain 'scheduler_state_dict'; "
                "scheduler restoration was explicitly requested."
            )

        optimizer = getattr(scheduler, "optimizer", None)
        saved_lrs: Optional[list[float]] = None
        if optimizer is not None:
            saved_lrs = [
                float(group["lr"])
                for group in optimizer.param_groups
                if "lr" in group
            ]

        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        if optimizer is not None and saved_lrs is not None:
            for group, learning_rate in zip(optimizer.param_groups, saved_lrs):
                group["lr"] = learning_rate

    def restore_rng_state(self, checkpoint: Mapping[str, Any]) -> None:
        """Restore all global random-generator states stored in a checkpoint."""
        rng_state = checkpoint.get("rng_state")
        if not isinstance(rng_state, Mapping):
            raise KeyError("Checkpoint does not contain a valid 'rng_state' mapping.")
        restore_rng_state(rng_state)

    def load_for_resume(
        self,
        path: str | Path,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Load a checkpoint and restore all resumable training components."""
        checkpoint = self.load(path, map_location=map_location)
        self.restore_model(model, checkpoint, strict=True)
        if optimizer is not None:
            self.restore_optimizer(optimizer, checkpoint)
        if scheduler is not None:
            self.restore_scheduler(scheduler, checkpoint)
        self.restore_rng_state(checkpoint)
        return checkpoint

    def metadata(self, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
        """Return compact checkpoint metadata without tensor state dictionaries."""
        return checkpoint_metadata(checkpoint)


class AtomicFileWriter:
    """Atomically write arbitrary binary or text payloads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write_bytes(self, payload: bytes) -> Path:
        """Write bytes to a temporary file and atomically replace the target."""
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes.")

        temporary_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                dir=self.path.parent,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, self.path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return self.path

    def write_text(self, payload: str, encoding: str = "utf-8") -> Path:
        """Encode and atomically write a text payload."""
        if not isinstance(payload, str):
            raise TypeError("payload must be str.")
        try:
            encoded = payload.encode(encoding)
        except LookupError as exc:
            raise ValueError(f"Unsupported text encoding: {encoding!r}") from exc
        return self.write_bytes(encoded)


def save_checkpoint(
    checkpoint: Mapping[str, Any],
    path: str | Path,
) -> Path:
    """Atomically save a checkpoint dictionary to an explicit path."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint must be a mapping.")
    return _atomic_torch_save(checkpoint, Path(path))


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint and validate its required structural fields."""
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:  # Compatibility with older PyTorch releases.
        checkpoint = torch.load(checkpoint_path, map_location=map_location)

    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint payload must be a mapping.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing required key 'model_state_dict'.")
    if "format_version" not in checkpoint:
        raise ValueError("Checkpoint is missing required key 'format_version'.")
    return dict(checkpoint)


def extract_rng_state(
    checkpoint: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    """Return a copy of the checkpoint's RNG state, if present."""
    rng_state = checkpoint.get("rng_state")
    if rng_state is None:
        return None
    if not isinstance(rng_state, Mapping):
        raise ValueError("Checkpoint 'rng_state' must be a mapping.")
    return copy.deepcopy(dict(rng_state))


def checkpoint_metadata(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """Return compact metadata without model, optimizer, or scheduler states."""
    return {
        "epoch": checkpoint.get("epoch"),
        "iteration": checkpoint.get("iteration"),
        "learning_rate": checkpoint.get("learning_rate"),
        "best_validation_error": checkpoint.get("best_validation_error"),
        "best_validation_step": checkpoint.get("best_validation_step"),
        "format_version": checkpoint.get("format_version"),
        "config": copy.deepcopy(checkpoint.get("config", {})),
        "extra": copy.deepcopy(checkpoint.get("extra", {})),
    }