## utils/seed.py
"""Utilities for reproducible random-number generation.

This module provides a single interface for seeding Python, NumPy, and
PyTorch, configuring deterministic cuDNN behavior, and capturing/restoring
random-generator states for checkpointed experiments.
"""

import os
import random
from typing import Any, Callable, Mapping

import numpy as np
import torch


_REQUIRED_STATE_KEYS = (
    "seed",
    "deterministic",
    "python_state",
    "numpy_state",
    "torch_cpu_state",
    "torch_cuda_state",
)


def _validate_seed(seed: int) -> int:
    """Validate and return a non-negative integer seed."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return seed


def _capture_rng_state(seed: int = 0, deterministic: bool = False) -> dict[str, Any]:
    """Capture independent copies of all supported RNG states."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_cpu_state = torch.get_rng_state().clone()
    torch_cuda_state = [
        state.clone() for state in torch.cuda.get_rng_state_all()
    ]

    return {
        "seed": _validate_seed(seed),
        "deterministic": bool(deterministic),
        "python_state": python_state,
        "numpy_state": numpy_state,
        "torch_cpu_state": torch_cpu_state,
        "torch_cuda_state": torch_cuda_state,
    }


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore RNG states and cuDNN settings from a captured snapshot."""
    missing = [key for key in _REQUIRED_STATE_KEYS if key not in state]
    if missing:
        raise KeyError(f"missing RNG state keys: {', '.join(missing)}")

    deterministic = bool(state["deterministic"])
    random.setstate(state["python_state"])
    np.random.set_state(state["numpy_state"])
    torch.set_rng_state(state["torch_cpu_state"].cpu())

    cuda_states = state["torch_cuda_state"]
    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "The checkpoint contains CUDA RNG states, but CUDA is not available"
            )
        if not isinstance(cuda_states, (list, tuple)):
            raise TypeError("torch_cuda_state must be a list of tensors")
        torch.cuda.set_rng_state_all(
            [state_tensor.cpu() for state_tensor in cuda_states]
        )

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


class SeedState:
    """Serializable snapshot of all random-generator states.

    The snapshot is captured during construction. Tensor states are cloned
    so subsequent random-number use cannot alter the saved snapshot.
    """

    def __init__(self, seed: int, deterministic: bool = False) -> None:
        self.seed = _validate_seed(seed)
        self.deterministic = bool(deterministic)
        self._state = _capture_rng_state(
            seed=self.seed,
            deterministic=self.deterministic,
        )

    def capture(self) -> dict[str, Any]:
        """Return an independent dictionary containing the captured states."""
        return {
            "seed": self.seed,
            "deterministic": self.deterministic,
            "python_state": self._state["python_state"],
            "numpy_state": self._state["numpy_state"],
            "torch_cpu_state": self._state["torch_cpu_state"].clone(),
            "torch_cuda_state": [
                state.clone() for state in self._state["torch_cuda_state"]
            ],
        }

    def restore(self, state: Mapping[str, Any]) -> None:
        """Restore Python, NumPy, CPU Torch, and CUDA Torch RNG states."""
        _restore_rng_state(state)


class SeedManager:
    """Centralized management of global and data-loader worker seeding."""

    def __init__(
        self,
        seed: int,
        deterministic: bool = False,
        dataloader_worker_seed: int | None = None,
    ) -> None:
        self.seed = _validate_seed(seed)
        self.deterministic = bool(deterministic)
        self.dataloader_worker_seed = (
            _validate_seed(dataloader_worker_seed)
            if dataloader_worker_seed is not None
            else None
        )

    def seed_everything(self, seed: int | None = None) -> int:
        """Seed all supported random generators and configure cuDNN."""
        applied_seed = self.seed if seed is None else _validate_seed(seed)

        random.seed(applied_seed)
        np.random.seed(applied_seed % (2**32))
        torch.manual_seed(applied_seed)

        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            for device_index in range(device_count):
                torch.cuda.set_device(device_index)
                torch.cuda.manual_seed(applied_seed)

        torch.backends.cudnn.deterministic = self.deterministic
        torch.backends.cudnn.benchmark = not self.deterministic
        return applied_seed

    def worker_init_fn(self, worker_id: int) -> None:
        """Seed one data-loader worker deterministically."""
        if isinstance(worker_id, bool) or not isinstance(worker_id, int):
            raise TypeError(
                f"worker_id must be an integer, got {type(worker_id).__name__}"
            )
        if worker_id < 0:
            raise ValueError(f"worker_id must be non-negative, got {worker_id}")

        base_seed = (
            self.seed
            if self.dataloader_worker_seed is None
            else self.dataloader_worker_seed
        )
        worker_seed = (base_seed + worker_id) % (2**63)

        random.seed(worker_seed)
        np.random.seed(worker_seed % (2**32))
        torch.manual_seed(worker_seed)

    def generator(self, device: str | torch.device | int = "cpu") -> torch.Generator:
        """Create a deterministic generator for the requested device."""
        if isinstance(device, int) and not isinstance(device, bool):
            if device == 0:
                resolved_device = torch.device("cpu")
            else:
                raise ValueError(
                    "Integer device identifiers are only supported for CPU device 0"
                )
        else:
            resolved_device = torch.device(device)

        generator = torch.Generator(device=resolved_device)
        generator.manual_seed(self.seed)
        return generator

    def capture_state(self) -> SeedState:
        """Capture the current global RNG states."""
        return SeedState(
            seed=self.seed,
            deterministic=self.deterministic,
        )

    def restore_state(self, state: SeedState | Mapping[str, Any]) -> None:
        """Restore all captured RNG states."""
        if isinstance(state, SeedState):
            state.restore(state.capture())
        else:
            _restore_rng_state(state)


def seed_everything(seed: int, deterministic: bool = False) -> int:
    """Seed Python, NumPy, PyTorch, and CUDA random generators."""
    manager = SeedManager(seed=seed, deterministic=deterministic)
    return manager.seed_everything()


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Return a deterministic data-loader worker initialization function."""
    validated_base_seed = _validate_seed(base_seed)

    def worker_init_fn(worker_id: int) -> None:
        """Seed a data-loader worker using a distinct deterministic seed."""
        if isinstance(worker_id, bool) or not isinstance(worker_id, int):
            raise TypeError(
                f"worker_id must be an integer, got {type(worker_id).__name__}"
            )
        if worker_id < 0:
            raise ValueError(f"worker_id must be non-negative, got {worker_id}")

        worker_seed = (validated_base_seed + worker_id) % (2**63)
        random.seed(worker_seed)
        np.random.seed(worker_seed % (2**32))
        torch.manual_seed(worker_seed)

    return worker_init_fn


def capture_rng_state() -> dict[str, Any]:
    """Return a checkpoint-safe dictionary of current RNG states."""
    deterministic = bool(torch.backends.cudnn.deterministic)
    return _capture_rng_state(seed=0, deterministic=deterministic)


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore an RNG-state dictionary produced by ``capture_rng_state``."""
    _restore_rng_state(state)


def make_torch_generator(
    seed: int,
    device: str | torch.device | int = "cpu",
) -> torch.Generator:
    """Create a deterministic PyTorch generator."""
    validated_seed = _validate_seed(seed)

    if isinstance(device, int) and not isinstance(device, bool):
        if device == 0:
            resolved_device = torch.device("cpu")
        else:
            raise ValueError(
                "Integer device identifiers are only supported for CPU device 0"
            )
    else:
        resolved_device = torch.device(device)

    generator = torch.Generator(device=resolved_device)
    generator.manual_seed(validated_seed)
    return generator