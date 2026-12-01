## utils/seed.py
from __future__ import annotations

import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch


_UINT32 = 2**32
_WORKER_SEED_MULTIPLIER = 0x9E3779B1


def set_seed(
    seed: int = 0,
    deterministic: bool = False,
    benchmark: bool = False,
) -> int:
    """Seed all supported random-number generators.

    Args:
        seed: Non-negative seed value.
        deterministic: Whether to request deterministic PyTorch algorithms.
        benchmark: Whether to enable cuDNN benchmarking when deterministic
            execution is not requested.

    Returns:
        The validated seed.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be greater than or equal to zero")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % _UINT32)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = benchmark

    return seed


def seed_worker(worker_id: int) -> None:
    """Initialize a DataLoader worker using PyTorch's worker seed.

    PyTorch assigns each worker a distinct ``torch.initial_seed()``. Adding
    the worker identifier produces an independent reproducible stream for
    Python, NumPy, and PyTorch.

    Args:
        worker_id: Identifier of the DataLoader worker.
    """
    if not isinstance(worker_id, int):
        raise TypeError("worker_id must be an integer")

    seed = (torch.initial_seed() + worker_id) % _UINT32
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def worker_init_fn(
    worker_id: int,
    base_seed: Optional[int] = None,
) -> None:
    """Initialize a DataLoader worker with an optional explicit base seed.

    When ``base_seed`` is provided, the worker seed is mixed with the worker
    identifier using a fixed multiplier. This keeps augmentation streams
    reproducible when persistent workers are reused.

    Args:
        worker_id: Identifier of the DataLoader worker.
        base_seed: Optional experiment-level seed.

    Raises:
        ValueError: If ``base_seed`` is negative.
        TypeError: If either argument is not an integer.
    """
    if not isinstance(worker_id, int):
        raise TypeError("worker_id must be an integer")
    if base_seed is not None:
        if not isinstance(base_seed, int):
            raise TypeError("base_seed must be an integer or None")
        if base_seed < 0:
            raise ValueError("base_seed must be greater than or equal to zero")

    if base_seed is None:
        seed = (torch.initial_seed() + worker_id) % _UINT32
    else:
        seed = (base_seed + worker_id * _WORKER_SEED_MULTIPLIER) % _UINT32

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_generator(seed: Optional[int] = None) -> torch.Generator:
    """Create a CPU generator for DataLoader sampling.

    Args:
        seed: Optional non-negative seed. If omitted, the generator is left
            unseeded and uses PyTorch's non-deterministic default behavior.

    Returns:
        A CPU ``torch.Generator``.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    generator = torch.Generator(device="cpu")
    if seed is not None:
        if not isinstance(seed, int):
            raise TypeError("seed must be an integer or None")
        if seed < 0:
            raise ValueError("seed must be greater than or equal to zero")
        generator.manual_seed(seed)
    return generator


def seed_everything(
    seed: int = 0,
    deterministic: bool = False,
) -> int:
    """Seed all random-number generators used by the experiment.

    Args:
        seed: Non-negative seed value.
        deterministic: Whether to request deterministic PyTorch algorithms.

    Returns:
        The validated seed.
    """
    return set_seed(seed=seed, deterministic=deterministic)


def get_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy, CPU PyTorch, and CUDA RNG states.

    Returns:
        A serializable dictionary containing the captured RNG states.
    """
    state: Dict[str, Any] = {
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict[str, Any]) -> None:
    """Restore previously captured random-number-generator states.

    Args:
        state: A state dictionary produced by :func:`get_rng_state`.

    Raises:
        KeyError: If a required RNG state is missing.
        TypeError: If ``state`` is not a dictionary.
    """
    if not isinstance(state, dict):
        raise TypeError("state must be a dictionary")

    required_keys = ("random", "numpy", "torch")
    missing_keys = [key for key in required_keys if key not in state]
    if missing_keys:
        raise KeyError(
            "RNG state is missing required keys: " + ", ".join(missing_keys)
        )

    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])