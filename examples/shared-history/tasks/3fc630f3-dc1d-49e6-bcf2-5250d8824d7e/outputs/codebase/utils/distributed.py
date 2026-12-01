## utils/distributed.py
"""Utilities for initializing and interacting with distributed process groups."""

import os
import socket
from datetime import timedelta
from typing import Any, Mapping

import torch
import torch.distributed as dist


_SUPPORTED_BACKENDS = frozenset({"nccl", "gloo"})
_DEFAULT_TIMEOUT_SECONDS = 3600
_DEFAULT_MASTER_ADDRESS = "127.0.0.1"


class DistributedContext:
    """Encapsulates a distributed process group and rank/device information.

    The context deliberately does not initialize a process group during
    construction. Call :meth:`initialize` explicitly or use the context as a
    context manager.
    """

    def __init__(
        self,
        backend: str | None = None,
        init_method: str | None = None,
        timeout_seconds: int = 3600,
    ) -> None:
        if not isinstance(timeout_seconds, int) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive integer.")

        inferred_backend = "nccl" if torch.cuda.is_available() else "gloo"
        resolved_backend = backend.lower() if backend is not None else inferred_backend
        if resolved_backend not in _SUPPORTED_BACKENDS:
            supported = ", ".join(sorted(_SUPPORTED_BACKENDS))
            raise ValueError(
                f"Unsupported distributed backend {resolved_backend!r}; "
                f"supported backends are {supported}."
            )
        if resolved_backend == "nccl" and not torch.cuda.is_available():
            raise RuntimeError("The NCCL backend requires at least one CUDA device.")

        self.backend = resolved_backend
        self.init_method = init_method
        self.timeout = timedelta(seconds=timeout_seconds)
        self._initialized_by_context = False
        self._rank = 0
        self._world_size = 1
        self._local_rank = 0
        self._device = torch.device("cpu")

    def initialize(self) -> "DistributedContext":
        """Initialize the process group and select the rank-local device.

        If another component has already initialized PyTorch's default process
        group, this method reuses it and does not claim ownership of it.
        """
        if dist.is_available() and dist.is_initialized():
            self._read_active_process_group_state()
            self._set_selected_device()
            return self

        rank = _read_integer_environment_variable("RANK", default=0)
        local_rank = _read_integer_environment_variable("LOCAL_RANK", default=0)
        world_size = _read_integer_environment_variable("WORLD_SIZE", default=1)

        if world_size not in (1, 2):
            raise ValueError(
                "Distributed world size must be 1 or 2 for the paper's "
                f"two-GPU setup; received {world_size}."
            )
        if rank < 0 or rank >= world_size:
            raise ValueError(
                f"RANK must be in [0, WORLD_SIZE); received rank={rank}, "
                f"world_size={world_size}."
            )
        if local_rank < 0:
            raise ValueError(f"LOCAL_RANK must be nonnegative; received {local_rank}.")

        init_method = self.init_method
        if init_method is None:
            if os.environ.get("MASTER_ADDR") and os.environ.get("MASTER_PORT"):
                init_method = "env://"
            else:
                init_method = f"tcp://{_DEFAULT_MASTER_ADDRESS}:{_find_free_port()}"

        dist.init_process_group(
            backend=self.backend,
            init_method=init_method,
            rank=rank,
            world_size=world_size,
            timeout=self.timeout,
        )
        self._initialized_by_context = True
        self._read_active_process_group_state()
        self._set_selected_device()
        return self

    def _read_active_process_group_state(self) -> None:
        """Read rank metadata from the active process group."""
        self._rank = dist.get_rank()
        self._world_size = dist.get_world_size()
        self._local_rank = _read_integer_environment_variable(
            "LOCAL_RANK", default=0
        )

    def _set_selected_device(self) -> None:
        """Select and activate the CUDA device assigned to this process."""
        if not torch.cuda.is_available():
            self._device = torch.device("cpu")
            return

        device_count = torch.cuda.device_count()
        if device_count <= 0:
            self._device = torch.device("cpu")
            return

        self._local_rank %= device_count
        self._device = torch.device("cuda", self._local_rank)
        torch.cuda.set_device(self._device)

    def cleanup(self) -> None:
        """Destroy the process group if this context initialized it."""
        if (
            self._initialized_by_context
            and dist.is_available()
            and dist.is_initialized()
        ):
            try:
                dist.destroy_process_group()
            finally:
                self._initialized_by_context = False

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_initialized(self) -> bool:
        """Return whether a PyTorch process group is active."""
        return dist.is_available() and dist.is_initialized()

    def is_distributed(self) -> bool:
        """Return whether the active process group has multiple ranks."""
        return self.is_initialized() and self.get_world_size() > 1

    def get_rank(self) -> int:
        """Return the global rank, or zero outside a process group."""
        if not self.is_initialized():
            return 0
        return dist.get_rank()

    def get_world_size(self) -> int:
        """Return the active world size, or one outside a process group."""
        if not self.is_initialized():
            return 1
        return dist.get_world_size()

    def get_local_rank(self) -> int:
        """Return the node-local rank, or zero outside a process group."""
        if not self.is_initialized():
            return 0
        return self._local_rank

    def get_device(self) -> torch.device:
        """Return the device assigned to the current rank."""
        if not self.is_initialized():
            return torch.device("cpu")
        return self._device

    def set_device(self) -> torch.device:
        """Activate the rank-local CUDA device and return it."""
        if not torch.cuda.is_available():
            self._device = torch.device("cpu")
            return self._device

        device_count = torch.cuda.device_count()
        if device_count <= 0:
            self._device = torch.device("cpu")
            return self._device

        self._local_rank %= device_count
        self._device = torch.device("cuda", self._local_rank)
        torch.cuda.set_device(self._device)
        return self._device

    def barrier(self) -> None:
        """Synchronize all ranks when distributed."""
        if self.is_distributed():
            dist.barrier()

    def broadcast_object(self, obj: Any, src: int = 0) -> Any:
        """Broadcast a Python object from ``src`` to every rank."""
        if not self.is_distributed():
            return obj

        if src < 0 or src >= self.get_world_size():
            raise ValueError(
                f"Source rank must be in [0, {self.get_world_size()}); received {src}."
            )

        object_list = [obj]
        dist.broadcast_object_list(object_list, src=src)
        return object_list[0]

    def all_gather_object(self, obj: Any) -> list[Any]:
        """Gather one Python object from every rank in global-rank order."""
        if not self.is_distributed():
            return [obj]

        gathered: list[Any] = [None] * self.get_world_size()
        dist.all_gather_object(gathered, obj)
        return gathered

    def all_reduce_tensor(
        self, tensor: torch.Tensor, op: str = "sum"
    ) -> torch.Tensor:
        """Apply an all-reduce operation to a tensor.

        Supported operations are ``sum``, ``mean``, ``min``, and ``max``.
        The returned tensor is the reduced input tensor.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("tensor must be a torch.Tensor.")
        if op not in {"sum", "mean", "min", "max"}:
            raise ValueError(
                "op must be one of 'sum', 'mean', 'min', or 'max'; "
                f"received {op!r}."
            )
        if not self.is_distributed():
            return tensor

        reduction = {
            "sum": dist.ReduceOp.SUM,
            "mean": dist.ReduceOp.SUM,
            "min": dist.ReduceOp.MIN,
            "max": dist.ReduceOp.MAX,
        }[op]

        dist.all_reduce(tensor, op=reduction)
        if op == "mean":
            tensor.div_(self.get_world_size())
        return tensor

    def cleanup_on_exception(self) -> None:
        """Best-effort process-group cleanup for exceptional shutdown."""
        try:
            self.cleanup()
        except Exception:
            pass

    def __enter__(self) -> "DistributedContext":
        """Initialize and return this distributed context."""
        return self.initialize()

    def __exit__(exc_type, exc_value, traceback) -> None:
        """Clean up the process group when leaving the context."""
        self.cleanup()


def _read_integer_environment_variable(
    name: str, default: int
) -> int:
    """Read an integer environment variable with a strict validation error."""
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(
            f"Environment variable {name} must be an integer; received {value!r}."
        ) from error


def _find_free_port() -> int:
    """Return an available local TCP port for a locally initialized group."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((_DEFAULT_MASTER_ADDRESS, 0))
        return int(listener.getsockname()[1])


_ACTIVE_CONTEXT: DistributedContext | None = None


def _get_active_context() -> DistributedContext:
    """Return the active context, creating an uninitialized one if needed."""
    global _ACTIVE_CONTEXT
    if _ACTIVE_CONTEXT is None:
        _ACTIVE_CONTEXT = DistributedContext()
    return _ACTIVE_CONTEXT


def init_distributed(
    backend: str | None = None,
    init_method: str | None = None,
    timeout_seconds: int = 3600,
) -> DistributedContext:
    """Initialize and return a distributed context."""
    global _ACTIVE_CONTEXT
    context = DistributedContext(
        backend=backend,
        init_method=init_method,
        timeout_seconds=timeout_seconds,
    )
    context.initialize()
    _ACTIVE_CONTEXT = context
    return context


def is_distributed() -> bool:
    """Return whether multi-process training is active."""
    return _get_active_context().is_distributed()


def get_rank() -> int:
    """Return the current global rank."""
    return _get_active_context().get_rank()


def get_local_rank() -> int:
    """Return the current node-local rank."""
    return _get_active_context().get_local_rank()


def get_world_size() -> int:
    """Return the active world size."""
    return _get_active_context().get_world_size()


def get_device() -> torch.device:
    """Return the device assigned to the current rank."""
    return _get_active_context().get_device()


def barrier() -> None:
    """Synchronize all ranks."""
    _get_active_context().barrier()


def broadcast_object(obj: Any, src: int = 0) -> Any:
    """Broadcast a Python object from one rank."""
    return _get_active_context().broadcast_object(obj, src=src)


def all_gather_object(obj: Any) -> list[Any]:
    """Gather Python objects from all ranks."""
    return _get_active_context().all_gather_object(obj)


def all_reduce_tensor(tensor: torch.Tensor, op: str = "sum") -> torch.Tensor:
    """Reduce a tensor across all ranks."""
    return _get_active_context().all_reduce_tensor(tensor, op=op)


def cleanup_distributed() -> None:
    """Destroy the active process group if this module initialized it."""
    global _ACTIVE_CONTEXT
    if _ACTIVE_CONTEXT is not None:
        _ACTIVE_CONTEXT.cleanup()
        _ACTIVE_CONTEXT = None


def distributed_env_summary() -> dict[str, Any]:
    """Return non-sensitive information about the distributed environment."""
    context = _get_active_context()
    initialized = context.is_initialized()
    master_address = os.environ.get("MASTER_ADDR")
    master_port = os.environ.get("MASTER_PORT")

    return {
        "initialized": initialized,
        "backend": dist.get_backend() if initialized else context.backend,
        "rank": context.get_rank(),
        "local_rank": context.get_local_rank(),
        "world_size": context.get_world_size(),
        "master_address": master_address,
        "master_port": master_port,
        "local_cuda_device_count": torch.cuda.device_count(),
        "selected_device": str(context.get_device()),
    }