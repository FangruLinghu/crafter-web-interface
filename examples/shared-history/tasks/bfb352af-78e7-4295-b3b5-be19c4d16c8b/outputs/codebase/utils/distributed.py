## utils/distributed.py
from __future__ import annotations

import os
import socket
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler, RandomSampler, SequentialSampler
from torch.utils.data.sampler import Sampler


DEFAULT_BACKEND = "nccl"
DEFAULT_TIMEOUT = timedelta(minutes=60)

_REQUIRED_CHECKPOINT_KEYS = (
    "model",
    "optimizer",
    "epoch",
    "best_val_top1",
    "best_val_top5",
    "lr",
    "scheduler",
    "config",
    "seed",
    "rng_state",
)


class DistributedContext:
    """Coordinates for a single process in a distributed training job."""

    def __init__(
        self,
        enabled: bool = False,
        rank: int = 0,
        world_size: int = 1,
        local_rank: int = 0,
        backend: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        if rank < 0:
            raise ValueError("rank must be non-negative")
        if world_size <= 0:
            raise ValueError("world_size must be positive")
        if local_rank < 0:
            raise ValueError("local_rank must be non-negative")
        if rank >= world_size:
            raise ValueError("rank must be smaller than world_size")

        self.enabled = enabled
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.backend = backend

        if device is not None:
            self.device = torch.device(device)
        elif self.backend == "nccl" and torch.cuda.is_available():
            self.device = torch.device("cuda", local_rank)
        else:
            self.device = torch.device("cpu")

    def is_main_process(self) -> bool:
        """Return whether this process is the global rank-zero process."""
        return self.rank == 0

    def barrier(self) -> None:
        """Synchronize all processes when a process group is active."""
        if self.enabled and dist.is_available() and dist.is_initialized():
            dist.barrier()

    def cleanup(self) -> None:
        """Destroy the default process group and disable this context."""
        if self.enabled and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        self.enabled = False


def _environment_rank() -> int:
    try:
        return int(os.environ.get("RANK", "0"))
    except ValueError as exc:
        raise ValueError("RANK must be an integer") from exc


def _environment_world_size() -> int:
    try:
        return int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError as exc:
        raise ValueError("WORLD_SIZE must be an integer") from exc


def _environment_local_rank() -> int:
    try:
        return int(os.environ.get("LOCAL_RANK", "0"))
    except ValueError as exc:
        raise ValueError("LOCAL_RANK must be an integer") from exc


def init_distributed(
    backend: Optional[str] = None,
    timeout: timedelta = DEFAULT_TIMEOUT,
) -> DistributedContext:
    """Initialize the default distributed process group.

    If no distributed environment is present, this function returns a
    non-distributed context without creating a process group.
    """
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = _environment_local_rank()
        active_backend = str(dist.get_backend())
        return DistributedContext(
            enabled=world_size > 1,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            backend=active_backend,
        )

    rank = _environment_rank()
    world_size = _environment_world_size()
    local_rank = _environment_local_rank()

    if world_size == 1 and "WORLD_SIZE" not in os.environ:
        return DistributedContext(
            enabled=False,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            backend=backend or ("nccl" if torch.cuda.is_available() else "gloo"),
        )

    if world_size <= 0:
        raise ValueError("WORLD_SIZE must be positive")
    if rank < 0 or rank >= world_size:
        raise ValueError("RANK must satisfy 0 <= RANK < WORLD_SIZE")
    if local_rank < 0:
        raise ValueError("LOCAL_RANK must be non-negative")

    selected_backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
    if selected_backend == "nccl" and not torch.cuda.is_available():
        raise RuntimeError("The NCCL backend requires CUDA-capable devices")

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(local_rank)

    if selected_backend == "nccl" and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend=selected_backend,
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )

    return DistributedContext(
        enabled=True,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        backend=selected_backend,
    )


def cleanup_distributed(ctx: Optional[DistributedContext] = None) -> None:
    """Destroy the default process group, if one exists."""
    if ctx is not None:
        ctx.cleanup()
    elif dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_distributed() -> bool:
    """Return whether an active multi-process group is available."""
    return (
        dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() > 1
    )


def get_rank() -> int:
    """Return the rank in the default process group."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """Return the size of the default process group."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def is_main_process() -> bool:
    """Return whether the current process is rank zero."""
    return get_rank() == 0


def barrier() -> None:
    """Synchronize all processes in the default process group."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def build_sampler(
    dataset: Any,
    shuffle: bool = True,
    seed: int = 0,
    drop_last: bool = False,
) -> Sampler:
    """Construct a rank-aware sampler for the current process group."""
    if is_distributed():
        return DistributedSampler(
            dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
        return RandomSampler(dataset, generator=generator)
    return SequentialSampler(dataset)


def sampler_set_epoch(sampler: Optional[Sampler], epoch: int) -> None:
    """Set the epoch on samplers that support deterministic reshuffling."""
    if sampler is None:
        return
    set_epoch = getattr(sampler, "set_epoch", None)
    if callable(set_epoch):
        set_epoch(int(epoch))


def wrap_ddp(
    model: torch.nn.Module,
    ctx: DistributedContext,
    find_unused_parameters: bool = False,
    broadcast_buffers: bool = True,
) -> torch.nn.Module:
    """Move a model to its context device and wrap it in DDP when needed."""
    model.to(ctx.device)

    if ctx.world_size <= 1:
        return model

    if ctx.backend == "nccl" or ctx.device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this distributed context")
        device_ids: Optional[List[int]] = [ctx.local_rank]
        output_device: Optional[int] = ctx.local_rank
    else:
        device_ids = None
        output_device = None

    return DDP(
        model,
        device_ids=device_ids,
        output_device=output_device,
        find_unused_parameters=find_unused_parameters,
        broadcast_buffers=broadcast_buffers,
    )


def all_reduce_mean(
    tensor: torch.Tensor,
    ctx: Optional[DistributedContext] = None,
) -> torch.Tensor:
    """Reduce a tensor across processes and replace it with the mean."""
    if not is_distributed():
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor.div_(get_world_size())
    return tensor


def all_reduce_sum(
    tensor: torch.Tensor,
    ctx: Optional[DistributedContext] = None,
) -> torch.Tensor:
    """Reduce a tensor across processes and replace it with the sum."""
    if not is_distributed():
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def broadcast_object(
    obj: Any,
    src: int = 0,
    ctx: Optional[DistributedContext] = None,
) -> Any:
    """Broadcast a Python object from ``src`` to all distributed processes."""
    if not is_distributed():
        return obj
    object_list = [obj]
    dist.broadcast_object_list(object_list, src=src)
    return object_list[0]


def _validate_checkpoint_state(state: Dict[str, Any]) -> None:
    missing = [key for key in _REQUIRED_CHECKPOINT_KEYS if key not in state]
    if missing:
        raise ValueError(
            "Checkpoint is missing required fields: " + ", ".join(missing)
        )


def _atomic_torch_save(state: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def save_distributed_checkpoint(
    state: Dict[str, Any],
    path: str | Path,
    ctx: Optional[DistributedContext] = None,
    is_best: bool = False,
) -> Optional[str]:
    """Atomically save a checkpoint from rank zero and synchronize the group."""
    _validate_checkpoint_state(state)

    rank = ctx.rank if ctx is not None else get_rank()
    world_size = ctx.world_size if ctx is not None else get_world_size()
    destination = Path(path)

    if rank == 0:
        _atomic_torch_save(state, destination)
        if is_best:
            checkpoint_name = destination.name
            if checkpoint_name.startswith("epoch_"):
                checkpoint_name = checkpoint_name[len("epoch_") :]
            best_directory = destination.parent
            best_directory.mkdir(parents=True, exist_ok=True)
            if state["best_val_top1"] is not None:
                best_top1_path = best_directory / "best_top1.pt"
                _atomic_torch_save(state, best_top1_path)
            if state["best_val_top5"] is not None:
                best_top5_path = best_directory / "best_top5.pt"
                _atomic_torch_save(state, best_top5_path)

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()

    return str(destination) if rank == 0 else None


def _torch_load(
    path: str | Path,
    map_location: str | torch.device,
) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_distributed_checkpoint(
    path: str | Path,
    ctx: Optional[DistributedContext] = None,
    map_location: Optional[torch.device] = None,
    broadcast: bool = True,
) -> Dict[str, Any]:
    """Load a checkpoint, optionally broadcasting rank-zero's state.

    When broadcasting is enabled, only rank zero reads the checkpoint and
    distributes the resulting state to the other processes. Otherwise every
    process reads the checkpoint directly.
    """
    rank = ctx.rank if ctx is not None else get_rank()
    world_size = ctx.world_size if ctx is not None else get_world_size()
    destination = Path(path)
    location = map_location
    if location is None:
        location = ctx.device if ctx is not None else torch.device("cpu")

    if broadcast and is_distributed():
        if rank == 0:
            state = _torch_load(destination, location)
        else:
            state = None
        state = broadcast_object(state, src=0, ctx=ctx)
    else:
        state = _torch_load(destination, location)

    if not isinstance(state, dict):
        raise ValueError("Checkpoint must contain a dictionary state")

    rng_state = state.get("rng_state")
    if rng_state is not None:
        from utils.seed import set_rng_state

        set_rng_state(rng_state)

    return state


def find_latest_checkpoint(directory: str | Path) -> Optional[Path]:
    """Find the highest numbered epoch checkpoint, then fall back to last.pt."""
    checkpoint_directory = Path(directory)
    if not checkpoint_directory.is_dir():
        return None

    epoch_checkpoints: List[Tuple[int, Path]] = []
    for candidate in checkpoint_directory.glob("epoch_*.pt"):
        suffix = candidate.stem[len("epoch_") :]
        try:
            epoch = int(suffix)
        except ValueError:
            continue
        epoch_checkpoints.append((epoch, candidate))

    if epoch_checkpoints:
        return max(epoch_checkpoints, key=lambda item: item[0])[1]

    last_checkpoint = checkpoint_directory / "last.pt"
    if last_checkpoint.is_file():
        return last_checkpoint

    return None


def world_size_from_env() -> int:
    """Return WORLD_SIZE from the environment, defaulting to one."""
    return _environment_world_size()