## utils/logging.py
from __future__ import annotations

import csv
import hashlib
import json
import logging
import logging.handlers
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch


LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOGGER_NAME = "alexnet"
METRIC_CSV_NAME = "metrics.csv"
METRIC_JSONL_NAME = "metrics.jsonl"
TRAIN_LOG_NAME = "train.log"

_ROTATING_FILE_MAX_BYTES = 10 * 1024 * 1024
_ROTATING_FILE_BACKUP_COUNT = 5
_CHECKPOINT_REQUIRED_KEYS = (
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


def _json_default(value: Any) -> Any:
    """Convert common scientific Python objects to JSON-compatible values."""
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable"
    )


def _json_safe(value: Any) -> Any:
    """Recursively convert values in a mapping to JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


class MetricHistoryWriter:
    """Append-only CSV and JSONL metric history writer."""

    def __init__(
        self,
        out_dir: str | Path,
        fieldnames: Sequence[str],
        filename: str = METRIC_CSV_NAME,
        jsonl_filename: str = METRIC_JSONL_NAME,
    ) -> None:
        if not fieldnames:
            raise ValueError("fieldnames must contain at least one field")
        if len(set(fieldnames)) != len(fieldnames):
            raise ValueError("fieldnames must not contain duplicates")

        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fieldnames = tuple(str(fieldname) for fieldname in fieldnames)
        self.csv_path = self.out_dir / filename
        self.jsonl_path = self.out_dir / jsonl_filename
        self._closed = False

        csv_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        self._csv_file = self.csv_path.open(
            "a", newline="", encoding="utf-8"
        )
        self._csv_writer = csv.DictWriter(
            self._csv_file,
            fieldnames=self.fieldnames,
            extrasaction="ignore",
        )
        if not csv_exists:
            self._csv_writer.writeheader()
            self._csv_file.flush()

        self._jsonl_file = self.jsonl_path.open("a", encoding="utf-8")

    def append(self, record: Dict[str, Any]) -> None:
        """Append one record to both metric history formats."""
        if self._closed:
            raise RuntimeError("Cannot append to a closed MetricHistoryWriter")
        if not isinstance(record, dict):
            raise TypeError("record must be a dictionary")

        csv_record = {
            fieldname: str(record.get(fieldname, ""))
            for fieldname in self.fieldnames
        }
        self._csv_writer.writerow(csv_record)
        self._csv_file.flush()

        json_record = _json_safe(dict(record))
        self._jsonl_file.write(
            json.dumps(json_record, sort_keys=True, default=_json_default)
            + "\n"
        )
        self._jsonl_file.flush()

    def read_all(self) -> List[Dict[str, Any]]:
        """Read the complete CSV history."""
        if not self.csv_path.exists():
            return []
        with self.csv_path.open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            return [dict(row) for row in reader]

    def close(self) -> None:
        """Flush and close both files. Safe to call more than once."""
        if self._closed:
            return
        try:
            self._csv_file.flush()
        finally:
            try:
                self._csv_file.close()
            finally:
                try:
                    self._jsonl_file.flush()
                finally:
                    self._jsonl_file.close()
                self._closed = True

    def __enter__(self) -> "MetricHistoryWriter":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        exc_traceback: Any,
    ) -> None:
        self.close()


class ExperimentLogger:
    """Rank-aware experiment logging, metrics, and checkpoint management."""

    def __init__(
        self,
        name: str,
        out_dir: str | Path,
        config: Optional[Any] = None,
        rank: int = 0,
        world_size: int = 1,
        metric_fields: Optional[Sequence[str]] = None,
    ) -> None:
        if rank < 0:
            raise ValueError("rank must be non-negative")
        if world_size <= 0:
            raise ValueError("world_size must be positive")
        if rank >= world_size:
            raise ValueError("rank must be smaller than world_size")

        self.name = name
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.out_dir / "checkpoints"
        self.prediction_dir = self.out_dir / "predictions"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.prediction_dir.mkdir(parents=True, exist_ok=True)

        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.is_main = rank == 0
        self._closed = False

        self.logger = setup_logging(
            name=name,
            rank=rank,
            world_size=world_size,
        )
        self._file_handler_paths: List[Path] = []

        if self.is_main:
            self._write_config(config)
            self._write_environment()

        fields = (
            tuple(metric_fields)
            if metric_fields is not None
            else ("timestamp", "epoch", "step", "loss", "top1", "top5")
        )
        if self.is_main:
            csv_filename = METRIC_CSV_NAME
            jsonl_filename = METRIC_JSONL_NAME
        else:
            csv_filename = f"metrics_rank_{rank}.csv"
            jsonl_filename = f"metrics_rank_{rank}.jsonl"

        self.metrics = MetricHistoryWriter(
            out_dir=self.out_dir,
            fieldnames=fields,
            filename=csv_filename,
            jsonl_filename=jsonl_filename,
        )

    def _write_config(self, config: Optional[Any]) -> None:
        if config is None:
            return
        try:
            from utils.config import save_config

            save_config(config, self.out_dir / "config.yaml")
        except (ImportError, AttributeError, TypeError, ValueError) as error:
            self.logger.warning("Could not write resolved config: %s", error)

    def _write_environment(self) -> None:
        environment = hardware_summary()
        environment.update(
            {
                "config_hash": self._config_hash(),
                "seed": self._config_value("seed"),
                "argv": list(sys.argv),
                "start_timestamp": datetime.now(timezone.utc).isoformat(),
                "host": {
                    "hostname": socket.gethostname(),
                    "platform": platform.platform(),
                },
            }
        )
        save_json(environment, self.out_dir / "environment.json")

    def _config_value(self, name: str, default: Any = None) -> Any:
        if self.config is None:
            return default
        if isinstance(self.config, dict):
            return self.config.get(name, default)
        return getattr(self.config, name, default)

    def _config_hash(self) -> Optional[str]:
        if self.config is None:
            return None
        try:
            from utils.config import config_hash

            return config_hash(self.config)
        except (ImportError, AttributeError, TypeError, ValueError):
            payload = repr(self.config).encode("utf-8")
            return hashlib.sha256(payload).hexdigest()

    def log(self, message: str, level: int = logging.INFO) -> None:
        """Log a message with the configured rank-aware logger."""
        if self._closed:
            raise RuntimeError("ExperimentLogger has been closed")
        self.logger.log(level, message)

    def info(self, message: str) -> None:
        self.log(message, logging.INFO)

    def warning(self, message: str) -> None:
        self.log(message, logging.WARNING)

    def error(self, message: str) -> None:
        self.log(message, logging.ERROR)

    def log_metrics(self, **record: Any) -> None:
        """Append a metric record, adding a timestamp when absent."""
        if "timestamp" not in record:
            record["timestamp"] = time.time()
        self.metrics.append(record)

    def save_checkpoint(
        self,
        state: Dict[str, Any],
        filename: str = "last.pt",
        is_best: bool = False,
    ) -> Optional[str]:
        """Atomically save a checkpoint on the main process."""
        if not self.is_main:
            return None
        if not isinstance(state, dict):
            raise TypeError("checkpoint state must be a dictionary")

        missing = [key for key in _CHECKPOINT_REQUIRED_KEYS if key not in state]
        if missing:
            raise ValueError(
                "Checkpoint is missing required keys: " + ", ".join(missing)
            )

        checkpoint_path = self.checkpoint_dir / filename
        self._atomic_torch_save(state, checkpoint_path)

        if is_best:
            best_top1 = state.get("best_val_top1")
            best_top5 = state.get("best_val_top5")
            if best_top1 is not None:
                self._atomic_torch_save(
                    state, self.checkpoint_dir / "best_top1.pt"
                )
            if best_top5 is not None:
                self._atomic_torch_save(
                    state, self.checkpoint_dir / "best_top5.pt"
                )

        return str(checkpoint_path)

    def _atomic_torch_save(self, state: Dict[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(path.name + ".tmp")
        try:
            torch.save(state, temporary_path)
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def load_checkpoint(
        self,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> Dict[str, Any]:
        """Load a checkpoint and restore saved random-number-generator state."""
        checkpoint_path = Path(path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint does not exist: {checkpoint_path}"
            )

        try:
            state = torch.load(
                checkpoint_path,
                map_location=map_location,
                weights_only=False,
            )
        except TypeError:
            state = torch.load(checkpoint_path, map_location=map_location)

        if not isinstance(state, dict):
            raise ValueError("Checkpoint contents must be a dictionary")

        rng_state = state.get("rng_state")
        if rng_state is not None:
            try:
                from utils.seed import set_rng_state

                set_rng_state(rng_state)
            except (ImportError, AttributeError, TypeError, ValueError) as error:
                self.logger.warning(
                    "Could not restore RNG state from checkpoint: %s", error
                )

        return state

    def latest_checkpoint(
        self,
        directory: Optional[str | Path] = None,
    ) -> Optional[Path]:
        """Return the highest-numbered epoch checkpoint, then ``last.pt``."""
        checkpoint_directory = (
            Path(directory) if directory is not None else self.checkpoint_dir
        )
        if not checkpoint_directory.is_dir():
            return None

        epoch_checkpoints: List[tuple[int, Path]] = []
        for path in checkpoint_directory.glob("epoch_*.pt"):
            suffix = path.stem.removeprefix("epoch_")
            try:
                epoch = int(suffix)
            except ValueError:
                continue
            epoch_checkpoints.append((epoch, path))

        if epoch_checkpoints:
            return max(epoch_checkpoints, key=lambda item: item[0])[1]

        last_checkpoint = checkpoint_directory / "last.pt"
        if last_checkpoint.is_file():
            return last_checkpoint
        return None

    def close(self) -> None:
        """Close metric files and remove file handlers."""
        if self._closed:
            return
        self.metrics.close()
        for handler in list(self.logger.handlers):
            if isinstance(
                handler, logging.handlers.RotatingFileHandler
            ):
                handler.close()
                self.logger.removeHandler(handler)
        self._closed = True

    def __enter__(self) -> "ExperimentLogger":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        exc_traceback: Any,
    ) -> None:
        self.close()


def setup_logging(
    name: str = LOGGER_NAME,
    level: int = logging.INFO,
    log_file: Optional[str | Path] = None,
    rank: int = 0,
    world_size: int = 1,
) -> logging.Logger:
    """Configure a named logger with console and optional rotating-file output."""
    if rank < 0:
        raise ValueError("rank must be non-negative")
    if world_size <= 0:
        raise ValueError("world_size must be positive")

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except (OSError, ValueError):
            pass

    rank_formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(rank_formatter)
    console_handler.setLevel(
        level if rank == 0 else max(level, logging.WARNING)
    )
    logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=_ROTATING_FILE_MAX_BYTES,
            backupCount=_ROTATING_FILE_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(rank_formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    """Return a logger without modifying its handlers."""
    return logging.getLogger(name)


def create_experiment_dir(
    base_dir: str | Path,
    experiment_name: str,
    run_id: Optional[str] = None,
    timestamp: bool = True,
) -> Path:
    """Create and return a run directory under ``base_dir/experiment_name``."""
    if not experiment_name:
        raise ValueError("experiment_name must not be empty")

    if run_id is None:
        timestamp_prefix = (
            datetime.now().strftime("%Y%m%d-%H%M%S") if timestamp else "run"
        )
        name_hash = hashlib.sha256(
            experiment_name.encode("utf-8")
        ).hexdigest()[:8]
        run_id = f"{timestamp_prefix}_{name_hash}"

    if not run_id:
        raise ValueError("run_id must not be empty")
    if Path(run_id).name != run_id:
        raise ValueError("run_id must be a single directory name")

    experiment_dir = Path(base_dir) / experiment_name / run_id
    experiment_dir.mkdir(parents=True, exist_ok=True)
    return experiment_dir


def save_json(obj: Any, path: str | Path) -> None:
    """Write an object as sorted, indented JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(
            obj,
            output_file,
            indent=2,
            sort_keys=True,
            default=_json_default,
        )
        output_file.write("\n")


def load_json(path: str | Path) -> Any:
    """Read a JSON document."""
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as input_file:
        return json.load(input_file)


def save_jsonl(obj: Any, path: str | Path) -> None:
    """Append one JSON-serializable object to a JSONL file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as output_file:
        output_file.write(
            json.dumps(obj, sort_keys=True, default=_json_default) + "\n"
        )


def load_jsonl(path: str | Path) -> List[Any]:
    """Read a JSONL file, skipping malformed records with a warning."""
    input_path = Path(path)
    records: List[Any] = []
    if not input_path.exists():
        return records

    with input_path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as error:
                get_logger().warning(
                    "Skipping malformed JSONL record at %s:%d: %s",
                    input_path,
                    line_number,
                    error,
                )
    return records


def save_metrics_csv(
    rows: Iterable[Dict[str, Any]],
    path: str | Path,
    fieldnames: Optional[Sequence[str]] = None,
) -> None:
    """Write an iterable of metric dictionaries to a CSV file."""
    materialized_rows = list(rows)
    if fieldnames is None:
        discovered: List[str] = []
        seen = set()
        for row in materialized_rows:
            for key in row:
                key_string = str(key)
                if key_string not in seen:
                    seen.add(key_string)
                    discovered.append(key_string)
        fieldnames = discovered
    else:
        fieldnames = [str(fieldname) for fieldname in fieldnames]

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        if not fieldnames:
            return
        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in materialized_rows:
            writer.writerow(
                {
                    fieldname: str(row.get(fieldname, ""))
                    for fieldname in fieldnames
                }
            )


def read_metrics_csv(path: str | Path) -> List[Dict[str, Any]]:
    """Read a metrics CSV into a list of dictionaries."""
    input_path = Path(path)
    with input_path.open("r", newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        return [dict(row) for row in reader]


def format_duration(seconds: float) -> str:
    """Format a nonnegative duration with day, hour, minute, and second units."""
    if seconds < 0:
        raise ValueError("seconds must be non-negative")

    total_seconds = int(seconds)
    days, remainder = divmod(total_seconds, 86_400)
    hours, remainder = divmod(remainder, 3_600)
    minutes, secs = divmod(remainder, 60)

    if days > 0:
        return f"{days}d {hours:02d}h {minutes:02d}m {secs:02d}s"
    if hours > 0:
        return f"{hours:02d}h {minutes:02d}m {secs:02d}s"
    return f"{minutes:02d}m {secs:02d}s"


def hardware_summary() -> Dict[str, Any]:
    """Return a serializable summary of the Python and PyTorch environment."""
    cuda_available = torch.cuda.is_available()
    gpus: List[Dict[str, Any]] = []

    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            capability = torch.cuda.get_device_capability(index)
            gpus.append(
                {
                    "name": properties.name,
                    "total_memory_mb": int(properties.total_memory / (1024**2)),
                    "capability": [int(capability[0]), int(capability[1])],
                }
            )

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "cudnn_version": (
            torch.backends.cudnn.version()
            if hasattr(torch.backends, "cudnn")
            else None
        ),
        "gpus": gpus,
        "cpu_count": os.cpu_count() or 0,
    }