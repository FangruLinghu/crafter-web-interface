## utils/logging.py
"""Console/file logging, deterministic metric output, and run metadata."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


__all__ = [
    "RunLogger",
    "setup_logger",
    "get_logger",
    "log_metrics",
    "write_json",
    "write_jsonl",
    "write_csv",
    "capture_run_metadata",
    "git_revision",
]


_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_RUN_LOGGER_REGISTRY: dict[str, str] = {}
_RUN_LOGGER_IDS: dict[str, int] = {}


class _UtcFormatter(logging.Formatter):
    """Format log timestamps in UTC regardless of the host time zone."""

    def formatTime(
        self,
        record: logging.LogRecord,
        datefmt: str | None = None,
    ) -> str:
        timestamp = time.gmtime(record.created)
        if datefmt is None:
            datefmt = _UTC_FORMAT
        return time.strftime(datefmt, timestamp)


def _utc_now() -> str:
    """Return the current UTC time in ISO-8601 form."""
    return time.strftime(_UTC_FORMAT, time.gmtime())


def _json_default(value: Any) -> Any:
    """Convert common scientific Python values to JSON-compatible objects."""
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, os.PathLike):
        return Path(value).as_posix()

    # NumPy is an optional runtime dependency for this utility. Importing it
    # lazily keeps basic logging usable in minimal environments.
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - NumPy is a project dependency.
        np = None  # type: ignore[assignment]

    if np is not None:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.datetime64):
            return str(value)

    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _atomic_text_write(path: Path, content: str) -> Path:
    """Atomically write UTF-8 text to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return path


def _write_json_text(data: Any, path: Path) -> Path:
    """Serialize and atomically write JSON data."""
    text = json.dumps(
        data,
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
        default=_json_default,
    )
    return _atomic_text_write(path, text + "\n")


def _config_hash(config: Mapping[str, Any]) -> str:
    """Compute the stable SHA-256 hash of a configuration mapping."""
    canonical = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RunLogger:
    """Console/file logger and structured artifact writer for one experiment."""

    def __init__(
        self,
        name: str,
        output_dir: str | Path | None = None,
        config: Mapping[str, Any] | None = None,
        level: int | str = logging.INFO,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Logger name must be a non-empty string.")
        if not isinstance(level, (int, str)):
            raise TypeError("Logging level must be an integer or level name.")

        self.name = name.strip()
        self.output_dir = Path(output_dir).expanduser().resolve() if output_dir else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.config = dict(config) if config is not None else None
        self._owned_handlers: list[logging.Handler] = []
        self._closed = False

        unique_id = _RUN_LOGGER_IDS.get(self.name, 0) + 1
        _RUN_LOGGER_IDS[self.name] = unique_id
        self.logger_name = f"{self.name}.run.{unique_id}"
        _RUN_LOGGER_REGISTRY[self.name] = self.logger_name

        self.logger = logging.getLogger(self.logger_name)
        self.logger.propagate = False
        self.logger.setLevel(level)

        # Remove handlers left behind by an earlier object with the same
        # logical name, as well as any handlers installed by this object.
        for handler in list(self.logger.handlers):
            self.logger.removeHandler(handler)
            handler.close()
        self._owned_handlers.clear()

        formatter = _UtcFormatter(
            fmt="%(asctime)sZ | %(levelname)s | %(name)s | %(message)s",
            datefmt=_UTC_FORMAT,
        )

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        self._owned_handlers.append(console_handler)

        if self.output_dir is not None:
            file_handler = logging.FileHandler(
                self.output_dir / "run.log", mode="a", encoding="utf-8"
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
            self._owned_handlers.append(file_handler)

    def info(self, message: str, *args: Any) -> None:
        """Log a message at INFO level."""
        self.logger.info(message, *args)

    def warning(self, message: str, *args: Any) -> None:
        """Log a message at WARNING level."""
        self.logger.warning(message, *args)

    def error(self, message: str, *args: Any) -> None:
        """Log a message at ERROR level."""
        self.logger.error(message, *args)

    def exception(self, message: str, *args: Any) -> None:
        """Log a message at ERROR level with the current exception traceback."""
        self.logger.exception(message, *args)

    def metric(
        self,
        name: str,
        value: Any,
        step: int | None = None,
        epoch: int | None = None,
        prefix: str = "",
    ) -> dict[str, Any]:
        """Create, log, and return one structured metric record."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Metric name must be a non-empty string.")

        record: dict[str, Any] = {
            "name": name.strip(),
            "value": value,
        }
        if step is not None:
            record["step"] = int(step)
        if epoch is not None:
            record["epoch"] = int(epoch)
        if prefix:
            record["prefix"] = str(prefix)

        fields = []
        if prefix:
            fields.append(f"prefix={prefix}")
        if epoch is not None:
            fields.append(f"epoch={record['epoch']}")
        if step is not None:
            fields.append(f"step={record['step']}")
        fields.append(f"name={record['name']}")
        fields.append(f"value={value}")
        self.info("metric | %s", " | ".join(fields))
        return record

    def write_json(self, data: Any, path: str | Path) -> Path:
        """Atomically write deterministic, indented JSON."""
        destination = Path(path).expanduser().resolve()
        return _write_json_text(data, destination)

    def write_jsonl(
        self,
        records: Iterable[Mapping[str, Any]],
        path: str | Path,
    ) -> Path:
        """Atomically write one JSON object per line, preserving record order."""
        destination = Path(path).expanduser().resolve()
        lines: list[str] = []
        for record in records:
            if not isinstance(record, Mapping):
                raise TypeError("JSONL records must be mappings.")
            lines.append(
                json.dumps(
                    dict(record),
                    sort_keys=True,
                    ensure_ascii=False,
                    default=_json_default,
                )
            )
        content = "\n".join(lines)
        if content:
            content += "\n"
        return _atomic_text_write(destination, content)

    def write_csv(
        self,
        rows: Sequence[Mapping[str, Any]],
        path: str | Path,
        fieldnames: Sequence[str] | None = None,
    ) -> Path:
        """Atomically write rows with a fixed, deterministic CSV schema."""
        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)

        if fieldnames is None:
            ordered_fields: list[str] = []
            seen: set[str] = set()
            for row in rows:
                if not isinstance(row, Mapping):
                    raise TypeError("CSV rows must be mappings.")
                for key in row:
                    if key not in seen:
                        seen.add(key)
                        ordered_fields.append(str(key))
        else:
            ordered_fields = [str(field) for field in fieldnames]

        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=ordered_fields,
                    extrasaction="ignore",
                    lineterminator="\n",
                )
                if ordered_fields:
                    writer.writeheader()
                for row in rows:
                    writer.writerow({key: row.get(key) for key in ordered_fields})
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, destination)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
        return destination

    def capture_metadata(
        self,
        config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Collect software, hardware, revision, command, and config metadata."""
        selected_config = config if config is not None else self.config
        return capture_run_metadata(selected_config)

    def close(self) -> None:
        """Flush and close handlers owned by this logger."""
        if self._closed:
            return
        for handler in list(self._owned_handlers):
            try:
                handler.flush()
            finally:
                self.logger.removeHandler(handler)
                handler.close()
        self._owned_handlers.clear()
        self._closed = True

    def __enter__(self) -> RunLogger:
        """Return this logger."""
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        """Close this logger."""
        self.close()


def setup_logger(
    name: str,
    output_dir: str | Path | None = None,
    level: int | str = logging.INFO,
) -> RunLogger:
    """Construct a :class:`RunLogger`."""
    return RunLogger(name=name, output_dir=output_dir, level=level)


def get_logger(name: str) -> logging.Logger:
    """Return the standard-library logger associated with ``name``."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Logger name must be a non-empty string.")
    logical_name = name.strip()
    unique_name = _RUN_LOGGER_REGISTRY.get(logical_name, logical_name)
    return logging.getLogger(unique_name)


def log_metrics(
    logger: Any,
    records: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Emit structured metric records through ``logger``.

    Each record is a mapping that may contain ``name``, ``value``, ``epoch``,
    and ``step`` entries.  The helper works with both the standard-library
    logger returned by :func:`get_logger` and the richer :class:`RunLogger`
    object, which additionally exposes a ``metric`` method.

    Args:
        logger: Logger receiving the metric records.
        records: Iterable of metric mappings.

    Returns:
        The list of normalized metric records that were emitted.
    """
    if logger is None:
        raise ValueError("logger must not be None.")

    info = getattr(logger, "info", None)
    if not callable(info):
        raise TypeError("logger must provide an 'info' method.")

    emitted: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("Metric records must be mappings.")
        normalized: dict[str, Any] = dict(record)
        name = str(normalized.get("name", "metric"))
        value = normalized.get("value")
        epoch = normalized.get("epoch")
        step = normalized.get("step")
        info(
            "metric | name=%s | value=%s | epoch=%s | step=%s",
            name,
            value,
            epoch,
            step,
        )
        metric = getattr(logger, "metric", None)
        if callable(metric):
            metric(name, value, step=step, epoch=epoch)
        emitted.append(normalized)
    return emitted


def write_json(data: Any, path: str | Path) -> Path:
    """Atomically write deterministic, indented JSON."""
    destination = Path(path).expanduser().resolve()
    return _write_json_text(data, destination)


def write_csv(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Atomically write tabular rows."""
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    if fieldnames is None:
        ordered_fields: list[str] = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping):
                raise TypeError("CSV rows must be mappings.")
            for key in row:
                if key not in seen:
                    seen.add(key)
                    ordered_fields.append(str(key))
    else:
        ordered_fields = [str(field) for field in fieldnames]

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=ordered_fields,
                extrasaction="ignore",
                lineterminator="\n",
            )
            if ordered_fields:
                writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key) for key in ordered_fields})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination


def git_revision(root: str | Path | None = None) -> tuple[str | None, bool | None]:
    """Return the current Git commit and dirty status when available."""
    repository = Path(root).expanduser().resolve() if root else Path.cwd().resolve()

    try:
        commit_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repository),
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        commit = commit_result.stdout.strip() or None
        if commit is None:
            return None, None

        status_result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repository),
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        is_dirty = bool(status_result.stdout.strip())
        return commit, is_dirty
    except (
        FileNotFoundError,
        OSError,
        subprocess.CalledProcessError,
        subprocess.SubprocessError,
    ):
        return None, None


def capture_run_metadata(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Collect reproducible software, hardware, and source metadata."""
    commit: str | None = None
    is_dirty: bool | None = None
    try:
        commit, is_dirty = git_revision()
    except Exception:
        # Metadata capture must not prevent an experiment from starting.
        commit = None
        is_dirty = None

    torch_version: str | None = None
    cuda_version: str | None = None
    cuda_device_count: int | None = None
    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        cuda_device_count = int(torch.cuda.device_count())
    except Exception:
        pass

    metadata: dict[str, Any] = {
        "start_timestamp_utc": _utc_now(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "cuda_device_count": cuda_device_count,
        "git_commit": commit,
        "git_dirty": is_dirty,
        "command_line": list(sys.argv),
        "process_id": os.getpid(),
        "config_hash": None,
    }
    if config is not None:
        metadata["config_hash"] = _config_hash(config)
    return metadata