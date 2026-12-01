## utils/paths.py
"""Canonical filesystem locations for the repository.

This module centralizes every path convention used by the reproduction
pipeline:

* Raw (downloaded, unmodified) dataset archives and images.
* Processed (preprocessed, statistics-cached) dataset artifacts.
* Run outputs: checkpoints, metrics, predictions, features.
* Figures and tables.

The layout is intentionally configurable so that a run can be redirected to a
scratch location without editing source code:

>>> paths = get_project_paths()
>>> paths.checkpoint_dir("ilsvrc2010_main")
PosixPath('.../results/checkpoints/ilsvrc2010_main')

All helpers return :class:`pathlib.Path` objects and never create directories
implicitly; use :meth:`ProjectPaths.ensure_dir` when a directory is required.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

__all__ = [
    "DEFAULT_DATA_DIRNAME",
    "DEFAULT_OUTPUT_DIRNAME",
    "PROJECT_ROOT",
    "ProjectPaths",
    "dataset_root",
    "ensure_dir",
    "get_project_paths",
    "processed_data_root",
    "raw_data_root",
    "resolve_output_path",
]

#: Name of the directory (relative to the repository root) that holds datasets.
DEFAULT_DATA_DIRNAME: str = "data"

#: Name of the directory (relative to the repository root) that holds results.
DEFAULT_OUTPUT_DIRNAME: str = "results"

#: Environment variable used to override the results/output root.
OUTPUT_ROOT_ENV_VAR: str = "REPRO_OUTPUT_ROOT"

#: Environment variable used to override the data root.
DATA_ROOT_ENV_VAR: str = "REPRO_DATA_ROOT"

#: Repository root, i.e. the parent directory of the ``utils`` package.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _resolve_root(root: Optional[Union[str, os.PathLike]] = None) -> Path:
    """Return an absolute repository root.

    Args:
        root: Optional explicit root. When ``None`` the module-level
            :data:`PROJECT_ROOT` is used.

    Returns:
        The resolved repository root as a :class:`~pathlib.Path`.
    """
    if root is None:
        return PROJECT_ROOT
    return Path(root).expanduser().resolve()


def ensure_dir(path: Union[str, os.PathLike]) -> Path:
    """Create ``path`` (including parents) if it does not exist.

    Args:
        path: Directory to create.

    Returns:
        The created directory as a :class:`~pathlib.Path`.
    """
    directory = Path(path).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical locations for data, results and derived artifacts.

    Attributes:
        root: Repository root directory.
        data_root: Root directory holding raw and processed datasets.
        output_root: Root directory holding all run outputs.
    """

    root: Path
    data_root: Path
    output_root: Path

    # ------------------------------------------------------------------
    # Dataset locations
    # ------------------------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        """Root of the raw (downloaded) dataset tree."""
        return self.data_root / "raw"

    @property
    def processed_dir(self) -> Path:
        """Root of the processed (preprocessed/statistics) dataset tree."""
        return self.data_root / "processed"

    def raw_dataset_dir(self, dataset: Optional[str] = None) -> Path:
        """Directory holding raw files for ``dataset``.

        Args:
            dataset: Optional dataset identifier, e.g. ``"ilsvrc2010"``. When
                omitted the raw root itself is returned.

        Returns:
            The raw dataset directory.
        """
        if dataset is None:
            return self.raw_dir
        return self.raw_dir / dataset

    def processed_dataset_dir(self, dataset: Optional[str] = None) -> Path:
        """Directory holding processed files for ``dataset``.

        Args:
            dataset: Optional dataset identifier. When omitted the processed
                root itself is returned.

        Returns:
            The processed dataset directory.
        """
        if dataset is None:
            return self.processed_dir
        return self.processed_dir / dataset

    def dataset_dir(self, dataset: str) -> Path:
        """Directory of a specific dataset (raw layout).

        Args:
            dataset: Dataset identifier, e.g. ``"cifar10"``.

        Returns:
            The dataset directory under the raw tree.
        """
        return self.raw_dataset_dir(dataset)

    def metadata_dir(self, dataset: str) -> Path:
        """Directory holding cached dataset statistics (means, PCA, splits).

        Args:
            dataset: Dataset identifier.

        Returns:
            The dataset metadata directory.
        """
        return self.processed_dataset_dir(dataset) / "meta"

    # ------------------------------------------------------------------
    # Run output locations
    # ------------------------------------------------------------------
    @property
    def checkpoints_dir(self) -> Path:
        """Root directory holding model checkpoints."""
        return self.output_root / "checkpoints"

    @property
    def metrics_dir(self) -> Path:
        """Root directory holding metric files (JSON/CSV)."""
        return self.output_root / "metrics"

    @property
    def predictions_dir(self) -> Path:
        """Root directory holding cached softmax predictions."""
        return self.output_root / "predictions"

    @property
    def features_dir(self) -> Path:
        """Root directory holding extracted feature vectors."""
        return self.output_root / "features"

    @property
    def figures_dir(self) -> Path:
        """Root directory holding rendered figures."""
        return self.output_root / "figures"

    @property
    def tables_dir(self) -> Path:
        """Root directory holding rendered tables."""
        return self.output_root / "tables"

    @property
    def logs_dir(self) -> Path:
        """Root directory holding run logs."""
        return self.output_root / "logs"

    def run_dir(self, run_name: str) -> Path:
        """Directory holding every artifact of a single run.

        Args:
            run_name: Identifier of the run, e.g. ``"ilsvrc2010_main"``.

        Returns:
            The run directory under the output root.
        """
        return self.output_root / run_name

    def checkpoint_dir(self, run_name: str) -> Path:
        """Checkpoint directory of a run.

        Args:
            run_name: Identifier of the run.

        Returns:
            The ``checkpoints`` sub-directory of the run directory.
        """
        return self.run_dir(run_name) / "checkpoints"

    def checkpoint_path(
        self,
        run_name: str,
        filename: str = "checkpoint_latest.pt",
    ) -> Path:
        """Path of a checkpoint file for a run.

        Args:
            run_name: Identifier of the run.
            filename: Checkpoint file name.

        Returns:
            The full checkpoint path.
        """
        return self.checkpoint_dir(run_name) / filename

    def metrics_path(
        self,
        run_name: str,
        filename: str = "metrics.json",
    ) -> Path:
        """Path of a metrics file for a run.

        Args:
            run_name: Identifier of the run.
            filename: Metrics file name.

        Returns:
            The full metrics path.
        """
        return self.run_dir(run_name) / filename

    def predictions_path(
        self,
        run_name: str,
        filename: str = "predictions.npz",
    ) -> Path:
        """Path of a cached prediction file for a run.

        Args:
            run_name: Identifier of the run.
            filename: Prediction file name.

        Returns:
            The full predictions path.
        """
        return self.run_dir(run_name) / filename

    def features_path(
        self,
        run_name: str,
        filename: str = "features.npy",
    ) -> Path:
        """Path of an extracted feature file for a run.

        Args:
            run_name: Identifier of the run.
            filename: Feature file name.

        Returns:
            The full features path.
        """
        return self.run_dir(run_name) / filename

    def figure_path(
        self,
        name: str,
        suffix: str = ".png",
    ) -> Path:
        """Path of a rendered figure.

        Args:
            name: Figure name without suffix, e.g. ``"fig1"``.
            suffix: File suffix, defaults to ``".png"``.

        Returns:
            The full figure path under the figures directory.
        """
        return self.figures_dir / f"{name}{suffix}"

    def table_path(
        self,
        name: str,
        suffix: str = ".csv",
    ) -> Path:
        """Path of a rendered table.

        Args:
            name: Table name without suffix, e.g. ``"table1"``.
            suffix: File suffix, defaults to ``".csv"``.

        Returns:
            The full table path under the tables directory.
        """
        return self.tables_dir / f"{name}{suffix}"

    def log_path(self, run_name: str, filename: str = "run.log") -> Path:
        """Path of the log file of a run.

        Args:
            run_name: Identifier of the run.
            filename: Log file name.

        Returns:
            The full log path under the run directory.
        """
        return self.run_dir(run_name) / filename

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def ensure_dir(self, path: Union[str, os.PathLike]) -> Path:
        """Create ``path`` and its parents if needed.

        Args:
            path: Directory to create.

        Returns:
            The created directory.
        """
        return ensure_dir(path)

    def ensure_run_dirs(self, run_name: str) -> Path:
        """Create the standard directory layout for a run.

        Args:
            run_name: Identifier of the run.

        Returns:
            The run directory that was created.
        """
        run_directory = ensure_dir(self.run_dir(run_name))
        ensure_dir(self.checkpoint_dir(run_name))
        return run_directory

    def as_dict(self) -> dict:
        """Return a JSON-serializable summary of the canonical locations.

        Returns:
            Mapping from location name to string path.
        """
        return {
            "root": str(self.root),
            "data_root": str(self.data_root),
            "output_root": str(self.output_root),
            "raw_dir": str(self.raw_dir),
            "processed_dir": str(self.processed_dir),
            "checkpoints_dir": str(self.checkpoints_dir),
            "metrics_dir": str(self.metrics_dir),
            "predictions_dir": str(self.predictions_dir),
            "features_dir": str(self.features_dir),
            "figures_dir": str(self.figures_dir),
            "tables_dir": str(self.tables_dir),
            "logs_dir": str(self.logs_dir),
        }


def get_project_paths(
    root: Optional[Union[str, os.PathLike]] = None,
    data_root: Optional[Union[str, os.PathLike]] = None,
    output_root: Optional[Union[str, os.PathLike]] = None,
) -> ProjectPaths:
    """Build the canonical :class:`ProjectPaths` for this repository.

    Resolution order for the data root: explicit argument, then the
    ``REPRO_DATA_ROOT`` environment variable, then ``<root>/data``. The
    output root follows the same rule with ``REPRO_OUTPUT_ROOT`` and
    ``<root>/results``.

    Args:
        root: Optional repository root override.
        data_root: Optional data root override.
        output_root: Optional output root override.

    Returns:
        The resolved :class:`ProjectPaths`.
    """
    resolved_root = _resolve_root(root)

    if data_root is None:
        env_data_root = os.environ.get(DATA_ROOT_ENV_VAR)
        data_path = (
            Path(env_data_root).expanduser()
            if env_data_root
            else resolved_root / DEFAULT_DATA_DIRNAME
        )
    else:
        data_path = Path(data_root).expanduser()

    if output_root is None:
        env_output_root = os.environ.get(OUTPUT_ROOT_ENV_VAR)
        output_path = (
            Path(env_output_root).expanduser()
            if env_output_root
            else resolved_root / DEFAULT_OUTPUT_DIRNAME
        )
    else:
        output_path = Path(output_root).expanduser()

    return ProjectPaths(
        root=resolved_root,
        data_root=data_path.resolve(),
        output_root=output_path.resolve(),
    )


def raw_data_root(
    root: Optional[Union[str, os.PathLike]] = None,
) -> Path:
    """Return the root directory holding raw dataset artifacts.

    Args:
        root: Optional repository root override.

    Returns:
        The raw data root.
    """
    return get_project_paths(root=root).raw_dir


def processed_data_root(
    root: Optional[Union[str, os.PathLike]] = None,
) -> Path:
    """Return the root directory holding processed dataset artifacts.

    Args:
        root: Optional repository root override.

    Returns:
        The processed data root.
    """
    return get_project_paths(root=root).processed_dir


def dataset_root(
    dataset: str,
    root: Optional[Union[str, os.PathLike]] = None,
) -> Path:
    """Return the directory of a single dataset.

    Args:
        dataset: Dataset identifier, e.g. ``"ilsvrc2010"``.
        root: Optional repository root override.

    Returns:
        The dataset directory under the raw data tree.
    """
    return get_project_paths(root=root).raw_dataset_dir(dataset)


def resolve_output_path(
    path: Union[str, os.PathLike],
    output_root: Optional[Union[str, os.PathLike]] = None,
    root: Optional[Union[str, os.PathLike]] = None,
) -> Path:
    """Resolve a possibly relative artifact path against the output root.

    Absolute paths are returned unchanged. Relative paths that already start
    with the output-root directory name (e.g. ``"results/fig1.png"``) are
    resolved against the repository root; all other relative paths are
    resolved against the output root.

    Args:
        path: Artifact path, absolute or relative.
        output_root: Optional output root override.
        root: Optional repository root override.

    Returns:
        The resolved absolute path.
    """
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate

    paths = get_project_paths(root=root, output_root=output_root)
    parts = candidate.parts
    if parts and parts[0] == paths.output_root.name:
        return (paths.root / candidate).resolve()
    return (paths.output_root / candidate).resolve()


def iter_output_dirs(
    paths: ProjectPaths,
    names: Iterable[str],
) -> list:
    """Return the run directories of ``names`` under ``paths``.

    Args:
        paths: Resolved project paths.
        names: Iterable of run identifiers.

    Returns:
        List of run directories, in the order given by ``names``.
    """
    return [paths.run_dir(name) for name in names]