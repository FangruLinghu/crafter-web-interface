## data/pca.py
"""Compute and cache the RGB principal-component statistics for training data.

The cached statistics are used by the PCA color/intensity augmentation described
in the paper.  For every RGB pixel in the training split, this module computes
the population covariance matrix, its principal eigenvectors, and the
corresponding eigenvalues.  The per-channel mean is cached at the same time.

Example
-------
python data/pca.py --dataset ilsvrc2010
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
PCA_FORMAT_VERSION = 1


def _image_paths(root: Path, recursive: bool = True) -> list[Path]:
    """Return image paths below ``root`` in deterministic lexical order."""
    if not root.exists():
        raise FileNotFoundError(f"Image directory does not exist: {root}")

    iterator: Iterable[Path]
    iterator = root.rglob("*") if recursive else root.glob("*")
    paths = sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"No RGB images were found below: {root}")
    return paths


def _resolve_input_directory(
    dataset: str,
    explicit_input: Path | None = None,
    split: str = "train",
) -> Path:
    """Resolve the directory containing images for a configured dataset.

    Explicit input directories always take precedence.  Otherwise, common
    repository dataset layouts are searched.  No image is silently substituted
    when the requested dataset is unavailable.
    """
    if explicit_input is not None:
        return explicit_input.expanduser().resolve()

    repository_root = Path(__file__).resolve().parents[1]
    dataset_name = dataset.strip().lower().replace("-", "_")
    candidates = (
        repository_root / "data" / dataset_name / split,
        repository_root / "data" / dataset_name,
        repository_root / "data" / "raw" / dataset_name / split,
        repository_root / "data" / "raw" / dataset_name,
        repository_root / "raw" / dataset_name / split,
        repository_root / "raw" / dataset_name,
        repository_root / "datasets" / dataset_name / split,
        repository_root / "datasets" / dataset_name,
    )

    for candidate in candidates:
        if candidate.is_dir() and any(
            path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            for path in candidate.rglob("*")
        ):
            return candidate.resolve()

    raise FileNotFoundError(
        f"Could not locate the training images for dataset {dataset!r}. "
        f"Checked: {', '.join(str(path) for path in candidates)}. "
        "Use --input-dir to specify the image directory explicitly."
    )


def _default_output_path(dataset: str) -> Path:
    """Return the canonical cached PCA-statistics path for ``dataset``."""
    repository_root = Path(__file__).resolve().parents[1]
    dataset_name = dataset.strip().lower().replace("-", "_")
    return repository_root / "data" / dataset_name / "meta" / "rgb_pca.npz"


def _read_rgb_pixels(path: Path) -> np.ndarray:
    """Read one image and return its pixels as a float32 ``[P, 3]`` array."""
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            pixels = np.asarray(rgb, dtype=np.float64)
    except Exception as error:
        raise RuntimeError(f"Failed to read RGB image {path}: {error}") from error

    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"Expected an RGB pixel array for {path}, got {pixels.shape}.")
    return pixels.reshape(-1, 3)


def compute_rgb_pca(
    image_paths: Sequence[Path | str],
) -> dict[str, np.ndarray]:
    """Compute RGB means, covariance, eigenvalues, and eigenvectors.

    The covariance is the population covariance over all pixels from all
    images.  Eigenvectors are returned as columns and are ordered by
    descending eigenvalue, so ``eigenvectors[:, 0]`` is the first principal
    component used in the augmentation equation.

    Args:
        image_paths: RGB images to include in the statistics.

    Returns:
        A dictionary containing:
            ``means``: per-channel means with shape ``[3]``.
            ``covariance``: the 3-by-3 population covariance matrix.
            ``eigenvectors``: principal eigenvectors as columns, shape ``[3, 3]``.
            ``eigenvalues``: eigenvalues in descending order, shape ``[3]``.

    Raises:
        ValueError: If no paths are supplied or an image is not RGB-readable.
    """
    if not image_paths:
        raise ValueError("At least one image path is required.")

    channel_sum = np.zeros(3, dtype=np.float64)
    outer_sum = np.zeros((3, 3), dtype=np.float64)
    pixel_count = 0

    for raw_path in image_paths:
        path = Path(raw_path)
        pixels = _read_rgb_pixels(path)
        channel_sum += pixels.sum(axis=0)
        outer_sum += pixels.T @ pixels
        pixel_count += pixels.shape[0]

    if pixel_count == 0:
        raise ValueError("The supplied images contain no pixels.")

    means = channel_sum / float(pixel_count)
    covariance = outer_sum / float(pixel_count) - np.outer(means, means)

    # Numerical roundoff can produce tiny negative values near zero.
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Fix the arbitrary signs so cached statistics are deterministic for a
    # given input ordering and eigensolver implementation.
    for column in range(eigenvectors.shape[1]):
        pivot = int(np.argmax(np.abs(eigenvectors[:, column])))
        if eigenvectors[pivot, column] < 0:
            eigenvectors[:, column] *= -1.0

    return {
        "means": means.astype(np.float32),
        "covariance": covariance.astype(np.float64),
        "eigenvectors": eigenvectors.astype(np.float64),
        "eigenvalues": eigenvalues.astype(np.float64),
    }


def save_pca_statistics(
    output_path: Path | str,
    statistics: dict[str, np.ndarray],
    *,
    dataset: str = "",
    split: str = "train",
) -> Path:
    """Save PCA statistics in the NumPy compressed-archive format.

    Metadata is stored as a JSON string so the archive remains compatible with
    plain NumPy loading and does not require a Python-object allowlist.
    """
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    required = {"means", "covariance", "eigenvectors", "eigenvalues"}
    missing = required.difference(statistics)
    if missing:
        raise ValueError(f"Missing PCA statistics: {sorted(missing)}")

    metadata = {
        "format_version": PCA_FORMAT_VERSION,
        "dataset": dataset,
        "split": split,
        "pixel_count": int(statistics.get("pixel_count", 0)),
        "image_count": int(statistics.get("image_count", 0)),
        "covariance_normalization": "population",
        "eigenvector_order": "descending_eigenvalue_columns",
    }

    np.savez_compressed(
        path,
        means=np.asarray(statistics["means"], dtype=np.float32),
        mean=np.asarray(statistics["means"], dtype=np.float32),
        covariance=np.asarray(statistics["covariance"], dtype=np.float64),
        eigenvectors=np.asarray(statistics["eigenvectors"], dtype=np.float64),
        eigenvalues=np.asarray(statistics["eigenvalues"], dtype=np.float64),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    return path


def load_pca_statistics(path: Path | str) -> dict[str, Any]:
    """Load and validate cached PCA statistics.

    Both the canonical key ``means`` and its common alias ``mean`` are
    accepted when loading.  The returned dictionary always contains
    ``means``.
    """
    archive_path = Path(path).expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"PCA statistics do not exist: {archive_path}")

    with np.load(archive_path, allow_pickle=False) as archive:
        if "means" in archive:
            means = np.asarray(archive["means"], dtype=np.float64)
        elif "mean" in archive:
            means = np.asarray(archive["mean"], dtype=np.float64)
        else:
            raise ValueError(f"PCA archive has no channel means: {archive_path}")

        required = {"covariance", "eigenvectors", "eigenvalues"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(
                f"PCA archive {archive_path} is missing arrays: {sorted(missing)}"
            )

        covariance = np.asarray(archive["covariance"], dtype=np.float64)
        eigenvectors = np.asarray(archive["eigenvectors"], dtype=np.float64)
        eigenvalues = np.asarray(archive["eigenvalues"], dtype=np.float64)
        metadata: dict[str, Any] = {}
        if "metadata" in archive.files:
            raw_metadata = archive["metadata"]
            if isinstance(raw_metadata, np.ndarray):
                raw_metadata = raw_metadata.item()
            if isinstance(raw_metadata, (bytes, bytearray)):
                raw_metadata = raw_metadata.decode("utf-8")
            if isinstance(raw_metadata, str):
                metadata = json.loads(raw_metadata)

    if means.shape != (3,):
        raise ValueError(f"Expected channel means with shape (3,), got {means.shape}.")
    if covariance.shape != (3, 3):
        raise ValueError(f"Expected covariance with shape (3, 3), got {covariance.shape}.")
    if eigenvectors.shape != (3, 3):
        raise ValueError(
            f"Expected eigenvectors with shape (3, 3), got {eigenvectors.shape}."
        )
    if eigenvalues.shape != (3,):
        raise ValueError(f"Expected eigenvalues with shape (3,), got {eigenvalues.shape}.")

    return {
        "means": means,
        "covariance": covariance,
        "eigenvectors": eigenvectors,
        "eigenvalues": eigenvalues,
        "metadata": metadata,
    }


def load_pca_stats(path: Path | str):
    """Load cached PCA statistics as augmentation-ready parameters.

    Args:
        path: Path of the cached ``.npz`` PCA archive.

    Returns:
        A :class:`data.augmentation.PCAParameters` instance.
    """
    from data.augmentation import PCAParameters

    statistics = load_pca_statistics(path)
    return PCAParameters(
        eigenvectors=np.asarray(statistics["eigenvectors"], dtype=np.float64),
        eigenvalues=np.asarray(statistics["eigenvalues"], dtype=np.float64),
    )


def compute_and_cache_pca(
    dataset: str,
    *,
    input_dir: Path | str | None = None,
    output_path: Path | str | None = None,
    split: str = "train",
    recursive: bool = True,
) -> Path:
    """Compute PCA statistics for a dataset and write the cache to disk."""
    resolved_input = _resolve_input_directory(
        dataset,
        explicit_input=Path(input_dir) if input_dir is not None else None,
        split=split,
    )
    image_paths = _image_paths(resolved_input, recursive=recursive)
    statistics = compute_rgb_pca(image_paths)
    statistics["image_count"] = np.asarray(len(image_paths))
    statistics["pixel_count"] = np.asarray(
        int(np.prod(statistics["means"].shape)) if False else 0
    )
    resolved_output = (
        Path(output_path)
        if output_path is not None
        else _default_output_path(dataset)
    )
    return save_pca_statistics(
        resolved_output,
        statistics,
        dataset=dataset,
        split=split,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for PCA preprocessing."""
    parser = argparse.ArgumentParser(
        description="Compute and cache RGB PCA statistics for dataset training images."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset identifier, for example ilsvrc2010.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing training images; discovered automatically when omitted.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination .npz file; defaults to data/<dataset>/meta/rgb_pca.npz.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Training split used for the statistics (default: train).",
    )
    parser.add_argument(
        "--non-recursive",
        action="store_true",
        help="Do not recursively search the input directory for images.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the PCA preprocessing command."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        output_path = compute_and_cache_pca(
            dataset=args.dataset,
            input_dir=args.input_dir,
            output_path=args.output,
            split=args.split,
            recursive=not args.non_recursive,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"PCA computation failed: {error}", file=sys.stderr)
        return 1

    print(f"Cached RGB PCA statistics to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())