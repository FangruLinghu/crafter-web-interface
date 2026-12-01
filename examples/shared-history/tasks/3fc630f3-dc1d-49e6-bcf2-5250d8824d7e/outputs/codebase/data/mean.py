## data/mean.py
"""Compute and cache per-channel RGB means for an image dataset split."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image


DEFAULT_DATASET = "ilsvrc2010"
DEFAULT_SPLIT = "train"
DEFAULT_CHANNELS = 3
_IMAGE_SUFFIXES = frozenset(
    {
        ".bmp",
        ".gif",
        ".jpeg",
        ".jpg",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
    }
)


class MeanComputationError(RuntimeError):
    """Raised when a dataset mean cannot be computed safely."""


def is_image_file(path: Path) -> bool:
    """Return whether ``path`` has a supported image extension."""
    return path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES


def find_split_root(image_root: Path, split: str) -> Path:
    """Find the directory containing images for ``split``.

    The accepted layouts are a split directory itself, a dataset directory
    containing the split, and a repository-style ``data/<dataset>`` tree.
    """
    image_root = image_root.expanduser().resolve()

    if not image_root.exists():
        raise MeanComputationError(f"Dataset directory does not exist: {image_root}")
    if not image_root.is_dir():
        raise MeanComputationError(f"Dataset path is not a directory: {image_root}")

    candidates = (
        image_root,
        image_root / split,
        image_root / "splits" / split,
        image_root / "data" / split,
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    raise MeanComputationError(
        f"Could not find split {split!r} under dataset directory {image_root}."
    )


def iter_image_paths(root: Path) -> list[Path]:
    """Return all supported image paths below ``root`` in deterministic order."""
    if not root.is_dir():
        raise MeanComputationError(f"Image root is not a directory: {root}")

    paths = sorted(
        (path for path in root.rglob("*") if is_image_file(path)),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not paths:
        raise MeanComputationError(f"No supported images were found under {root}.")
    return paths


def compute_channel_mean(
    image_paths: Iterable[Path],
    *,
    channels: int = DEFAULT_CHANNELS,
) -> tuple[np.ndarray, int]:
    """Compute the exact RGB channel means over all pixels in ``image_paths``.

    Pixel values are accumulated in integer 64-bit counters to avoid the
    precision loss associated with repeatedly converting large image batches
    to floating point. Images are converted to RGB before accumulation.

    Returns:
        A tuple containing the channel-mean vector and the total number of
        contributing pixels.
    """
    if channels <= 0:
        raise ValueError(f"channels must be positive, got {channels}.")

    sums = np.zeros(channels, dtype=np.uint64)
    pixel_count = 0
    decoded_images = 0

    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                rgb_image = image.convert("RGB")
                pixels = np.asarray(rgb_image, dtype=np.uint8)
        except (OSError, ValueError) as error:
            raise MeanComputationError(
                f"Failed to decode image {image_path}: {error}"
            ) from error

        if pixels.ndim != 3 or pixels.shape[2] != channels:
            raise MeanComputationError(
                f"Image {image_path} produced unexpected RGB shape {pixels.shape}."
            )

        sums += pixels.reshape(-1, channels).sum(axis=0, dtype=np.uint64)
        pixel_count += int(pixels.shape[0] * pixels.shape[1])
        decoded_images += 1

    if decoded_images == 0 or pixel_count == 0:
        raise MeanComputationError("No image pixels were available for averaging.")

    means = sums.astype(np.float64) / float(pixel_count)
    return means, pixel_count


def save_mean_cache(
    output_path: Path,
    mean: np.ndarray,
    *,
    pixel_count: int,
    image_count: int,
    dataset: str,
    split: str,
    source_root: Path,
) -> None:
    """Atomically save a mean cache to a compressed NumPy archive."""
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "dataset": dataset,
        "split": split,
        "source_root": str(source_root),
        "image_count": int(image_count),
        "pixel_count": int(pixel_count),
        "channels": int(mean.shape[0]),
        "dtype": "float64",
    }

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        np.savez_compressed(
            temporary_path,
            mean=np.asarray(mean, dtype=np.float64),
            pixel_count=np.asarray(pixel_count, dtype=np.uint64),
            image_count=np.asarray(image_count, dtype=np.uint64),
            metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_mean_cache(output_path: Path) -> np.ndarray:
    """Load a cached channel-mean vector."""
    if not output_path.is_file():
        raise MeanComputationError(f"Mean cache does not exist: {output_path}")

    with np.load(output_path, allow_pickle=False) as archive:
        if "mean" not in archive:
            raise MeanComputationError(
                f"Mean cache {output_path} does not contain a 'mean' array."
            )
        mean = np.asarray(archive["mean"], dtype=np.float64)
    if mean.shape != (DEFAULT_CHANNELS,):
        raise MeanComputationError(
            f"Expected a three-channel mean in {output_path}, found {mean.shape}."
        )
    return mean
def load_channel_mean(path: Path | str) -> np.ndarray:
    """Load a per-channel mean vector from a cached mean artifact.

    Supported artifact formats are the NumPy compressed archive written by
    :func:`save_mean_cache` (``.npz``), a plain ``.npy`` array, a ``.json``
    file containing a list of numbers, and a whitespace/comma separated
    ``.txt`` file with one value per line.

    Args:
        path: Path of the mean artifact.

    Returns:
        The channel means as a float64 array with shape ``[3]``.

    Raises:
        MeanComputationError: If the artifact is missing or malformed.
    """
    artifact_path = Path(path).expanduser()
    if not artifact_path.is_file():
        raise MeanComputationError(f"Mean artifact does not exist: {artifact_path}")

    suffix = artifact_path.suffix.lower()
    try:
        if suffix == ".npz":
            values = load_mean_cache(artifact_path)
        elif suffix == ".npy":
            values = np.load(artifact_path, allow_pickle=False)
        elif suffix == ".json":
            with artifact_path.open("r", encoding="utf-8") as handle:
                values = np.asarray(json.load(handle), dtype=np.float64)
        else:
            text = artifact_path.read_text(encoding="utf-8")
            values = np.asarray(
                [float(token) for token in text.replace(",", " ").split()],
                dtype=np.float64,
            )
    except MeanComputationError:
        raise
    except Exception as error:
        raise MeanComputationError(
            f"Failed to read mean artifact {artifact_path}: {error}"
        ) from error

    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.shape != (DEFAULT_CHANNELS,):
        raise MeanComputationError(
            f"Expected a three-channel mean in {artifact_path}, found {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise MeanComputationError(
            f"Mean artifact {artifact_path} contains non-finite values."
        )
    return values


def default_dataset_root(dataset: str, repository_root: Path | None = None) -> Path:
    """Return the conventional dataset root without requiring a configuration."""
    root = (repository_root or Path(__file__).resolve().parents[1]).resolve()
    return root / "data" / dataset


def default_output_path(
    dataset: str,
    repository_root: Path | None = None,
) -> Path:
    """Return the conventional mean-cache path for ``dataset``."""
    root = (repository_root or Path(__file__).resolve().parents[1]).resolve()
    return root / "data" / dataset / "meta" / "train_rgb_mean.npz"


def compute_dataset_mean(
    image_root: Path,
    *,
    split: str = DEFAULT_SPLIT,
    output_path: Path | None = None,
    dataset: str = DEFAULT_DATASET,
    repository_root: Path | None = None,
) -> dict[str, object]:
    """Compute and cache means for the configured training split.

    The function computes means from all decoded RGB pixels in the split. It
    does not resize or crop images, because pixel activity must be measured on
    the source images to which the mean will later be applied.
    """
    split_root = find_split_root(image_root, split)
    image_paths = iter_image_paths(split_root)
    mean, pixel_count = compute_channel_mean(image_paths)

    if output_path is None:
        output_path = default_output_path(dataset, repository_root)
    else:
        output_path = Path(output_path).expanduser().resolve()

    save_mean_cache(
        output_path,
        mean,
        pixel_count=pixel_count,
        image_count=len(image_paths),
        dataset=dataset,
        split=split,
        source_root=split_root,
    )

    return {
        "dataset": dataset,
        "split": split,
        "source_root": str(split_root),
        "output_path": str(output_path),
        "image_count": len(image_paths),
        "pixel_count": pixel_count,
        "mean": mean.tolist(),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Compute per-channel RGB means for a dataset training split."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
        help="Dataset identifier used to locate the default data and output paths.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=DEFAULT_SPLIT,
        help="Dataset split whose pixel means should be computed.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Dataset or split directory containing source images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .npz cache path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the mean-computation command-line entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    repository_root = Path(__file__).resolve().parents[1]
    image_root = (
        args.image_root
        if args.image_root is not None
        else default_dataset_root(args.dataset, repository_root)
    )

    result = compute_dataset_mean(
        image_root,
        split=args.split,
        output_path=args.output,
        dataset=args.dataset,
        repository_root=repository_root,
    )

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())