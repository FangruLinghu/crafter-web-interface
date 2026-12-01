## data/ilsvrc.py
"""ILSVRC dataset loaders and competition prediction utilities.

This module provides split-specific views of the directory-structured
ILSVRC-2010 and ILSVRC-2012 datasets.  The actual image preprocessing and
augmentation are delegated to :mod:`data.imagenet`, while this module owns
class-index handling, split selection, and the optional ILSVRC prediction
file format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from data.base import DatasetManifest, load_class_index, save_class_index
from data.imagenet import (
    ImageNetDataset,
    ImageNetManifestBuilder,
    build_image_net_manifest,
)


_SUPPORTED_SPLITS = ("train", "validation", "val", "test")
_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "validation": "validation",
    "val": "validation",
    "valid": "validation",
    "test": "test",
    "testing": "test",
}


def normalize_split(split: str) -> str:
    """Normalize common split aliases to the canonical split names."""
    if not isinstance(split, str):
        raise TypeError("split must be a string.")
    key = split.strip().lower()
    if key not in _SPLIT_ALIASES:
        raise ValueError(
            f"Unsupported split {split!r}; expected one of {_SUPPORTED_SPLITS}."
        )
    return _SPLIT_ALIASES[key]


def _read_class_index(path: str | Path | None) -> dict[str, int] | None:
    if path is None:
        return None
    index_path = Path(path)
    if not index_path.exists():
        return None
    return dict(load_class_index(index_path))


def _class_index_from_manifest(manifest: DatasetManifest) -> dict[str, int]:
    return dict(manifest.class_index)


def _split_directory(root: Path, split: str) -> Path:
    """Return the directory containing the requested split.

    The canonical layout uses ``train``, ``validation`` and ``test``.  A
    ``val`` directory is accepted for ILSVRC-2010/2012 releases.  If the
    split directory is absent, the dataset root itself is used, which allows
    callers to provide a pre-split directory.
    """
    canonical = normalize_split(split)
    candidates = [canonical]
    if canonical == "validation":
        candidates.append("val")
    for candidate in candidates:
        path = root / candidate
        if path.is_dir():
            return path
    return root


def build_ilsvrc_dataset(
    root: str | Path,
    split: str,
    class_index_path: str | Path | None = None,
    transform: Any | None = None,
    *,
    source_release: str = "ilsvrc",
    class_index: Mapping[str, int] | None = None,
    manifest: DatasetManifest | None = None,
) -> ImageNetDataset:
    """Construct an ILSVRC dataset for a canonical split.

    Args:
        root: Dataset root containing split directories or class directories.
        split: One of ``train``, ``validation``/``val``, or ``test``.
        class_index_path: JSON class-index file.  If absent, the class index
            is discovered from the training split.
        transform: Optional callable applied to decoded RGB images.
        source_release: Release identifier recorded in the manifest.
        class_index: Optional explicit class-name to contiguous-index mapping.
        manifest: Optional pre-built manifest.  When supplied, it is used
            directly and the root is used only for metadata consistency.

    Returns:
        An :class:`~data.imagenet.ImageNetDataset` instance.

    Raises:
        FileNotFoundError: If the dataset root does not exist.
        ValueError: If no class mapping can be resolved.
    """
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"ILSVRC root does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"ILSVRC root is not a directory: {root_path}")

    canonical_split = normalize_split(split)
    resolved_class_index = (
        dict(class_index)
        if class_index is not None
        else _read_class_index(class_index_path)
    )

    if manifest is None:
        if resolved_class_index is None:
            builder = ImageNetManifestBuilder(
                root=_split_directory(root_path, "train"),
                class_index_path=None,
            )
            builder.build(split="train", source_release=source_release)
            resolved_class_index = _class_index_from_manifest(builder.build(
                split="train",
                source_release=source_release,
            ))
            if class_index_path is not None:
                save_class_index(resolved_class_index, class_index_path)

        manifest = build_image_net_manifest(
            root=_split_directory(root_path, canonical_split),
            split=canonical_split,
            source_release=source_release,
            class_index_path=class_index_path,
        )
        if resolved_class_index is not None and class_index_path is None:
            # ``build_image_net_manifest`` discovers classes from the split.
            # For validation/test, the canonical training mapping must win.
            manifest = DatasetManifest(
                samples=list(manifest.samples),
                class_index=dict(resolved_class_index),
                source_release=source_release,
                split=canonical_split,
            )
    else:
        resolved_class_index = dict(manifest.class_index)

    if not resolved_class_index:
        raise ValueError("Unable to resolve a non-empty ILSVRC class index.")

    return ImageNetDataset(
        root=_split_directory(root_path, canonical_split),
        class_index=resolved_class_index,
        split=canonical_split,
        transform=transform,
        source_release=source_release,
    )


class ILSVRC2010Dataset(ImageNetDataset):
    """ILSVRC-2010 dataset with the paper's canonical split names."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        class_index: Mapping[str, int] | None = None,
        class_index_path: str | Path | None = None,
        transform: Any | None = None,
    ) -> None:
        dataset = build_ilsvrc_dataset(
            root=root,
            split=split,
            class_index=class_index,
            class_index_path=class_index_path,
            transform=transform,
            source_release="ilsvrc2010",
        )
        super().__init__(
            root=dataset.root,
            class_index=dataset.class_index,
            split=dataset.split,
            transform=transform,
            source_release="ilsvrc2010",
        )


class ILSVRC2012Dataset(ImageNetDataset):
    """ILSVRC-2012 dataset with labeled validation and optional test labels."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        class_index: Mapping[str, int] | None = None,
        class_index_path: str | Path | None = None,
        transform: Any | None = None,
        labels_available: bool | None = None,
    ) -> None:
        canonical_split = normalize_split(split)
        dataset = build_ilsvrc_dataset(
            root=root,
            split=canonical_split,
            class_index=class_index,
            class_index_path=class_index_path,
            transform=transform,
            source_release="ilsvrc2012",
        )
        super().__init__(
            root=dataset.root,
            class_index=dataset.class_index,
            split=dataset.split,
            transform=transform,
            source_release="ilsvrc2012",
        )
        self.labels_available = (
            labels_available
            if labels_available is not None
            else canonical_split != "test"
        )


def build_ilsvrc2010_dataloader(
    root: str | Path,
    split: str,
    class_index_path: str | Path | None = None,
    transform: Any | None = None,
    **loader_options: Any,
) -> Any:
    """Build a PyTorch dataloader for ILSVRC-2010.

    Loader options are passed to :class:`torch.utils.data.DataLoader`;
    ``batch_size`` defaults to the paper value of 128 and workers default to
    zero when the caller does not specify them.
    """
    from torch.utils.data import DataLoader

    dataset = build_ilsvrc_dataset(
        root=root,
        split=split,
        class_index_path=class_index_path,
        transform=transform,
        source_release="ilsvrc2010",
    )
    options: dict[str, Any] = {
        "batch_size": 128,
        "num_workers": 0,
        "shuffle": normalize_split(split) == "train",
    }
    options.update(loader_options)
    return DataLoader(dataset, **options)


def build_ilsvrc2012_dataloader(
    root: str | Path,
    split: str,
    class_index_path: str | Path | None = None,
    transform: Any | None = None,
    **loader_options: Any,
) -> Any:
    """Build a PyTorch dataloader for ILSVRC-2012."""
    from torch.utils.data import DataLoader

    dataset = build_ilsvrc_dataset(
        root=root,
        split=split,
        class_index_path=class_index_path,
        transform=transform,
        source_release="ilsvrc2012",
    )
    options: dict[str, Any] = {
        "batch_size": 128,
        "num_workers": 0,
        "shuffle": normalize_split(split) == "train",
    }
    options.update(loader_options)
    return DataLoader(dataset, **options)


def _prediction_rows(
    predictions: Mapping[str, Sequence[int]],
    image_paths: Sequence[str] | None = None,
) -> Iterable[str]:
    """Yield rows in the ILSVRC competition prediction format."""
    if image_paths is not None:
        if len(image_paths) != len(predictions):
            raise ValueError(
                "image_paths and predictions must have the same number of entries."
            )
        for path, labels in zip(image_paths, predictions.values()):
            if len(labels) != 5:
                raise ValueError("Each ILSVRC prediction must contain five labels.")
            yield f"{path} " + " ".join(str(int(label)) for label in labels)
    else:
        for path, labels in predictions.items():
            if len(labels) != 5:
                raise ValueError("Each ILSVRC prediction must contain five labels.")
            yield f"{path} " + " ".join(str(int(label)) for label in labels)


def write_competition_predictions(
    predictions: Mapping[str, Sequence[int]],
    output_path: str | Path,
    image_paths: Sequence[str] | None = None,
) -> Path:
    """Write ILSVRC competition predictions.

    Args:
        predictions: Mapping from image path or image identifier to the five
            predicted class indices.
        output_path: Destination text file.
        image_paths: Optional explicit ordering of image paths.  When omitted,
            mapping insertion order is retained.

    Returns:
        The resolved output path.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = _prediction_rows(predictions, image_paths)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(row + "\n")
    return destination


def write_competition_predictions_from_probabilities(
    probabilities: np.ndarray,
    image_paths: Sequence[str],
    output_path: str | Path,
    class_index: Mapping[str, int] | None = None,
) -> Path:
    """Convert probability matrices into ILSVRC prediction rows.

    ``probabilities`` must have shape ``[num_images, num_classes]``.  If a
    class-index mapping is supplied, the mapped class names are written;
    otherwise contiguous class indices are written.
    """
    if probabilities.ndim != 2:
        raise ValueError(
            f"Expected probabilities with shape [N, C], got {probabilities.shape}."
        )
    if len(image_paths) != probabilities.shape[0]:
        raise ValueError("The number of image paths must match probability rows.")
    if probabilities.shape[1] < 5:
        raise ValueError("At least five classes are required for ILSVRC predictions.")

    top_indices = np.argsort(-probabilities, axis=1)[:, :5]
    if class_index is None:
        rows: dict[str, list[int]] = {
            str(path): [int(index) for index in row]
            for path, row in zip(image_paths, top_indices)
        }
    else:
        inverse = {int(index): name for name, index in class_index.items()}
        rows = {
            str(path): [inverse.get(int(index), str(int(index))) for index in row]
            for path, row in zip(image_paths, top_indices)
        }
    return write_competition_predictions(rows, output_path)


def save_class_index_file(
    class_index: Mapping[str, int],
    output_path: str | Path,
) -> Path:
    """Save an ILSVRC class-index mapping as JSON."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump({str(key): int(value) for key, value in class_index.items()}, handle, indent=2)
        handle.write("\n")
    return destination