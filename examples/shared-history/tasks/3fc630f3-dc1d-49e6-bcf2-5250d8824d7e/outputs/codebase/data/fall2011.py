## data/fall2011.py
"""Dataset support for the full ImageNet Fall 2011 pretraining release.

The Fall 2011 release is used as the 22,000-class pretraining corpus in the
paper.  This module deliberately does not invent a validation split: the paper
does not specify how pretraining examples were divided into training and
validation data.  Callers that require a holdout must construct an explicit
index subset and record that choice in their experiment configuration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from data.base import DatasetManifest, load_class_index, save_class_index
from data.imagenet import ImageNetDataset, ImageNetPretrainingView


DEFAULT_NUM_CLASSES = 22_000
DEFAULT_EXPECTED_IMAGES = 15_000_000
SOURCE_RELEASE = "imagenet_fall2011"
_SPLIT = "train"


def _dataset_root(config: Mapping[str, Any]) -> Path:
    """Resolve the Fall 2011 root from a resolved experiment configuration."""
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")

    data = config.get("data", {})
    if not isinstance(data, Mapping):
        raise TypeError("config['data'] must be a mapping.")

    fall2011 = data.get("fall2011", data)
    if not isinstance(fall2011, Mapping):
        raise TypeError("The Fall 2011 data configuration must be a mapping.")

    root = fall2011.get("root")
    if root is None:
        raise ValueError(
            "The resolved Fall 2011 configuration must provide data.root."
        )
    return Path(root)


def _class_index_path(config: Mapping[str, Any]) -> Path:
    """Resolve the canonical class-index path from a resolved configuration."""
    data = config.get("data", {})
    if not isinstance(data, Mapping):
        raise TypeError("config['data'] must be a mapping.")
    fall2011 = data.get("fall2011", data)
    if not isinstance(fall2011, Mapping):
        raise TypeError("The Fall 2011 data configuration must be a mapping.")

    path = fall2011.get("class_index_path")
    if path is None:
        raise ValueError(
            "The resolved Fall 2011 configuration must provide "
            "data.class_index_path."
        )
    return Path(path)


def _train_root(config: Mapping[str, Any]) -> Path:
    """Resolve the directory containing Fall 2011 class folders."""
    data = config.get("data", {})
    if not isinstance(data, Mapping):
        raise TypeError("config['data'] must be a mapping.")
    fall2011 = data.get("fall2011", data)
    if not isinstance(fall2011, Mapping):
        raise TypeError("The Fall 2011 data configuration must be a mapping.")

    train_dir = fall2011.get("train_dir")
    root = _dataset_root(config)
    if train_dir is None:
        return root
    return Path(train_dir)


def load_fall2011_class_index(path: str | Path) -> dict[str, int]:
    """Load and validate the Fall 2011 class-name to contiguous-index map.

    Args:
        path: JSON class-index file produced during dataset preparation.

    Returns:
        A new dictionary mapping class names or WNIDs to integer labels.

    Raises:
        FileNotFoundError: If the class-index file does not exist.
        ValueError: If labels are not contiguous integers starting at zero.
    """
    class_index = load_class_index(path)
    if not class_index:
        raise ValueError(f"Fall 2011 class index is empty: {path}")

    expected = set(range(len(class_index)))
    observed = set(class_index.values())
    if observed != expected:
        raise ValueError(
            "Fall 2011 class labels must be contiguous integers starting at 0."
        )
    return class_index


def save_fall2011_class_index(
    class_index: Mapping[str, int],
    path: str | Path,
) -> None:
    """Persist the canonical Fall 2011 class-index mapping.

    Args:
        class_index: Mapping from class name or WNID to contiguous label.
        path: Destination JSON path.
    """
    if not isinstance(class_index, Mapping):
        raise TypeError("class_index must be a mapping.")
    if len(set(class_index.values())) != len(class_index):
        raise ValueError("Class labels must be unique.")
    save_class_index(class_index, path)


class Fall2011Dataset(ImageNetDataset):
    """Full 22,000-class ImageNet Fall 2011 pretraining dataset.

    The public dataset is the complete pretraining corpus.  No validation or
    test split is inferred from directory names.
    """

    def __init__(
        self,
        root: str | Path,
        class_index: Mapping[str, int],
        transform: Any | None = None,
        *,
        expected_num_classes: int = DEFAULT_NUM_CLASSES,
        expected_num_images: int | None = None,
        source_release: str = SOURCE_RELEASE,
    ) -> None:
        """Initialize the Fall 2011 dataset.

        Args:
            root: Root directory containing class-organized image folders.
            class_index: Canonical class-name to integer-label mapping.
            transform: Optional callable applied to decoded RGB arrays.
            expected_num_classes: Required class count, normally 22,000.
            expected_num_images: Optional expected image count.  The release
                size in the paper is approximate, so validation is optional.
            source_release: Release identifier stored in dataset metadata.

        Raises:
            ValueError: If the class mapping size is inconsistent.
        """
        if len(class_index) != expected_num_classes:
            raise ValueError(
                f"Expected {expected_num_classes} Fall 2011 classes, "
                f"found {len(class_index)}."
            )
        super().__init__(
            root=root,
            class_index=class_index,
            split=_SPLIT,
            transform=transform,
            source_release=source_release,
        )

        if expected_num_images is not None and len(self.manifest) != expected_num_images:
            raise ValueError(
                f"Expected {expected_num_images} Fall 2011 images, "
                f"found {len(self.manifest)}."
            )

    @property
    def num_classes(self) -> int:
        """Return the number of classes in the release."""
        return len(self._class_index)


class Fall2011PretrainingView(ImageNetPretrainingView):
    """Explicit subset view over the complete Fall 2011 pretraining data.

    This class is used for an experiment-specific train/holdout partition.  It
    does not choose or silently create such a partition.
    """

    def __init__(
        self,
        base_dataset: Fall2011Dataset,
        indices: Sequence[int],
    ) -> None:
        """Initialize a view over selected dataset indices."""
        if not isinstance(base_dataset, Fall2011Dataset):
            raise TypeError("base_dataset must be a Fall2011Dataset.")
        super().__init__(base_dataset=base_dataset, indices=indices)


def build_fall2011_dataset(
    config: Mapping[str, Any],
    *,
    transform: Any | None = None,
    require_approximate_size: bool = False,
) -> Fall2011Dataset:
    """Build the Fall 2011 dataset from a resolved configuration.

    Args:
        config: Resolved experiment configuration.
        transform: Optional image transform.
        require_approximate_size: If true, require the configured expected
            image count.  Because the paper's 15-million count is approximate,
            the default is false.

    Returns:
        The configured Fall 2011 pretraining dataset.
    """
    class_index = load_fall2011_class_index(_class_index_path(config))
    expected_images: int | None = None
    if require_approximate_size:
        data = config.get("data", {})
        if not isinstance(data, Mapping):
            raise TypeError("config['data'] must be a mapping.")
        fall2011 = data.get("fall2011", data)
        if not isinstance(fall2011, Mapping):
            raise TypeError("The Fall 2011 data configuration must be a mapping.")
        value = fall2011.get("expected_train_size")
        if value is not None:
            expected_images = int(value)

    return Fall2011Dataset(
        root=_train_root(config),
        class_index=class_index,
        transform=transform,
        expected_num_classes=DEFAULT_NUM_CLASSES,
        expected_num_images=expected_images,
    )


def build_fall2011_pretraining_view(
    base_dataset: Fall2011Dataset,
    indices: Sequence[int],
) -> Fall2011PretrainingView:
    """Construct an explicit checkpoint-compatible Fall 2011 subset view."""
    return Fall2011PretrainingView(base_dataset=base_dataset, indices=indices)


def split_fall2011_indices(
    num_examples: int,
    train_indices: Sequence[int],
    validation_indices: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Validate an externally supplied pretraining split.

    The paper does not specify the split.  This helper therefore only checks
    an explicit split supplied by the caller; it does not select one.

    Args:
        num_examples: Number of examples in the complete release.
        train_indices: Explicit pretraining indices.
        validation_indices: Explicit holdout indices.

    Returns:
        Copies of the train and validation index lists.

    Raises:
        ValueError: If indices are invalid, duplicated across splits, or do
            not cover the complete release.
    """
    if num_examples < 0:
        raise ValueError("num_examples must be non-negative.")
    train = [int(index) for index in train_indices]
    validation = [int(index) for index in validation_indices]

    for index in train + validation:
        if index < 0 or index >= num_examples:
            raise ValueError(f"Dataset index is out of range: {index}")
    if len(set(train)) != len(train):
        raise ValueError("Training indices contain duplicates.")
    if len(set(validation)) != len(validation):
        raise ValueError("Validation indices contain duplicates.")

    overlap = set(train).intersection(validation)
    if overlap:
        raise ValueError("Pretraining and validation splits must be disjoint.")
    if len(train) + len(validation) != num_examples:
        raise ValueError(
            "The explicit pretraining split must cover every Fall 2011 image."
        )
    return train, validation


def validate_fall2011_release(
    dataset: Fall2011Dataset,
    *,
    expected_num_classes: int = DEFAULT_NUM_CLASSES,
    expected_num_images: int | None = None,
) -> dict[str, Any]:
    """Return validation statistics for a Fall 2011 release.

    Args:
        dataset: Dataset to inspect.
        expected_num_classes: Required number of classes.
        expected_num_images: Optional exact expected image count.

    Returns:
        A JSON-serializable validation report.
    """
    observed_classes = len(dataset.class_index)
    observed_images = len(dataset.manifest)
    if observed_classes != expected_num_classes:
        raise ValueError(
            f"Expected {expected_num_classes} classes, observed {observed_classes}."
        )
    if expected_num_images is not None and observed_images != expected_num_images:
        raise ValueError(
            f"Expected {expected_num_images} images, observed {observed_images}."
        )

    return {
        "dataset": "fall2011",
        "source_release": dataset.source_release,
        "actual_classes": observed_classes,
        "actual_images": observed_images,
        "expected_classes": expected_num_classes,
        "expected_images": expected_num_images,
        "validation_split": None,
    }


def load_fall2011_manifest(path: str | Path) -> DatasetManifest:
    """Load and verify a serialized Fall 2011 manifest."""
    manifest = DatasetManifest.load(path)
    if manifest.source_release != SOURCE_RELEASE:
        raise ValueError(
            f"Expected source release {SOURCE_RELEASE!r}, "
            f"found {manifest.source_release!r}."
        )
    return manifest


def write_fall2011_metadata(
    path: str | Path,
    *,
    dataset: Fall2011Dataset,
    class_index_path: str | Path,
    manifest_path: str | Path | None = None,
) -> None:
    """Write a compact metadata record for the prepared release.

    Args:
        path: Destination JSON path.
        dataset: Prepared Fall 2011 dataset.
        class_index_path: Canonical class-index artifact.
        manifest_path: Optional serialized manifest artifact.
    """
    metadata = validate_fall2011_release(dataset)
    metadata["class_index_path"] = str(class_index_path)
    metadata["manifest_path"] = None if manifest_path is None else str(manifest_path)
    metadata["paper_approximate_images"] = DEFAULT_EXPECTED_IMAGES
    metadata["paper_num_classes"] = DEFAULT_NUM_CLASSES

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )