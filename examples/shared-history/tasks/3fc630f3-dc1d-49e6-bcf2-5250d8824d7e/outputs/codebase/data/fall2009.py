## data/fall2009.py
"""ImageNet Fall 2009 dataset utilities.

The Fall 2009 release does not provide an official train/test partition.  This
module therefore materializes the paper's deterministic 50/50 partition over
all discovered images.  The partition is based on a stable hash of each
image's relative path, and the two subsets are exactly balanced in image
count when the requested fraction is 0.5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from data.base import SampleMetadata, load_class_index, save_class_index
from data.imagenet import ImageNetDataset


_DEFAULT_DATASET_NAME = "imagenet_fall2009"
_DEFAULT_CLASS_COUNT = 10_184
_DEFAULT_SPLIT = 0.5
_DEFAULT_SEED = 0
_DEFAULT_EXTENSIONS = (".jpeg", ".jpg", ".png")


def _stable_rank(path: Path, root: Path, seed: int) -> str:
    """Return a stable, seed-dependent ordering key for an image path."""
    try:
        relative = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        relative = path.name
    payload = f"{seed}:{relative}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def discover_fall2009_samples(
    root: str | Path,
    *,
    split: float = _DEFAULT_SPLIT,
    seed: int = _DEFAULT_SEED,
    class_index: Mapping[str, int] | None = None,
    class_index_path: str | Path | None = None,
    extensions: Sequence[str] = _DEFAULT_EXTENSIONS,
) -> tuple[list[SampleMetadata], dict[str, int]]:
    """Discover and deterministically partition Fall 2009 samples.

    Args:
        root: Directory containing the Fall 2009 class directories.
        split: Fraction of images assigned to the training partition.
        seed: Seed used for the stable path ordering.
        class_index: Optional class-name to class-index mapping.
        class_index_path: Optional path containing a saved class index.
        extensions: Accepted image file extensions.

    Returns:
        A tuple containing the training samples and the class mapping.

    Raises:
        FileNotFoundError: If the dataset root does not exist.
        ValueError: If the split fraction is invalid or no images are found.
    """
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Fall 2009 dataset root does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Fall 2009 dataset root is not a directory: {root_path}")
    if not 0.0 < split < 1.0:
        raise ValueError(f"Split fraction must be between 0 and 1, got {split}.")

    if class_index is None and class_index_path is not None:
        class_index_path = Path(class_index_path)
        if class_index_path.exists():
            class_index = load_class_index(class_index_path)

    if class_index is None:
        class_names = sorted(path.name for path in root_path.iterdir() if path.is_dir())
        if not class_names:
            raise ValueError(f"No class directories were found below {root_path}.")
        class_index = {name: index for index, name in enumerate(class_names)}

    class_names = set(class_index)
    samples: list[SampleMetadata] = []
    for class_path in sorted(path for path in root_path.iterdir() if path.is_dir()):
        if class_path.name not in class_names:
            continue
        for image_path in sorted(class_path.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in extensions:
                continue
            samples.append(
                SampleMetadata(
                    image_id=image_path.relative_to(root_path).as_posix(),
                    image_path=str(image_path),
                    label=int(class_index[class_path.name]),
                    class_name=class_path.name,
                    split="train",
                    source_release="imagenet_fall2009",
                )
            )

    if not samples:
        raise ValueError(f"No Fall 2009 images were found below {root_path}.")

    samples.sort(
        key=lambda sample: _stable_rank(
            Path(sample.image_path), root_path, int(seed)
        )
    )
    train_count = max(1, min(len(samples) - 1, int(round(len(samples) * split))))
    return samples[:train_count], dict(class_index)


class Fall2009Dataset(ImageNetDataset):
    """ImageNet Fall 2009 dataset with a deterministic 50/50 partition.

    The partition is materialized independently for the ``train`` and ``test``
    views.  Both views use the same ordering and therefore contain disjoint
    image subsets.  The class mapping is shared by the two views.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        *,
        train_fraction: float = _DEFAULT_SPLIT,
        seed: int = _DEFAULT_SEED,
        class_index: Mapping[str, int] | None = None,
        class_index_path: str | Path | None = None,
        extensions: Sequence[str] = _DEFAULT_EXTENSIONS,
    ) -> None:
        normalized_split = str(split).lower()
        if normalized_split in {"val", "validation"}:
            normalized_split = "test"
        if normalized_split not in {"train", "test"}:
            raise ValueError(
                f"Fall 2009 supports only 'train' or 'test' splits, got {split!r}."
            )

        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"Fall 2009 dataset root does not exist: {root_path}")

        if class_index is None and class_index_path is not None:
            candidate = Path(class_index_path)
            if candidate.exists():
                class_index = load_class_index(candidate)
        if class_index is None:
            class_names = sorted(path.name for path in root_path.iterdir() if path.is_dir())
            if not class_names:
                raise ValueError(f"No class directories were found below {root_path}.")
            class_index = {name: index for index, name in enumerate(class_names)}

        super().__init__(
            root=root_path,
            class_index=class_index,
            split=normalized_split,
            transform=None,
            source_release="imagenet_fall2009",
            extensions=extensions,
        )

        ordered_samples = sorted(
            self.manifest.samples,
            key=lambda sample: _stable_rank(
                Path(sample.image_path), root_path, int(seed)
            ),
        )
        train_count = max(
            1,
            min(len(ordered_samples) - 1, int(round(len(ordered_samples) * train_fraction))),
        )
        selected = (
            ordered_samples[:train_count]
            if normalized_split == "train"
            else ordered_samples[train_count:]
        )
        self._selected_samples = tuple(selected)
        self._selected_indices = {
            sample.image_id: index for index, sample in enumerate(ordered_samples)
        }

    def __len__(self) -> int:
        return len(self._selected_samples)

    def __getitem__(self, index: int):
        sample = self._selected_samples[index]
        original_index = self._selected_indices[sample.image_id]
        return super().__getitem__(original_index)

    @property
    def split(self) -> str:
        """Return the canonical Fall 2009 split name."""
        return str(self._split)

    @property
    def selected_samples(self) -> tuple[SampleMetadata, ...]:
        """Return the immutable sample tuple assigned to this split."""
        return self._selected_samples


def build_fall2009_dataset(
    root: str | Path,
    split: str = "train",
    *,
    train_fraction: float = _DEFAULT_SPLIT,
    seed: int = _DEFAULT_SEED,
    class_index: Mapping[str, int] | None = None,
    class_index_path: str | Path | None = None,
    extensions: Sequence[str] = _DEFAULT_EXTENSIONS,
) -> Fall2009Dataset:
    """Construct a Fall 2009 dataset view."""
    return Fall2009Dataset(
        root=root,
        split=split,
        train_fraction=train_fraction,
        seed=seed,
        class_index=class_index,
        class_index_path=class_index_path,
        extensions=extensions,
    )


def _write_manifest(
    dataset: Fall2009Dataset,
    output_path: str | Path,
    *,
    seed: int,
    train_fraction: float,
) -> None:
    """Write a JSON manifest describing a materialized Fall 2009 split."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "imagenet_fall2009",
        "split": dataset.split,
        "seed": int(seed),
        "train_fraction": float(train_fraction),
        "num_classes": len(dataset.class_index),
        "num_images": len(dataset),
        "class_index": dataset.class_index,
        "images": [
            {
                "image_id": sample.image_id,
                "image_path": sample.image_path,
                "label": sample.label,
                "class_name": sample.class_name,
            }
            for sample in dataset.selected_samples
        ],
    }
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for Fall 2009 preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare the deterministic ImageNet Fall 2009 split."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data") / _DEFAULT_DATASET_NAME,
        help="Root directory of the Fall 2009 release.",
    )
    parser.add_argument(
        "--split",
        type=float,
        default=_DEFAULT_SPLIT,
        help="Fraction of images assigned to training (the remainder is test).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=_DEFAULT_SEED,
        help="Seed used to construct the deterministic partition.",
    )
    parser.add_argument(
        "--class-index",
        type=Path,
        default=None,
        help="Optional class-index JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / _DEFAULT_DATASET_NAME / "splits",
        help="Directory where train/test manifests are written.",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=list(_DEFAULT_EXTENSIONS),
        help="Accepted image extensions.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Materialize and write the Fall 2009 train/test manifests."""
    args = build_parser().parse_args(argv)
    class_index = load_class_index(args.class_index) if args.class_index else None
    for split in ("train", "test"):
        dataset = build_fall2009_dataset(
            root=args.root,
            split=split,
            train_fraction=args.split,
            seed=args.seed,
            class_index=class_index,
            class_index_path=args.class_index,
            extensions=tuple(args.extensions),
        )
        _write_manifest(
            dataset,
            args.output_dir / f"{split}.json",
            seed=args.seed,
            train_fraction=args.split,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())