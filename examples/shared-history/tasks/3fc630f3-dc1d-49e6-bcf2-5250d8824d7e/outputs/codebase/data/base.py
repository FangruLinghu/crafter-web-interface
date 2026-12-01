## data/base.py
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SampleMetadata:
    """Immutable metadata associated with one image."""

    image_id: str
    image_path: str
    class_index: int
    class_name: str
    split: str
    source_release: str

    def __init__(
        self,
        image_id: str,
        image_path: str,
        class_index: int,
        class_name: str,
        split: str,
        source_release: str,
    ) -> None:
        if not isinstance(class_index, (int, np.integer)):
            raise TypeError("class_index must be an integer")
        if int(class_index) < 0:
            raise ValueError("class_index must be non-negative")

        object.__setattr__(self, "image_id", str(image_id))
        object.__setattr__(self, "image_path", str(image_path))
        object.__setattr__(self, "class_index", int(class_index))
        object.__setattr__(self, "class_name", str(class_name))
        object.__setattr__(self, "split", str(split))
        object.__setattr__(self, "source_release", str(source_release))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the metadata."""
        return {
            "image_id": self.image_id,
            "image_path": self.image_path,
            "class_index": self.class_index,
            "class_name": self.class_name,
            "split": self.split,
            "source_release": self.source_release,
        }


class DatasetManifest:
    """Versioned, deterministic manifest of dataset samples."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        samples: Sequence[SampleMetadata],
        class_index: Mapping[str, int],
        split: str,
        source_release: str,
    ) -> None:
        if not isinstance(class_index, Mapping):
            raise TypeError("class_index must be a mapping")

        normalized_class_index: dict[str, int] = {}
        for class_name, index in class_index.items():
            name = str(class_name)
            if not isinstance(index, (int, np.integer)):
                raise TypeError(f"Class index for {name!r} must be an integer")
            index = int(index)
            if index < 0:
                raise ValueError(f"Class index for {name!r} must be non-negative")
            normalized_class_index[name] = index

        if not normalized_class_index:
            raise ValueError("class_index must contain at least one class")

        expected_indices = set(range(len(normalized_class_index)))
        actual_indices = set(normalized_class_index.values())
        if actual_indices != expected_indices:
            raise ValueError(
                "class_index must contain contiguous zero-based indices "
                f"0..{len(normalized_class_index) - 1}"
            )

        normalized_samples = [SampleMetadata(**sample.to_dict()) for sample in samples]
        normalized_samples.sort(key=stable_sample_sort_key)

        image_ids = [sample.image_id for sample in normalized_samples]
        if len(image_ids) != len(set(image_ids)):
            duplicates = sorted(
                image_id
                for image_id in set(image_ids)
                if image_ids.count(image_id) > 1
            )
            raise ValueError(f"Duplicate image_id values: {duplicates}")

        for sample in normalized_samples:
            if sample.class_name not in normalized_class_index:
                raise ValueError(
                    f"Class {sample.class_name!r} for sample {sample.image_id!r} "
                    "is absent from class_index"
                )
            expected_index = normalized_class_index[sample.class_name]
            if sample.class_index != expected_index:
                raise ValueError(
                    f"Sample {sample.image_id!r} has class index "
                    f"{sample.class_index}, expected {expected_index}"
                )
            if not 0 <= sample.class_index < len(normalized_class_index):
                raise ValueError(
                    f"Class index for sample {sample.image_id!r} is outside "
                    f"[0, {len(normalized_class_index)})"
                )

        self._samples = tuple(normalized_samples)
        self._class_index = dict(
            sorted(normalized_class_index.items(), key=lambda item: (item[1], item[0]))
        )
        self._class_names = tuple(
            name for name, _ in sorted(
                normalized_class_index.items(), key=lambda item: (item[1], item[0])
            )
        )
        self._split = str(split)
        self._source_release = str(source_release)
        self._manifest_hash = hash_manifest(
            self._samples,
            self._class_index,
            self._source_release,
            self._split,
        )

    @property
    def samples(self) -> list[SampleMetadata]:
        """Return a copy of the immutable, ordered sample list."""
        return list(self._samples)

    @property
    def class_index(self) -> dict[str, int]:
        """Return a copy of the canonical class-name-to-index mapping."""
        return dict(self._class_index)

    @property
    def class_names(self) -> list[str]:
        """Return class names sorted by their contiguous class index."""
        return list(self._class_names)

    @property
    def num_classes(self) -> int:
        """Return the number of mapped classes."""
        return len(self._class_index)

    @property
    def manifest_hash(self) -> str:
        """Return the SHA-256 hash of the normalized manifest."""
        return self._manifest_hash

    @property
    def split(self) -> str:
        """Return the manifest split name."""
        return self._split

    @property
    def source_release(self) -> str:
        """Return the dataset release identifier."""
        return self._source_release

    def iter_samples(self) -> Iterator[SampleMetadata]:
        """Iterate over samples in deterministic manifest order."""
        yield from self._samples

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the manifest."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "release": self._source_release,
            "split": self._split,
            "class_mapping": self.class_index,
            "samples": [sample.to_dict() for sample in self._samples],
            "hash": self._manifest_hash,
        }

    def save(self, path: str | Path) -> None:
        """Atomically write the manifest to a JSON file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            self.to_dict(),
            sort_keys=True,
            indent=2,
            separators=(",", ": "),
        )

        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        try:
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as temporary_file:
                temporary_file.write(payload)
                temporary_file.write("\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_name, destination)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise

    @classmethod
    def load(cls, path: str | Path) -> "DatasetManifest":
        """Load a manifest and verify its stored hash."""
        source = Path(path)
        with source.open("r", encoding="utf-8") as input_file:
            payload = json.load(input_file)

        if not isinstance(payload, Mapping):
            raise ValueError("Manifest JSON must contain an object")
        schema_version = payload.get("schema_version")
        if schema_version != cls.SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported manifest schema version: {schema_version!r}"
            )

        class_mapping = payload.get("class_mapping")
        sample_records = payload.get("samples")
        if not isinstance(class_mapping, Mapping):
            raise ValueError("Manifest class_mapping must be an object")
        if not isinstance(sample_records, list):
            raise ValueError("Manifest samples must be a list")

        samples = [
            SampleMetadata(
                image_id=record["image_id"],
                image_path=record["image_path"],
                class_index=record["class_index"],
                class_name=record["class_name"],
                split=record["split"],
                source_release=record["source_release"],
            )
            for record in sample_records
        ]
        manifest = cls(
            samples=samples,
            class_index=class_mapping,
            split=str(payload["split"]),
            source_release=str(payload["release"]),
        )

        stored_hash = payload.get("hash")
        if not isinstance(stored_hash, str):
            raise ValueError("Manifest hash must be a string")
        if stored_hash != manifest.manifest_hash:
            raise ValueError(
                "Manifest hash verification failed: "
                f"stored {stored_hash!r}, computed {manifest.manifest_hash!r}"
            )
        return manifest


class ImageDataset(Dataset):
    """Dataset that lazily decodes images described by a manifest."""

    def __init__(
        self,
        manifest: DatasetManifest,
        transform: Any | None,
        loader: Any | None = None,
    ) -> None:
        if not isinstance(manifest, DatasetManifest):
            raise TypeError("manifest must be a DatasetManifest")
        if transform is not None and not callable(transform):
            raise TypeError("transform must be callable or None")
        if loader is not None and not callable(loader):
            raise TypeError("loader must be callable or None")

        self.manifest = manifest
        self.transform = transform
        self.loader = loader if loader is not None else _default_image_loader

    def __len__(self) -> int:
        return len(self.manifest.samples)

    def _decode(self, metadata: SampleMetadata) -> Any:
        try:
            image = self.loader(metadata.image_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to decode image {metadata.image_id!r} "
                f"at {metadata.image_path!r}"
            ) from exc

        if isinstance(image, Image.Image):
            image = image.convert("RGB")
        elif isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(
                    f"Image {metadata.image_id!r} must have shape HxWx3, "
                    f"got {image.shape}"
                )
        else:
            raise TypeError(
                f"Loader for image {metadata.image_id!r} returned "
                f"unsupported type {type(image)!r}"
            )
        return image

    def __getitem__(self, index: int) -> tuple[Any, int, SampleMetadata]:
        metadata = self.get_metadata(index)
        image = self._decode(metadata)
        if self.transform is not None:
            image = self.transform(image)
        return image, metadata.class_index, metadata

    def get_metadata(self, index: int) -> SampleMetadata:
        """Return metadata for one sample without decoding its image."""
        if isinstance(index, (int, np.integer)):
            index = int(index)
        else:
            raise TypeError("index must be an integer")
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return self.manifest.samples[index]


class TransformDataset(ImageDataset):
    """Stable dataset interface for transformed training/evaluation data."""

    def __init__(
        self,
        manifest: DatasetManifest,
        transform: Any | None,
        loader: Any | None = None,
    ) -> None:
        super().__init__(manifest=manifest, transform=transform, loader=loader)

    def __getitem__(self, index: int) -> tuple[Any, int, SampleMetadata]:
        metadata = self.get_metadata(index)
        image = self._decode(metadata)
        if self.transform is not None:
            image = self.transform(image)
        return image, metadata.class_index, metadata


class UnlabeledImageDataset(Dataset):
    """Dataset for competition test images with sentinel targets."""

    def __init__(
        self,
        manifest: DatasetManifest,
        transform: Any | None,
        loader: Any | None = None,
    ) -> None:
        if not isinstance(manifest, DatasetManifest):
            raise TypeError("manifest must be a DatasetManifest")
        if transform is not None and not callable(transform):
            raise TypeError("transform must be callable or None")
        if loader is not None and not callable(loader):
            raise TypeError("loader must be callable or None")

        self.manifest = manifest
        self.transform = transform
        self.loader = loader if loader is not None else _default_image_loader

    def __len__(self) -> int:
        return len(self.manifest.samples)

    def get_metadata(self, index: int) -> SampleMetadata:
        """Return metadata for one sample without decoding its image."""
        if isinstance(index, (int, np.integer)):
            index = int(index)
        else:
            raise TypeError("index must be an integer")
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return self.manifest.samples[index]

    def __getitem__(self, index: int) -> tuple[Any, int, SampleMetadata]:
        metadata = self.get_metadata(index)
        try:
            image = self.loader(metadata.image_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to decode image {metadata.image_id!r} "
                f"at {metadata.image_path!r}"
            ) from exc

        if isinstance(image, Image.Image):
            image = image.convert("RGB")
        elif isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(
                    f"Image {metadata.image_id!r} must have shape HxWx3, "
                    f"got {image.shape}"
                )
        else:
            raise TypeError(
                f"Loader for image {metadata.image_id!r} returned "
                f"unsupported type {type(image)!r}"
            )

        if self.transform is not None:
            image = self.transform(image)
        return image, -1, metadata


def stable_sample_sort_key(sample: SampleMetadata) -> tuple[str, int, str]:
    """Return a stable deterministic ordering key for a sample."""
    return (str(sample.image_id), int(sample.class_index), str(sample.image_path))


def build_class_index(class_names: Sequence[str]) -> dict[str, int]:
    """Assign contiguous class indices in sorted class-name order."""
    normalized_names = [str(class_name) for class_name in class_names]
    if not normalized_names:
        raise ValueError("class_names must not be empty")
    if len(set(normalized_names)) != len(normalized_names):
        raise ValueError("class_names must contain unique names")
    return {
        class_name: index
        for index, class_name in enumerate(sorted(normalized_names))
    }


def hash_manifest(
    samples: Sequence[SampleMetadata],
    class_index: Mapping[str, int],
    source_release: str,
    split: str,
) -> str:
    """Compute the SHA-256 hash of the normalized manifest."""
    normalized_class_index = {
        str(class_name): int(index)
        for class_name, index in class_index.items()
    }
    normalized_samples = sorted(
        [SampleMetadata(**sample.to_dict()) for sample in samples],
        key=stable_sample_sort_key,
    )

    canonical_payload = {
        "release": str(source_release),
        "split": str(split),
        "class_mapping": dict(
            sorted(normalized_class_index.items(), key=lambda item: (item[1], item[0]))
        ),
        "samples": [
            [
                sample.image_id,
                sample.image_path,
                sample.class_index,
            ]
            for sample in normalized_samples
        ],
    }
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def discover_directory_samples(
    root: str | Path,
    class_index: Mapping[str, int],
    split: str,
    source_release: str,
    extensions: Sequence[str] = (".jpeg", ".jpg", ".png", ".bmp"),
) -> DatasetManifest:
    """Discover samples in a root/class-name/image-file directory layout."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {root_path}")

    normalized_extensions = {
        str(extension).lower()
        if str(extension).startswith(".")
        else f".{str(extension).lower()}"
        for extension in extensions
    }

    samples: list[SampleMetadata] = []
    class_directories = sorted(
        (path for path in root_path.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    )
    for class_directory in class_directories:
        class_name = class_directory.name
        if class_name not in class_index:
            continue
        class_number = int(class_index[class_name])

        image_paths = sorted(
            (
                path
                for path in class_directory.iterdir()
                if path.is_file() and path.suffix.lower() in normalized_extensions
            ),
            key=lambda path: path.name,
        )
        for image_path in image_paths:
            relative_path = image_path.relative_to(root_path).as_posix()
            samples.append(
                SampleMetadata(
                    image_id=relative_path,
                    image_path=str(image_path),
                    class_index=class_number,
                    class_name=class_name,
                    split=str(split),
                    source_release=str(source_release),
                )
            )

    return DatasetManifest(
        samples=samples,
        class_index=class_index,
        split=split,
        source_release=source_release,
    )


def save_class_index(class_index: Mapping[str, int], path: str | Path) -> None:
    """Atomically save a validated class mapping as JSON."""
    normalized = {
        str(class_name): int(index)
        for class_name, index in class_index.items()
    }
    if not normalized:
        raise ValueError("class_index must not be empty")
    if sorted(normalized.values()) != list(range(len(normalized))):
        raise ValueError("class_index must contain contiguous zero-based indices")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(normalized, sort_keys=True, indent=2) + "\n"

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as temporary_file:
            temporary_file.write(payload)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def load_class_index(path: str | Path) -> dict[str, int]:
    """Load and validate a class-name-to-index JSON mapping."""
    source = Path(path)
    with source.open("r", encoding="utf-8") as input_file:
        payload = json.load(input_file)

    if not isinstance(payload, Mapping):
        raise ValueError("Class-index JSON must contain an object")

    class_index: dict[str, int] = {}
    for class_name, index in payload.items():
        if not isinstance(index, (int, np.integer)):
            raise TypeError(f"Class index for {class_name!r} must be an integer")
        class_index[str(class_name)] = int(index)

    if not class_index:
        raise ValueError("Class-index mapping must not be empty")
    if sorted(class_index.values()) != list(range(len(class_index))):
        raise ValueError("Class-index mapping must contain contiguous zero-based indices")
    return dict(sorted(class_index.items(), key=lambda item: (item[1], item[0])))


def validate_manifest(manifest: DatasetManifest) -> None:
    """Validate manifest labels, class coverage, IDs, and referenced paths."""
    if not isinstance(manifest, DatasetManifest):
        raise TypeError("manifest must be a DatasetManifest")

    class_index = manifest.class_index
    class_names = set(class_index)
    observed_classes: set[str] = set()
    image_ids: set[str] = set()
    missing_files: list[tuple[str, str]] = []

    for sample in manifest.iter_samples():
        if sample.image_id in image_ids:
            raise ValueError(f"Duplicate image_id: {sample.image_id!r}")
        image_ids.add(sample.image_id)

        if sample.class_name not in class_names:
            raise ValueError(
                f"Sample {sample.image_id!r} refers to unknown class "
                f"{sample.class_name!r}"
            )
        observed_classes.add(sample.class_name)

        expected_index = class_index[sample.class_name]
        if sample.class_index != expected_index:
            raise ValueError(
                f"Sample {sample.image_id!r} has class index {sample.class_index}, "
                f"expected {expected_index}"
            )
        if not 0 <= sample.class_index < manifest.num_classes:
            raise ValueError(
                f"Sample {sample.image_id!r} has out-of-range class index "
                f"{sample.class_index}"
            )

        if not Path(sample.image_path).exists():
            missing_files.append((sample.image_id, sample.image_path))

    missing_classes = sorted(class_names - observed_classes)
    if missing_classes:
        raise ValueError(f"Manifest has no samples for classes: {missing_classes}")

    if missing_files:
        details = "\n".join(
            f"  {image_id}: {image_path}" for image_id, image_path in missing_files
        )
        raise FileNotFoundError(f"Manifest contains missing image files:\n{details}")


def _default_image_loader(path: str | Path) -> Image.Image:
    """Decode an image as RGB using Pillow."""
    with Image.open(path) as image:
        return image.convert("RGB")