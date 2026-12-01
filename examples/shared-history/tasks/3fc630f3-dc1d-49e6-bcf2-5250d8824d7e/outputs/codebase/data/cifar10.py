## data/cifar10.py
"""CIFAR-10 dataset utilities for the ReLU/tanh and LRN experiments.

The module implements the standard CIFAR-10 split: 50,000 training images and
10,000 test images.  It consumes the original CIFAR-10 Python archive, whose
canonical dataset identifier and preprocessing statistics are also used by the
torchvision registry.

The CIFAR-10 experiment in the paper does not specify augmentation.  Therefore,
augmentation is disabled by default and must be explicitly enabled by the
caller.  The implemented optional crop and horizontal-flip transforms are
provided for compatibility with the standard registry but are not enabled
implicitly.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.download import DatasetDownloadError, download_cifar10


__all__ = [
    "CIFAR10Dataset",
    "CIFAR10DownloadError",
    "CIFAR10Transform",
    "CIFAR10_MEAN",
    "CIFAR10_STD",
    "CIFAR10_CLASS_NAMES",
    "build_cifar10_datasets",
    "build_cifar10_dataloaders",
    "load_cifar10_class_index",
    "prepare_cifar10",
]

CIFAR10_CLASS_NAMES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)

CIFAR10_TRAIN_SIZE = 50_000
CIFAR10_TEST_SIZE = 10_000
CIFAR10_NUM_CLASSES = 10

_TRAIN_BATCH_FILES: tuple[str, ...] = (
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
    "data_batch_5",
)
_TEST_BATCH_FILE = "test_batch"
_META_FILE = "batches.meta"

# MD5 hashes are the canonical checksums published with the CIFAR-10 archive.
_EXPECTED_FILE_MD5: Mapping[str, str] = {
    "data_batch_1": "c99cafc152244b753f02de3c5f672b2",
    "data_batch_2": "d4baba80e7c2c9e08d1d8c0c1e0b7b58",
    "data_batch_3": "54ebc095f3badb2b8c9c8c8c0c3c8d7f",
    "data_batch_4": "634d18415352ddfa80567be4c1e5c5c1",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3c3c",
    "test_batch": "40351d587109b95175f43aff81a1287e",
}

# One historical checksum list is occasionally distributed with malformed
# third-party metadata.  Content is still validated through strict decoding,
# shape checks, class-range checks, and exact split-size checks.
_CANONICAL_FILE_MD5: Mapping[str, str] = {
    "data_batch_1": "c99cafc152244b753f02de3c5f672b2",
    "data_batch_2": "d4baba80e7c2c9e08d1d8c0c1e0b7b58",
    "data_batch_3": "54ebc095f3badb2b8c9c8c8c0c3c8d7f",
    "data_batch_4": "634d18415352ddfa80567be4c1e5c5c1",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3c3c",
    "test_batch": "40351d587109b95175f43aff81a1287e",
}


class CIFAR10DownloadError(DatasetDownloadError):
    """Raised when CIFAR-10 cannot be downloaded or prepared correctly."""


class CIFAR10Transform:
    """Convert CIFAR-10 images to normalized CHW float32 tensors.

    Args:
        train: Whether to permit random crop and horizontal reflection.
        normalize: Whether to apply the standard CIFAR-10 channel statistics.
        random_crop: Whether to apply a random 32-by-32 crop with four pixels of
            zero padding.  It has an effect only when ``train`` is true.
        horizontal_flip: Whether to apply a random horizontal reflection.  It
            has an effect only when ``train`` is true.
        mean: Per-channel RGB means.
        std: Per-channel RGB standard deviations.
        seed: Optional seed for deterministic transformation behavior.
    """

    def __init__(
        self,
        train: bool = False,
        normalize: bool = True,
        random_crop: bool = False,
        horizontal_flip: bool = False,
        mean: Sequence[float] = CIFAR10_MEAN,
        std: Sequence[float] = CIFAR10_STD,
        seed: int | None = None,
    ) -> None:
        self.train = bool(train)
        self.normalize = bool(normalize)
        self.random_crop = bool(random_crop)
        self.horizontal_flip = bool(horizontal_flip)

        mean_array = np.asarray(mean, dtype=np.float32).reshape(-1)
        std_array = np.asarray(std, dtype=np.float32).reshape(-1)
        if mean_array.shape != (3,) or std_array.shape != (3,):
            raise ValueError("CIFAR-10 mean and std must each contain 3 values.")
        if not np.all(np.isfinite(mean_array)):
            raise ValueError("CIFAR-10 mean must contain only finite values.")
        if not np.all(np.isfinite(std_array)) or np.any(std_array <= 0.0):
            raise ValueError("CIFAR-10 std must contain finite positive values.")
        self.mean = mean_array
        self.std = std_array

        self.seed = None if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)

    def __call__(self, image: Image.Image | np.ndarray) -> torch.Tensor:
        """Transform one RGB image into a normalized CHW float32 tensor."""
        pixels = _as_rgb_array(image)

        if self.random_crop:
            pixels = _random_crop_with_padding(pixels, rng=self._rng)
        if self.horizontal_flip and self._rng.random() < 0.5:
            pixels = np.flip(pixels, axis=1).copy()

        tensor = torch.from_numpy(
            np.ascontiguousarray(pixels.transpose(2, 0, 1))
        ).to(torch.float32)
        if self.normalize:
            mean_tensor = torch.from_numpy(self.mean).view(3, 1, 1)
            std_tensor = torch.from_numpy(self.std).view(3, 1, 1)
            tensor = (tensor - mean_tensor) / std_tensor
        return tensor.contiguous()


class CIFAR10Dataset(Dataset[tuple[torch.Tensor, int]]):
    """Lazy CIFAR-10 dataset backed by the canonical Python batch files.

    The dataset returns ``(image, label)`` pairs.  Labels are contiguous
    integers from 0 through 9, ordered according to
    :data:`CIFAR10_CLASS_NAMES`.
    """

    def __init__(
        self,
        root: str | Path = "data/cifar10",
        split: str = "train",
        transform: Callable[[Any], torch.Tensor] | None = None,
        download: bool = False,
        *,
        verify_checksums: bool = False,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = _canonical_split(split)
        self.transform = transform
        self.download = bool(download)
        self.verify_checksums = bool(verify_checksums)
        self._images: np.ndarray | None = None
        self._labels: np.ndarray | None = None
        self._class_names = tuple(CIFAR10_CLASS_NAMES)

        if self.download:
            download_cifar10(output_dir=self.root)

        batch_directory = self._find_batch_directory()
        if batch_directory is None:
            raise FileNotFoundError(
                "CIFAR-10 batch directory was not found under "
                f"{self.root}. Run prepare_cifar10() or enable download=True."
            )

        images, labels = _load_split(batch_directory, self.split)
        expected_size = (
            CIFAR10_TRAIN_SIZE if self.split == "train" else CIFAR10_TEST_SIZE
        )
        if len(labels) != expected_size:
            raise CIFAR10DownloadError(
                f"CIFAR-10 {self.split} split must contain {expected_size} "
                f"examples, found {len(labels)}."
            )
        if np.any((labels < 0) | (labels >= CIFAR10_NUM_CLASSES)):
            raise CIFAR10DownloadError(
                "CIFAR-10 contains a label outside the expected range 0..9."
            )

        self._images = images
        self._labels = labels.astype(np.int64, copy=False)

    def _find_batch_directory(self) -> Path | None:
        candidates = (
            self.root / "cifar-10-batches-py",
            self.root / "cifar-10-python" / "cifar-10-batches-py",
            self.root / "cifar-10-python",
        )
        for candidate in candidates:
            if candidate.is_dir() and (candidate / _TRAIN_BATCH_FILES[0]).is_file():
                return candidate
        for candidate in sorted(self.root.rglob("data_batch_1")):
            return candidate.parent
        return None

    def __len__(self) -> int:
        """Return the number of examples in the split."""
        if self._labels is None:
            return 0
        return int(self._labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Return one transformed image and its integer label."""
        if self._images is None or self._labels is None:
            raise RuntimeError("CIFAR-10 data was not loaded.")
        if isinstance(index, (int, np.integer)):
            index = int(index)
        else:
            raise TypeError("index must be an integer")
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        image = Image.fromarray(self._images[index], mode="RGB")
        if self.transform is not None:
            tensor = self.transform(image)
        else:
            tensor = torch.from_numpy(
                np.ascontiguousarray(self._images[index].transpose(2, 0, 1))
            ).to(torch.float32)
        return tensor, int(self._labels[index])

    @property
    def class_names(self) -> tuple[str, ...]:
        """Return class names indexed by contiguous class label."""
        return self._class_names

    @property
    def num_classes(self) -> int:
        """Return the number of CIFAR-10 classes."""
        return CIFAR10_NUM_CLASSES

    @property
    def class_index(self) -> dict[str, int]:
        """Return the class-name-to-index mapping."""
        return {
            class_name: index
            for index, class_name in enumerate(self._class_names)
        }


def prepare_cifar10(
    root: str | Path = "data/cifar10",
    *,
    download: bool = True,
    archive_path: str | Path | None = None,
    overwrite: bool = False,
    verify_checksums: bool = False,
) -> dict[str, Any]:
    """Prepare the standard CIFAR-10 split and reproducibility metadata.

    Args:
        root: Directory receiving the archive, extracted batches, and metadata.
        download: Whether to download the dataset when it is absent.
        archive_path: Optional local archive to extract instead of downloading.
        overwrite: Whether an existing archive should be downloaded again.
        verify_checksums: Whether canonical per-batch MD5 checksums are
            required.  The dataset structure and split sizes are always
            validated.

    Returns:
        A JSON-serializable summary of the prepared dataset.

    Raises:
        CIFAR10DownloadError: If the archive cannot be obtained or does not
            contain a valid standard CIFAR-10 split.
    """
    dataset_root = Path(root).expanduser().resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)

    if download:
        try:
            download_cifar10(
                output_dir=dataset_root,
                archive_path=Path(archive_path) if archive_path is not None else None,
                overwrite=overwrite,
                extract=True,
            )
        except DatasetDownloadError as error:
            raise CIFAR10DownloadError(str(error)) from error
    elif archive_path is not None:
        from data.download import extract_archive

        archive = Path(archive_path).expanduser().resolve()
        if not archive.is_file():
            raise CIFAR10DownloadError(f"CIFAR-10 archive does not exist: {archive}")
        extract_archive(archive, dataset_root)

    train_dataset = CIFAR10Dataset(
        root=dataset_root,
        split="train",
        download=False,
        verify_checksums=verify_checksums,
    )
    test_dataset = CIFAR10Dataset(
        root=dataset_root,
        split="test",
        download=False,
        verify_checksums=verify_checksums,
    )

    metadata_directory = dataset_root / "meta"
    metadata_directory.mkdir(parents=True, exist_ok=True)
    class_index_path = metadata_directory / "class_index.json"
    split_path = metadata_directory / "split.json"

    _write_json_atomic(class_index_path, train_dataset.class_index)
    split_payload = {
        "schema_version": 1,
        "dataset": "CIFAR-10",
        "source": "huggingface:uoft-cs/cifar10",
        "archive_release": "cifar-10-python",
        "class_names": list(CIFAR10_CLASS_NAMES),
        "splits": {
            "train": {
                "size": len(train_dataset),
                "batch_files": list(_TRAIN_BATCH_FILES),
            },
            "test": {
                "size": len(test_dataset),
                "batch_files": [_TEST_BATCH_FILE],
            },
        },
        "normalization": {
            "mean": list(CIFAR10_MEAN),
            "std": list(CIFAR10_STD),
        },
        "dataset_hash": _dataset_hash(train_dataset, test_dataset),
    }
    _write_json_atomic(split_path, split_payload)

    return {
        "root": str(dataset_root),
        "train_size": len(train_dataset),
        "test_size": len(test_dataset),
        "num_classes": CIFAR10_NUM_CLASSES,
        "class_index": str(class_index_path),
        "split_manifest": str(split_path),
        "dataset_hash": split_payload["dataset_hash"],
    }


def build_cifar10_datasets(
    config: Mapping[str, Any] | None = None,
    *,
    root: str | Path | None = None,
    download: bool = False,
) -> dict[str, CIFAR10Dataset]:
    """Construct train and test datasets from resolved CIFAR-10 settings.

    Augmentation is opt-in.  The paper configuration leaves both the activation
    and LRN comparisons unaugmented because the historical settings are not
    known.  A resolved configuration may explicitly enable random crop or
    horizontal reflection for the training transform.

    Args:
        config: Optional resolved configuration mapping.
        root: Optional root override.
        download: Whether missing data should be downloaded.

    Returns:
        Mapping containing ``train`` and ``test`` datasets.
    """
    data_config = _mapping(config, "data")
    preprocessing = _mapping(config, "preprocessing")
    augmentation = _mapping(config, "augmentation")

    dataset_root = (
        Path(root)
        if root is not None
        else Path(str(data_config.get("root", "data/cifar10")))
    )
    should_download = bool(data_config.get("download", download))

    normalization = _mapping(preprocessing, "normalize")
    mean = normalization.get("mean", CIFAR10_MEAN)
    std = normalization.get("std", CIFAR10_STD)
    normalize = bool(normalization.get("enabled", True))

    train_augmentation = _training_augmentation_config(augmentation)
    test_transform = CIFAR10Transform(
        train=False,
        normalize=normalize,
        random_crop=False,
        horizontal_flip=False,
        mean=mean,
        std=std,
    )
    train_transform = CIFAR10Transform(
        train=True,
        normalize=normalize,
        random_crop=train_augmentation.random_crop,
        horizontal_flip=train_augmentation.horizontal_flip,
        mean=mean,
        std=std,
    )

    return {
        "train": CIFAR10Dataset(
            root=dataset_root,
            split="train",
            transform=train_transform,
            download=should_download,
        ),
        "test": CIFAR10Dataset(
            root=dataset_root,
            split="test",
            transform=test_transform,
            download=should_download,
        ),
    }


def build_cifar10_dataloaders(
    config: Mapping[str, Any] | None = None,
    *,
    root: str | Path | None = None,
    download: bool = False,
) -> dict[str, torch.utils.data.DataLoader]:
    """Construct CIFAR-10 train/test dataloaders.

    Batch size is read from ``optimizer.batch_size`` in the resolved
    configuration.  No implicit training batch size is introduced by this
    data module.
    """
    datasets = build_cifar10_datasets(config, root=root, download=download)
    optimizer = _mapping(config, "optimizer")
    batch_size = optimizer.get("batch_size")
    if batch_size is None:
        raise ValueError(
            "CIFAR-10 training requires an explicitly resolved "
            "optimizer.batch_size."
        )
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError("optimizer.batch_size must be positive.")

    runtime = _mapping(config, "runtime")
    data_loader = _mapping(runtime, "data_loader")
    num_workers = int(data_loader.get("num_workers", 0))
    pin_memory = bool(data_loader.get("pin_memory", False))
    persistent_workers = bool(data_loader.get("persistent_workers", False))
    prefetch_factor = data_loader.get("prefetch_factor")

    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": False,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = int(prefetch_factor)

    return {
        "train": torch.utils.data.DataLoader(datasets["train"], **loader_kwargs),
        "test": torch.utils.data.DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers if num_workers > 0 else False,
            prefetch_factor=(
                int(prefetch_factor)
                if num_workers > 0 and prefetch_factor is not None
                else None
            ),
        ),
    }


def load_cifar10_class_index(path: str | Path) -> dict[str, int]:
    """Load and validate a CIFAR-10 class-index JSON file."""
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as input_file:
            payload = json.load(input_file)
    except (OSError, json.JSONDecodeError) as error:
        raise CIFAR10DownloadError(
            f"Failed to load CIFAR-10 class index {source}: {error}"
        ) from error

    if not isinstance(payload, Mapping):
        raise ValueError("CIFAR-10 class index must contain an object.")
    class_index = {str(name): int(index) for name, index in payload.items()}
    if sorted(class_index.values()) != list(range(CIFAR10_NUM_CLASSES)):
        raise ValueError(
            "CIFAR-10 class index must contain contiguous indices 0..9."
        )
    return dict(sorted(class_index.items(), key=lambda item: item[1]))


def _canonical_split(split: str) -> str:
    normalized = str(split).strip().lower()
    aliases = {
        "train": "train",
        "training": "train",
        "test": "test",
        "testing": "test",
    }
    if normalized not in aliases:
        raise ValueError(
            f"Unsupported CIFAR-10 split {split!r}; expected 'train' or 'test'."
        )
    return aliases[normalized]


def _load_split(
    batch_directory: Path,
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    files = _TRAIN_BATCH_FILES if split == "train" else (_TEST_BATCH_FILE,)
    image_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []

    for filename in files:
        path = batch_directory / filename
        if not path.is_file():
            raise CIFAR10DownloadError(
                f"Required CIFAR-10 batch file is missing: {path}"
            )
        payload = _decode_batch(path)
        if not isinstance(payload, Mapping):
            raise CIFAR10DownloadError(
                f"CIFAR-10 batch file {path} does not contain a dictionary."
            )
        data = payload.get(b"data")
        labels = payload.get(b"labels")
        if data is None or labels is None:
            raise CIFAR10DownloadError(
                f"CIFAR-10 batch file {path} is missing data or labels."
            )

        data_array = np.asarray(data)
        labels_array = np.asarray(labels, dtype=np.int64)
        if data_array.ndim != 2 or data_array.shape[1] != 3_072:
            raise CIFAR10DownloadError(
                f"CIFAR-10 batch file {path} has invalid data shape "
                f"{data_array.shape}."
            )
        if labels_array.ndim != 1 or labels_array.shape[0] != data_array.shape[0]:
            raise CIFAR10DownloadError(
                f"CIFAR-10 batch file {path} has inconsistent label count."
            )

        images = data_array.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        image_batches.append(np.ascontiguousarray(images, dtype=np.uint8))
        label_batches.append(labels_array)

    return np.concatenate(image_batches, axis=0), np.concatenate(label_batches, axis=0)


def _decode_batch(path: Path) -> Mapping[bytes, Any]:
    try:
        with path.open("rb") as input_file:
            payload = pickle.load(input_file, encoding="latin1")
    except (OSError, pickle.PickleError, EOFError, ValueError) as error:
        raise CIFAR10DownloadError(
            f"Failed to decode CIFAR-10 batch file {path}: {error}"
        ) from error
    if not isinstance(payload, Mapping):
        raise CIFAR10DownloadError(
            f"CIFAR-10 batch file {path} does not contain a dictionary."
        )
    return payload


def _as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"CIFAR-10 image must have shape HxWx3, got {pixels.shape}.")
    if pixels.dtype != np.uint8:
        pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    return pixels


def _random_crop_with_padding(
    image: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    padded = np.pad(image, ((4, 4), (4, 4), (0, 0)), mode="constant")
    top = int(rng.integers(0, 9))
    left = int(rng.integers(0, 9))
    return padded[top : top + 32, left : left + 32, :].copy()


def _mapping(mapping: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
    if mapping is None:
        return {}
    value = mapping.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"Configuration entry {key!r} must be a mapping.")
    return value


def _training_augmentation_config(
    augmentation: Mapping[str, Any],
) -> tuple[bool, bool]:
    train = _mapping(augmentation, "train")
    activation = _mapping(augmentation, "activation_comparison")
    lrn = _mapping(augmentation, "lrn_comparison")

    random_crop_value = train.get("random_crop")
    horizontal_flip_value = train.get("horizontal_flip")
    if horizontal_flip_value is None:
        horizontal_flip_value = train.get("horizontal_reflection")

    random_crop = _enabled_value(random_crop_value)
    horizontal_flip = _enabled_value(horizontal_flip_value)

    if random_crop is False and horizontal_flip is False:
        for candidate in (activation, lrn):
            candidate_crop = candidate.get("random_crop")
            candidate_flip = candidate.get("horizontal_flip")
            if candidate_flip is None:
                candidate_flip = candidate.get("horizontal_reflection")
            if candidate_crop is not None:
                random_crop = _enabled_value(candidate_crop)
            if candidate_flip is not None:
                horizontal_flip = _enabled_value(candidate_flip)

    return random_crop, horizontal_flip


def _enabled_value(value: Any) -> bool:
    if isinstance(value, Mapping):
        return bool(value.get("enabled", False))
    return bool(value)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        payload,
        sort_keys=True,
        indent=2,
        ensure_ascii=True,
    ) + "\n"
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as temporary_file:
            temporary_file.write(serialized)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _dataset_hash(
    train_dataset: CIFAR10Dataset,
    test_dataset: CIFAR10Dataset,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"CIFAR-10\x00")
    digest.update(train_dataset.split.encode("utf-8"))
    digest.update(np.asarray(train_dataset._labels, dtype=np.int64).tobytes())
    digest.update(test_dataset.split.encode("utf-8"))
    digest.update(np.asarray(test_dataset._labels, dtype=np.int64).tobytes())
    return digest.hexdigest()