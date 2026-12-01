## data/imagenet.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image

from data.base import (
    DatasetManifest,
    ImageDataset,
    SampleMetadata,
    discover_directory_samples,
    load_class_index,
    save_class_index,
)
from data.augmentation import PCAParameters, TrainingAugmentation
from data.preprocess import (
    center_crop,
    resize_shorter_side,
    subtract_channel_mean,
    to_chw_float32,
)


_DEFAULT_EXTENSIONS = (".jpeg", ".jpg", ".png")
_DEFAULT_RESIZE_SHORT_SIDE = 256
_DEFAULT_CROP_SIZE = 256
_DEFAULT_IMAGE_SIZE = 224
_DEFAULT_PCA_ALPHA_STD = 0.1


def _data_section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the data section while supporting a data-only mapping."""
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")
    section = config.get("data", config)
    if not isinstance(section, Mapping):
        raise TypeError("The data configuration section must be a mapping.")
    return section


def _augmentation_section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    data = _data_section(config)
    section = data.get("augment", data.get("augmentation", {}))
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        raise TypeError("The augmentation configuration section must be a mapping.")
    return section


def _enabled(
    section: Mapping[str, Any],
    names: Sequence[str],
    default: bool,
) -> bool:
    for name in names:
        if name not in section:
            continue
        value = section[name]
        if isinstance(value, Mapping):
            if "enabled" in value:
                return bool(value["enabled"])
            continue
        return bool(value)
    return default


def _interpolation(config: Mapping[str, Any]) -> str | int:
    data = _data_section(config)
    value = data.get("interpolation", data.get("resize_interpolation"))
    if value is None:
        raise ValueError(
            "The resolved data configuration must specify the resize "
            "interpolation."
        )
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise TypeError("The resize interpolation must be a string or integer.")
    return value


def _mean_array(mean: Sequence[float] | np.ndarray) -> np.ndarray:
    values = np.asarray(mean, dtype=np.float32)
    if values.shape != (3,):
        raise ValueError(f"Expected a channel mean with shape [3], got {values.shape}.")
    if not np.all(np.isfinite(values)):
        raise ValueError("The channel mean must contain only finite values.")
    return values


def decode_rgb(path: str | Path) -> np.ndarray:
    """Decode an image as an H x W x 3 uint8 RGB array."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8).copy()


def apply_training_preprocess(
    image: np.ndarray,
    config: Mapping[str, Any],
    mean: np.ndarray,
    pca: Any | None = None,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Apply the paper's complete online ImageNet training transform.

    The operations are performed in the required order: shorter-side resize,
    centered 256 x 256 crop, random 224 x 224 crop, horizontal reflection,
    one global-PCA perturbation, mean subtraction, and CHW float32 conversion.
    """
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"Expected an RGB image with shape [H, W, 3], got {pixels.shape}.")

    data = _data_section(config)
    augment = _augmentation_section(config)
    resize_size = int(
        data.get(
            "resize_short_side",
            data.get("resize_size", _DEFAULT_RESIZE_SHORT_SIDE),
        )
    )
    crop_size = int(data.get("crop_size", _DEFAULT_CROP_SIZE))
    image_size = int(data.get("image_size", _DEFAULT_IMAGE_SIZE))
    random_crop_enabled = _enabled(augment, ("random_crop",), True)
    horizontal_flip_enabled = _enabled(
        augment,
        ("horizontal_flip", "horizontal_reflection"),
        True,
    )
    pca_enabled = _enabled(augment, ("pca", "pca_color"), True)
    alpha_std = float(
        augment.get("pca_alpha_std", data.get("pca_alpha_std", _DEFAULT_PCA_ALPHA_STD))
    )
    interpolation = _interpolation(config)
    channel_mean = _mean_array(mean)

    generator = rng if rng is not None else np.random.default_rng()
    resized = resize_shorter_side(
        pixels,
        size=resize_size,
        interpolation=interpolation,
    )
    centered = center_crop(resized, size=crop_size)

    if random_crop_enabled:
        maximum = crop_size - image_size
        top = int(generator.integers(0, maximum + 1))
        left = int(generator.integers(0, maximum + 1))
    else:
        top = (crop_size - image_size) // 2
        left = (crop_size - image_size) // 2
    augmented = centered[top : top + image_size, left : left + image_size, :].copy()

    if horizontal_flip_enabled and generator.random() < 0.5:
        augmented = np.flip(augmented, axis=1).copy()

    augmented = np.asarray(augmented, dtype=np.float32)
    if pca is not None and pca_enabled:
        alpha = generator.normal(loc=0.0, scale=alpha_std, size=3)
        perturbation = np.asarray(pca.perturbation(alpha), dtype=np.float32)
        augmented = augmented + perturbation.reshape(1, 1, 3)

    augmented = subtract_channel_mean(augmented, channel_mean)
    return to_chw_float32(augmented)


def build_train_transform(
    config: Mapping[str, Any],
    mean: Sequence[float] | np.ndarray,
    pca: Any | None,
) -> Callable[[np.ndarray], torch.Tensor]:
    """Construct the worker-side training transform."""
    data = _data_section(config)
    augment = _augmentation_section(config)
    return TrainingAugmentation(
        crop_size=int(data.get("image_size", _DEFAULT_IMAGE_SIZE)),
        random_crop=_enabled(augment, ("random_crop",), True),
        horizontal_flip=_enabled(
            augment,
            ("horizontal_flip", "horizontal_reflection"),
            True,
        ),
        pca=pca if _enabled(augment, ("pca", "pca_color"), True) else None,
        pca_alpha_std=float(
            augment.get(
                "pca_alpha_std",
                data.get("pca_alpha_std", _DEFAULT_PCA_ALPHA_STD),
            )
        ),
        interpolation=_interpolation(config),
        mean=_mean_array(mean),
    )


def build_eval_transform(
    config: Mapping[str, Any],
    mean: Sequence[float] | np.ndarray,
) -> Callable[[np.ndarray], torch.Tensor]:
    """Construct the deterministic centered-image evaluation transform.

    Evaluation returns a centered 256 x 256 tensor. Ten-patch extraction is
    intentionally performed later by the inference layer so that the same
    centered image can be used by all patch-prediction modes.
    """
    data = _data_section(config)
    resize_size = int(
        data.get(
            "resize_short_side",
            data.get("resize_size", _DEFAULT_RESIZE_SHORT_SIDE),
        )
    )
    crop_size = int(data.get("crop_size", _DEFAULT_CROP_SIZE))
    interpolation = _interpolation(config)
    channel_mean = _mean_array(mean)

    def transform(image: np.ndarray) -> torch.Tensor:
        resized = resize_shorter_side(
            image,
            size=resize_size,
            interpolation=interpolation,
        )
        centered = center_crop(resized, size=crop_size)
        normalized = subtract_channel_mean(centered, channel_mean)
        return to_chw_float32(normalized)

    return transform


class ImageNetDataset(ImageDataset):
    """Directory-structured ImageNet-family dataset."""

    def __init__(
        self,
        root: str | Path,
        class_index: Mapping[str, int],
        split: str,
        transform: Callable | None = None,
        source_release: str = "imagenet",
        extensions: Sequence[str] = (".jpeg", ".jpg", ".png"),
    ) -> None:
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"ImageNet root does not exist: {root_path}")
        if not root_path.is_dir():
            raise NotADirectoryError(f"ImageNet root is not a directory: {root_path}")
        if not isinstance(class_index, Mapping):
            raise TypeError("class_index must be a mapping.")

        self._class_index = dict(class_index)
        self._source_release = str(source_release)
        self._split = str(split)
        self.manifest = discover_directory_samples(
            root=root_path,
            class_index=self._class_index,
            split=self._split,
            source_release=self._source_release,
            extensions=extensions,
        )
        super().__init__(manifest=self.manifest, transform=transform)

    @property
    def class_index(self) -> dict[str, int]:
        """Return a copy of the canonical class-name mapping."""
        return dict(self._class_index)

    @property
    def source_release(self) -> str:
        """Return the source release identifier."""
        return self._source_release

    @property
    def split(self) -> str:
        """Return the dataset split identifier."""
        return self._split


class ImageNetManifestBuilder:
    """Build deterministic ImageNet manifests and class mappings."""

    def __init__(
        self,
        root: str | Path,
        class_index_path: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"ImageNet root does not exist: {self.root}")
        if not self.root.is_dir():
            raise NotADirectoryError(f"ImageNet root is not a directory: {self.root}")
        self.class_index_path = Path(class_index_path) if class_index_path else None
        self._class_index: dict[str, int] | None = None
        if self.class_index_path is not None and self.class_index_path.exists():
            self._class_index = load_class_index(self.class_index_path)

    def _split_root(self, split: str) -> Path:
        split_path = self.root / split
        if split_path.is_dir():
            return split_path
        return self.root

    def _discover_class_names(self, root: Path) -> list[str]:
        names = [path.name for path in root.iterdir() if path.is_dir()]
        if not names:
            raise ValueError(f"No class directories were found below {root}.")
        return sorted(names)

    def build(self, split: str, source_release: str) -> DatasetManifest:
        """Discover and construct a deterministic manifest."""
        split_root = self._split_root(split)
        if self._class_index is None:
            class_names = self._discover_class_names(split_root)
            self._class_index = {
                class_name: index
                for index, class_name in enumerate(class_names)
            }

        return discover_directory_samples(
            root=split_root,
            class_index=self._class_index,
            split=split,
            source_release=source_release,
            extensions=_DEFAULT_EXTENSIONS,
        )

    def save_class_index(self, path: str | Path) -> None:
        """Save the canonical class mapping."""
        if self._class_index is None:
            raise ValueError("Build the manifest before saving the class index.")
        save_class_index(self._class_index, path)

    def validate(
        self,
        expected_classes: int | None = None,
        expected_images: int | None = None,
    ) -> dict[str, Any]:
        """Return observed class and image counts and missing-resource details."""
        if self._class_index is None:
            raise ValueError("Build the manifest before validating it.")

        manifest = discover_directory_samples(
            root=self._split_root("train"),
            class_index=self._class_index,
            split="train",
            source_release="imagenet",
            extensions=_DEFAULT_EXTENSIONS,
        )
        observed_classes = set(manifest.class_index)
        missing_classes = sorted(set(self._class_index) - observed_classes)
        missing_files = [
            sample.image_id
            for sample in manifest.iter_samples()
            if not Path(sample.image_path).exists()
        ]
        image_count = len(manifest.samples)
        class_count = len(self._class_index)

        if expected_classes is not None and class_count != expected_classes:
            raise ValueError(
                f"Expected {expected_classes} classes, observed {class_count}."
            )
        if expected_images is not None and image_count != expected_images:
            raise ValueError(
                f"Expected {expected_images} images, observed {image_count}."
            )

        return {
            "actual_classes": class_count,
            "actual_images": image_count,
            "missing_classes": missing_classes,
            "duplicate_ids": [],
            "missing_files": missing_files,
        }


class ImageNetPretrainingView:
    """Checkpoint-compatible view over a selected subset of ImageNet samples."""

    def __init__(
        self,
        base_dataset: ImageNetDataset,
        indices: Sequence[int],
    ) -> None:
        if not isinstance(base_dataset, ImageNetDataset):
            raise TypeError("base_dataset must be an ImageNetDataset.")
        self.base_dataset = base_dataset
        self.indices = [int(index) for index in indices]
        for index in self.indices:
            if index < 0 or index >= len(base_dataset):
                raise IndexError(index)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.base_dataset[self.indices[index]]


def build_image_net_manifest(
    root: str | Path,
    split: str,
    source_release: str,
    class_index_path: str | Path | None = None,
) -> DatasetManifest:
    """Construct a deterministic ImageNet manifest and save its class index."""
    builder = ImageNetManifestBuilder(
        root=root,
        class_index_path=class_index_path,
    )
    manifest = builder.build(split=split, source_release=source_release)
    if class_index_path is not None:
        builder.save_class_index(class_index_path)
    return manifest


def load_image_net_manifest(path: str | Path) -> DatasetManifest:
    """Load a manifest and verify its stored hash."""
    return DatasetManifest.load(path)