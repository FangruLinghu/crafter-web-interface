## data/base.py
"""Shared image dataset interfaces and paper-faithful preprocessing utilities."""

import abc
import io
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np
from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset, Sampler

if TYPE_CHECKING:
    from data.augmentation import AugmentationPipeline


ImageFile.LOAD_TRUNCATED_IMAGES = True


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SHORT_SIDE = 256
CROP_SIZE = 224
CENTERED_SIZE = 256


@dataclass
class PreprocessConfig:
    """Configuration for deterministic ImageNet-style preprocessing.

    The paper resizes the shorter image side to 256 pixels, center-crops a
    256-by-256 region, and subtracts the training-set mean. Standard-deviation
    normalization is disabled by default because it is not part of the paper's
    preprocessing.
    """

    short_side: int = 256
    center_size: int = 256
    crop_size: int = 224
    mean: Optional[Tuple[float, float, float]] = None
    std: Optional[Tuple[float, float, float]] = None
    to_rgb: bool = True
    interpolation: str = "bilinear"
    normalize_mean: bool = True
    normalize_std: bool = False

    def __post_init__(self) -> None:
        """Validate dimensions and resolve the requested PIL resampling filter."""
        if self.short_side <= 0:
            raise ValueError(f"short_side must be positive, got {self.short_side}.")
        if self.center_size <= 0:
            raise ValueError(
                f"center_size must be positive, got {self.center_size}."
            )
        if self.crop_size <= 0:
            raise ValueError(f"crop_size must be positive, got {self.crop_size}.")
        if self.crop_size > self.center_size:
            raise ValueError(
                "crop_size must not exceed center_size; "
                f"got crop_size={self.crop_size} and center_size={self.center_size}."
            )

        filters: Dict[str, int] = {
            "nearest": Image.Resampling.NEAREST,
            "bilinear": Image.Resampling.BILINEAR,
            "bicubic": Image.Resampling.BICUBIC,
            "lanczos": Image.Resampling.LANCZOS,
            "hamming": Image.Resampling.HAMMING,
            "box": Image.Resampling.BOX,
        }
        interpolation_key = self.interpolation.lower()
        if interpolation_key not in filters:
            supported = ", ".join(sorted(filters))
            raise ValueError(
                f"Unsupported interpolation {self.interpolation!r}. "
                f"Supported values are: {supported}."
            )
        self.resampling_filter = filters[interpolation_key]


@dataclass
class SampleMeta:
    """Metadata associated with an image sample."""

    index: int
    path: str
    label: int
    class_name: str
    dataset: str
    split: str


class BaseImageDataset(Dataset):
    """Abstract base class for image datasets with sample metadata."""

    def __init__(
        self,
        samples: Sequence[SampleMeta],
        config: PreprocessConfig,
        mean: Optional[np.ndarray] = None,
        transform: Optional[Callable] = None,
        augment: bool = False,
        augmentation: Optional["AugmentationPipeline"] = None,
    ) -> None:
        if not samples:
            raise ValueError("samples must contain at least one SampleMeta instance.")

        self.samples: List[SampleMeta] = list(samples)
        self.config = config
        self.transform = transform
        self.augment = augment
        self.augmentation = augmentation
        self.mean = self._validate_channel_vector(mean, name="mean")
        self.std = self._validate_channel_vector(config.std, name="std")

        labels = sorted({sample.label for sample in self.samples})
        names_by_label: Dict[int, str] = {}
        for sample in self.samples:
            previous = names_by_label.setdefault(sample.label, sample.class_name)
            if previous != sample.class_name:
                raise ValueError(
                    "All samples with the same label must have the same class name; "
                    f"label {sample.label} has both {previous!r} and "
                    f"{sample.class_name!r}."
                )
        self._class_names: List[str] = [names_by_label[label] for label in labels]

    @staticmethod
    def _validate_channel_vector(
        value: Optional[np.ndarray], name: str
    ) -> Optional[np.ndarray]:
        if value is None:
            return None
        array = np.asarray(value, dtype=np.float32)
        if array.shape != (3,):
            raise ValueError(
                f"{name} must have shape (3,) in RGB order, got {array.shape}."
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values.")
        return array.copy()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, SampleMeta]:
        meta = self.samples[index]
        image = load_image(meta.path)

        if self.augment and self.augmentation is not None:
            centered = center_crop_resize(image, self.config)
            augmented = self.augmentation(centered)
            if isinstance(augmented, Image.Image):
                array = np.asarray(augmented, dtype=np.float32)
            else:
                array = np.asarray(augmented, dtype=np.float32)
            if array.ndim != 3 or array.shape[2] != 3:
                raise ValueError(
                    "Augmentation must return an RGB image shaped [H, W, 3], "
                    f"got {array.shape}."
                )
        else:
            array = center_crop_resize(image, self.config)

        tensor = to_tensor(
            array,
            mean=self.mean if self.config.normalize_mean else None,
            std=self.std if self.config.normalize_std else None,
        )
        if self.transform is not None:
            tensor = self.transform(tensor)
        return tensor, int(meta.label), meta

    @property
    def num_classes(self) -> int:
        return len(self._class_names)

    @property
    def class_names(self) -> List[str]:
        return list(self._class_names)

    @property
    def class_to_idx(self) -> Dict[str, int]:
        return {
            class_name: index
            for index, class_name in enumerate(self._class_names)
        }

    def set_mean(self, mean: np.ndarray) -> None:
        """Set the training-set mean used for optional mean subtraction."""
        self.mean = self._validate_channel_vector(mean, name="mean")

    def get_mean(self) -> Optional[np.ndarray]:
        """Return a copy of the current training mean."""
        if self.mean is None:
            return None
        return self.mean.copy()

    def raw_image(self, index: int) -> np.ndarray:
        """Return the deterministic centered raw RGB image for a sample.

        Subclasses may override this method. The base implementation performs
        the paper's shorter-side resize and centered 256-by-256 crop.
        """
        meta = self.samples[index]
        return center_crop_resize(load_image(meta.path), self.config)


def load_image(path: str) -> Image.Image:
    """Load an image from disk and convert it to RGB."""
    with Image.open(path) as image:
        return image.convert("RGB")


def resize_short_side(
    image: Image.Image,
    short_side: int = 256,
    interpolation: str = "bilinear",
) -> Image.Image:
    """Resize an image so its shorter side has the requested length."""
    if short_side <= 0:
        raise ValueError(f"short_side must be positive, got {short_side}.")

    filters: Dict[str, int] = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
        "hamming": Image.Resampling.HAMMING,
        "box": Image.Resampling.BOX,
    }
    interpolation_key = interpolation.lower()
    if interpolation_key not in filters:
        supported = ", ".join(sorted(filters))
        raise ValueError(
            f"Unsupported interpolation {interpolation!r}. "
            f"Supported values are: {supported}."
        )

    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Image must have positive dimensions, got {image.size}.")

    scale = short_side / min(width, height)
    new_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    return image.resize(new_size, resample=filters[interpolation_key])


def center_crop(image: Image.Image, size: int = 256) -> Image.Image:
    """Center-crop an image, adding black padding when necessary."""
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}.")

    width, height = image.size
    left = (width - size) // 2
    top = (height - size) // 2
    right = left + size
    bottom = top + size

    cropped = image.crop((left, top, right, bottom))
    pad_left = max(0, -left)
    pad_top = max(0, -top)
    pad_right = max(0, width - right)
    pad_bottom = max(0, height - bottom)

    if pad_left or pad_top or pad_right or pad_bottom:
        padded = Image.new(
            mode=image.mode,
            size=(size, size),
            color=(0, 0, 0) if image.mode == "RGB" else 0,
        )
        padded.paste(cropped, (pad_left, pad_top))
        return padded
    return cropped


def center_crop_resize(
    image: Image.Image, config: PreprocessConfig
) -> np.ndarray:
    """Resize the shorter side, center-crop, and return a float32 RGB array."""
    resized = resize_short_side(
        image,
        short_side=config.short_side,
        interpolation=config.interpolation,
    )
    cropped = center_crop(resized, config.center_size)
    return np.asarray(cropped, dtype=np.float32)


def random_crop_from(
    image: np.ndarray,
    crop_size: int = 224,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Extract a uniformly positioned random square crop."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            f"image must have shape [H, W, 3], got {array.shape}."
        )
    if crop_size <= 0:
        raise ValueError(f"crop_size must be positive, got {crop_size}.")
    if array.shape[0] < crop_size or array.shape[1] < crop_size:
        raise ValueError(
            f"image shape {array.shape[:2]} is smaller than crop_size={crop_size}."
        )

    generator = rng if rng is not None else np.random.default_rng()
    top = int(generator.integers(0, array.shape[0] - crop_size + 1))
    left = int(generator.integers(0, array.shape[1] - crop_size + 1))
    return np.array(
        array[top : top + crop_size, left : left + crop_size],
        dtype=np.float32,
        copy=True,
    )


def horizontal_flip(image: np.ndarray) -> np.ndarray:
    """Return a horizontally reflected copy of an RGB array."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            f"image must have shape [H, W, 3], got {array.shape}."
        )
    return np.array(array[:, ::-1, :], dtype=np.float32, copy=True)


def five_test_patches(
    image: np.ndarray, crop_size: int = 224
) -> List[np.ndarray]:
    """Extract the four corner crops and center crop in canonical order."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            f"image must have shape [H, W, 3], got {array.shape}."
        )
    if crop_size <= 0:
        raise ValueError(f"crop_size must be positive, got {crop_size}.")
    if array.shape[0] < crop_size or array.shape[1] < crop_size:
        raise ValueError(
            f"image shape {array.shape[:2]} is smaller than crop_size={crop_size}."
        )

    vertical_offset = array.shape[0] - crop_size
    horizontal_offset = array.shape[1] - crop_size
    center_top = vertical_offset // 2
    center_left = horizontal_offset // 2
    coordinates = (
        (0, 0),
        (0, horizontal_offset),
        (vertical_offset, 0),
        (vertical_offset, horizontal_offset),
        (center_top, center_left),
    )

    patches: List[np.ndarray] = []
    for top, left in coordinates:
        patches.append(
            np.array(
                array[top : top + crop_size, left : left + crop_size],
                dtype=np.float32,
                copy=True,
            )
        )
    return patches


def ten_test_patches(
    image: np.ndarray, crop_size: int = 224
) -> List[np.ndarray]:
    """Extract five test crops followed by their horizontal reflections."""
    patches = five_test_patches(image, crop_size=crop_size)
    return patches + [horizontal_flip(patch) for patch in patches]


def to_tensor(
    image: np.ndarray,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> torch.Tensor:
    """Convert an RGB array to a float32 CHW tensor and normalize it."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            f"image must have shape [H, W, 3], got {array.shape}."
        )

    tensor = torch.from_numpy(np.array(array, copy=True) / 255.0)
    tensor = tensor.permute(2, 0, 1).contiguous()

    if mean is not None:
        mean_array = np.asarray(mean, dtype=np.float32)
        if mean_array.shape != (3,):
            raise ValueError(
                f"mean must have shape (3,), got {mean_array.shape}."
            )
        mean_tensor = torch.from_numpy(mean_array.copy()).view(3, 1, 1)
        tensor = tensor - mean_tensor

    if std is not None:
        std_array = np.asarray(std, dtype=np.float32)
        if std_array.shape != (3,):
            raise ValueError(
                f"std must have shape (3,), got {std_array.shape}."
            )
        if np.any(std_array == 0.0):
            raise ValueError("std entries must be non-zero.")
        std_tensor = torch.from_numpy(std_array.copy()).view(3, 1, 1)
        tensor = tensor / std_tensor

    return tensor.float()


def collate_with_meta(
    batch: Sequence[Tuple[torch.Tensor, int, SampleMeta]],
) -> Tuple[torch.Tensor, torch.Tensor, List[SampleMeta]]:
    """Collate tensors and labels while preserving sample metadata."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    images = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.as_tensor(
        [int(item[1]) for item in batch],
        dtype=torch.int64,
    )
    metadata = [item[2] for item in batch]
    return images, labels, metadata