## data/preprocess.py
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


_RESAMPLE_ALIASES: dict[str, int] = {
    "nearest": Image.Resampling.NEAREST,
    "nearest_neighbor": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "linear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "cubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
    "box": Image.Resampling.BOX,
    "hamming": Image.Resampling.HAMMING,
}


def _resolve_interpolation(interpolation: str | int | None) -> int:
    """Resolve a configured Pillow interpolation to a Pillow resampling value."""
    if interpolation is None:
        return Image.Resampling.BICUBIC
    if isinstance(interpolation, int):
        try:
            Image.Resampling(interpolation)
        except ValueError as exc:
            raise ValueError(f"Unsupported Pillow interpolation value: {interpolation}") from exc
        return interpolation
    if isinstance(interpolation, str):
        key = interpolation.strip().lower().replace("-", "_").replace(" ", "_")
        if key in _RESAMPLE_ALIASES:
            return _RESAMPLE_ALIASES[key]
        if key.startswith("resampling."):
            key = key.removeprefix("resampling.")
        if key in _RESAMPLE_ALIASES:
            return _RESAMPLE_ALIASES[key]
    raise ValueError(f"Unsupported interpolation: {interpolation!r}")


def _validate_rgb_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected a NumPy image, received {type(image).__name__}.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "Expected an H x W x 3 RGB image, "
            f"received shape {image.shape}."
        )
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError("Image dimensions must be positive.")
    return image


def _validate_mean(mean: Sequence[float] | np.ndarray) -> np.ndarray:
    values = np.asarray(mean, dtype=np.float32)
    if values.shape != (3,):
        raise ValueError(
            f"Expected a channel mean with shape [3], received {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("Channel mean must contain only finite values.")
    return values


def resize_shorter_side(
    image: np.ndarray,
    size: int = 256,
    interpolation: str | int | None = None,
) -> np.ndarray:
    """Resize an RGB image so its shorter side has length ``size``.

    The target height and width are computed independently using the scale
    factor ``size / min(height, width)`` and integer rounding, as specified by
    the paper's preprocessing procedure.
    """
    image = _validate_rgb_image(image)
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError(f"Resize size must be a positive integer, received {size!r}.")

    height, width = image.shape[:2]
    scale = float(size) / float(min(height, width))
    target_height = max(1, int(round(height * scale)))
    target_width = max(1, int(round(width * scale)))

    resampling = _resolve_interpolation(interpolation)
    pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
    resized = pil_image.resize((target_width, target_height), resample=resampling)
    return np.asarray(resized, dtype=np.uint8).copy()


def center_crop(image: np.ndarray, size: int = 256) -> np.ndarray:
    """Return the centered square crop of an RGB image."""
    image = _validate_rgb_image(image)
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError(f"Crop size must be a positive integer, received {size!r}.")

    height, width = image.shape[:2]
    if height < size or width < size:
        raise ValueError(
            f"Cannot crop a {size} x {size} region from an image with shape "
            f"{image.shape}."
        )

    top = (height - size) // 2
    left = (width - size) // 2
    return image[top : top + size, left : left + size, :].copy()


def subtract_channel_mean(
    image: np.ndarray,
    mean: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Subtract a per-channel RGB mean from an HWC image."""
    image = _validate_rgb_image(image)
    channel_mean = _validate_mean(mean)
    return np.asarray(image, dtype=np.float32) - channel_mean.reshape(1, 1, 3)


def to_chw_float32(image: np.ndarray) -> torch.Tensor:
    """Convert an HWC RGB image to a contiguous CHW float32 tensor."""
    image = _validate_rgb_image(image)
    tensor = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1)
    return tensor.contiguous()


def extract_five_patches(
    image: np.ndarray,
    patch_size: int = 224,
) -> list[np.ndarray]:
    """Extract the four corner patches and center patch from a 256 x 256 image.

    For the paper configuration, the source is exactly 256 x 256 and the
    returned coordinates are:

    * top-left:     (0:224, 0:224)
    * top-right:    (0:224, 32:256)
    * bottom-left:  (32:256, 0:224)
    * bottom-right: (32:256, 32:256)
    * center:       (16:240, 16:240)
    """
    image = _validate_rgb_image(image)
    if not isinstance(patch_size, int) or isinstance(patch_size, bool):
        raise ValueError("Patch size must be an integer.")
    if patch_size < 1:
        raise ValueError("Patch size must be positive.")

    height, width = image.shape[:2]
    if height != 256 or width != 256:
        raise ValueError(
            "Five-patch extraction expects an exactly 256 x 256 centered image, "
            f"received shape {image.shape}."
        )
    if patch_size > 256:
        raise ValueError("Patch size cannot exceed 256 pixels.")

    offset = 256 - patch_size
    center_offset = offset // 2
    top = 0
    left = 0
    right = offset
    bottom = offset

    coordinates = (
        (top, left),
        (top, right),
        (bottom, left),
        (bottom, right),
        (center_offset, center_offset),
    )
    return [
        image[y : y + patch_size, x : x + patch_size, :].copy()
        for y, x in coordinates
    ]


def extract_ten_patches(
    image: np.ndarray,
    patch_size: int = 224,
) -> torch.Tensor:
    """Return five spatial patches and their horizontal reflections.

    The returned tensor has shape ``[10, 3, patch_size, patch_size]`` and is
    a contiguous float32 tensor.
    """
    patches = extract_five_patches(image, patch_size=patch_size)
    reflected = [patch[:, ::-1, :].copy() for patch in patches]
    all_patches = patches + reflected
    stacked = np.stack(all_patches, axis=0)
    return to_chw_float32(stacked)


def _data_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    section = config.get("data")
    if section is None:
        return config
    if not isinstance(section, Mapping):
        raise TypeError("The 'data' configuration section must be a mapping.")
    return section


def _config_value(
    config: Mapping[str, Any],
    names: Sequence[str],
    default: Any,
) -> Any:
    data = _data_config(config)
    for name in names:
        if name in data:
            return data[name]
        if name in config:
            return config[name]
    return default


def _interpolation_from_config(config: Mapping[str, Any]) -> str | int | None:
    value = _config_value(config, ("interpolation", "resize_interpolation"), None)
    if value is None:
        raise ValueError(
            "Image resize interpolation is required in the resolved data "
            "configuration."
        )
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise TypeError("The configured resize interpolation must be a string or integer.")
    return value


def _mean_from_config(config: Mapping[str, Any], mean: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate an explicitly supplied mean against configuration when present."""
    values = _validate_mean(mean)
    configured = _config_value(config, ("mean", "channel_mean"), None)
    if configured is not None:
        configured_values = _validate_mean(configured)
        if not np.array_equal(values, configured_values):
            raise ValueError(
                "The supplied channel mean differs from the configured mean."
            )
    return values


class ImagePreprocessor:
    """Resize, center-crop, mean-subtract, and convert an RGB image."""

    def __init__(
        self,
        resize_short_side: int = 256,
        crop_size: int = 256,
        interpolation: str | int | None = None,
        mean: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        if not isinstance(resize_short_side, int) or isinstance(
            resize_short_side, bool
        ):
            raise TypeError("resize_short_side must be an integer.")
        if not isinstance(crop_size, int) or isinstance(crop_size, bool):
            raise TypeError("crop_size must be an integer.")
        if resize_short_side < 1:
            raise ValueError("resize_short_side must be positive.")
        if crop_size < 1:
            raise ValueError("crop_size must be positive.")

        self.resize_short_side = resize_short_side
        self.crop_size = crop_size
        self.interpolation = interpolation
        self._resampling = _resolve_interpolation(interpolation)
        self.mean = (
            np.zeros(3, dtype=np.float32)
            if mean is None
            else _validate_mean(mean).copy()
        )

    def resize(self, image: np.ndarray) -> np.ndarray:
        """Resize an RGB image so its shorter side equals the configured size."""
        image = _validate_rgb_image(image)
        height, width = image.shape[:2]
        scale = float(self.resize_short_side) / float(min(height, width))
        target_height = max(1, int(round(height * scale)))
        target_width = max(1, int(round(width * scale)))

        pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
        resized = pil_image.resize(
            (target_width, target_height),
            resample=self._resampling,
        )
        return np.asarray(resized, dtype=np.uint8).copy()

    def center_crop(self, image: np.ndarray) -> np.ndarray:
        """Return the configured centered square crop."""
        return center_crop(image, size=self.crop_size)

    def subtract_mean(self, image: np.ndarray) -> np.ndarray:
        """Subtract the configured per-channel mean from an HWC image."""
        return subtract_channel_mean(image, self.mean)

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        """Return a contiguous float32 CHW tensor."""
        resized = self.resize(image)
        cropped = self.center_crop(resized)
        normalized = self.subtract_mean(cropped)
        return to_chw_float32(normalized)


class FivePatchExtractor:
    """Extract the paper's ten test-time views from a centered 256 x 256 image."""

    def __init__(self, crop_size: int = 224) -> None:
        if not isinstance(crop_size, int) or isinstance(crop_size, bool):
            raise TypeError("crop_size must be an integer.")
        if crop_size < 1:
            raise ValueError("crop_size must be positive.")
        self.crop_size = crop_size

    def extract_unnormalized(self, image: np.ndarray) -> np.ndarray:
        """Return ten HWC views before mean subtraction."""
        patches = extract_five_patches(image, patch_size=self.crop_size)
        reflected = [patch[:, ::-1, :].copy() for patch in patches]
        return np.stack(patches + reflected, axis=0)

    def extract(self, image: np.ndarray) -> torch.Tensor:
        """Return ten unnormalized views with shape [10, 3, C, C]."""
        return to_chw_float32(self.extract_unnormalized(image))


def build_preprocess_transform(
    config: Mapping[str, Any],
    mean: Sequence[float] | np.ndarray,
) -> Callable[[np.ndarray], torch.Tensor]:
    """Construct the deterministic resize, crop, and mean-subtraction transform."""
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")

    crop_size = int(_config_value(config, ("crop_size",), 256))
    resize_size = int(
        _config_value(
            config,
            ("resize_short_side", "resize_size", "short_side"),
            crop_size,
        )
    )
    interpolation = _interpolation_from_config(config)
    channel_mean = _mean_from_config(config, mean)
    preprocessor = ImagePreprocessor(
        resize_short_side=resize_size,
        crop_size=crop_size,
        interpolation=interpolation,
        mean=channel_mean,
    )
    return preprocessor


def build_test_patch_transform(
    config: Mapping[str, Any],
    mean: Sequence[float] | np.ndarray,
) -> Callable[[np.ndarray], torch.Tensor]:
    """Construct the ten-view evaluation transform.

    The transform resizes and center-crops the source image, subtracts the
    training-set channel mean, extracts the five spatial patches and their
    horizontal reflections, and returns a tensor shaped
    ``[10, 3, 224, 224]``.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")

    crop_size = int(_config_value(config, ("crop_size",), 256))
    resize_size = int(
        _config_value(
            config,
            ("resize_short_side", "resize_size", "short_side"),
            crop_size,
        )
    )
    patch_size = int(_config_value(config, ("image_size", "patch_size"), 224))
    interpolation = _interpolation_from_config(config)
    channel_mean = _mean_from_config(config, mean)

    preprocessor = ImagePreprocessor(
        resize_short_side=resize_size,
        crop_size=crop_size,
        interpolation=interpolation,
        mean=channel_mean,
    )
    extractor = FivePatchExtractor(crop_size=patch_size)

    def transform(image: np.ndarray) -> torch.Tensor:
        centered = preprocessor.resize(image)
        centered = preprocessor.center_crop(centered)
        normalized = preprocessor.subtract_mean(centered)
        patches = extract_five_patches(normalized, patch_size=patch_size)
        reflected = [patch[:, ::-1, :].copy() for patch in patches]
        return to_chw_float32(np.stack(patches + reflected, axis=0))

    return transform