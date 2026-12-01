## data/augmentation.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from data.preprocess import center_crop, resize_shorter_side, to_chw_float32


_CENTERED_CROP_SIZE = 256
_DEFAULT_RESIZE_SHORT_SIDE = 256
_DEFAULT_CROP_SIZE = 224
_DEFAULT_PCA_ALPHA_STD = 0.1


@dataclass
class PCAParameters:
    """Global training-set RGB PCA parameters.

    Eigenvectors are stored as columns and eigenvalues are aligned with those
    columns.
    """

    eigenvectors: np.ndarray
    eigenvalues: np.ndarray

    def __init__(self, eigenvectors: np.ndarray, eigenvalues: np.ndarray) -> None:
        self.eigenvectors = np.asarray(eigenvectors, dtype=np.float64)
        self.eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
        self.validate()

    def validate(self) -> None:
        """Validate PCA dimensions, values, and eigenvalue signs."""
        if self.eigenvectors.shape != (3, 3):
            raise ValueError(
                "PCA eigenvectors must have shape [3, 3], got "
                f"{self.eigenvectors.shape}."
            )
        if self.eigenvalues.shape != (3,):
            raise ValueError(
                "PCA eigenvalues must have shape [3], got "
                f"{self.eigenvalues.shape}."
            )
        if not np.all(np.isfinite(self.eigenvectors)):
            raise ValueError("PCA eigenvectors must contain only finite values.")
        if not np.all(np.isfinite(self.eigenvalues)):
            raise ValueError("PCA eigenvalues must contain only finite values.")
        if np.any(self.eigenvalues < 0.0):
            raise ValueError("PCA eigenvalues must be nonnegative.")

    def perturbation(self, alpha: np.ndarray) -> np.ndarray:
        """Compute the global PCA color/intensity perturbation for an image."""
        coefficients = np.asarray(alpha, dtype=np.float64)
        if coefficients.shape != (3,):
            raise ValueError(
                f"PCA coefficients must have shape [3], got {coefficients.shape}."
            )
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("PCA coefficients must contain only finite values.")

        scaled_components = coefficients * self.eigenvalues
        perturbation = self.eigenvectors @ scaled_components
        return perturbation.astype(np.float32)


class TrainingAugmentation:
    """Online ImageNet-style training augmentation.

    The transform follows the paper's required ordering: resize, center crop,
    random crop, horizontal reflection, one global-PCA perturbation for the
    image, mean subtraction, and conversion to CHW float32.
    """

    def __init__(
        self,
        crop_size: int = _DEFAULT_CROP_SIZE,
        random_crop: bool = True,
        horizontal_flip: bool = True,
        pca: PCAParameters | None = None,
        pca_alpha_std: float = _DEFAULT_PCA_ALPHA_STD,
        interpolation: str | None = None,
        mean: Sequence[float] | np.ndarray | None = None,
        clip_pixels: bool | None = None,
    ) -> None:
        if crop_size <= 0:
            raise ValueError(f"crop_size must be positive, got {crop_size}.")
        if crop_size > _CENTERED_CROP_SIZE:
            raise ValueError(
                "crop_size cannot exceed the centered source crop size "
                f"({_CENTERED_CROP_SIZE}), got {crop_size}."
            )
        if pca_alpha_std < 0.0:
            raise ValueError(
                f"pca_alpha_std must be nonnegative, got {pca_alpha_std}."
            )
        if pca is not None:
            pca.validate()

        if mean is None:
            channel_mean = np.zeros(3, dtype=np.float32)
        else:
            channel_mean = np.asarray(mean, dtype=np.float32).reshape(-1)
            if channel_mean.shape != (3,):
                raise ValueError(
                    f"mean must contain exactly three values, got {channel_mean.shape}."
                )
            if not np.all(np.isfinite(channel_mean)):
                raise ValueError("mean must contain only finite values.")

        self.crop_size = int(crop_size)
        self.random_crop = bool(random_crop)
        self.horizontal_flip = bool(horizontal_flip)
        self.pca = pca
        self.pca_alpha_std = float(pca_alpha_std)
        self.interpolation = interpolation
        self.mean = channel_mean
        self.clip_pixels = clip_pixels

    def __call__(
        self, image: np.ndarray, rng: np.random.Generator | None = None
    ) -> torch.Tensor:
        """Apply the training augmentation to an RGB HWC image."""
        pixels = np.asarray(image)
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError(
                f"image must have shape [H, W, 3], got {pixels.shape}."
            )

        generator = rng if rng is not None else np.random.default_rng()

        resized = resize_shorter_side(
            pixels,
            size=_DEFAULT_RESIZE_SHORT_SIDE,
            interpolation=self.interpolation,
        )
        centered = center_crop(resized, size=_CENTERED_CROP_SIZE)

        if self.random_crop:
            augmented = random_crop(
                centered,
                crop_size=self.crop_size,
                rng=generator,
            )
        else:
            offset = (_CENTERED_CROP_SIZE - self.crop_size) // 2
            augmented = centered[
                offset : offset + self.crop_size,
                offset : offset + self.crop_size,
                :,
            ].copy()

        if self.horizontal_flip:
            augmented = horizontal_flip(augmented, rng=generator)

        augmented = np.asarray(augmented, dtype=np.float32)
        if self.clip_pixels is True:
            augmented = np.clip(augmented, 0.0, 255.0)

        if self.pca is not None:
            alpha = self.sample_pca_alpha(generator)
            augmented = self.apply_pca(augmented, alpha)

        augmented = augmented - self.mean.reshape(1, 1, 3)
        return to_chw_float32(np.ascontiguousarray(augmented))

    def sample_pca_alpha(self, rng: np.random.Generator) -> np.ndarray:
        """Draw one three-dimensional PCA coefficient vector."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator.")
        return rng.normal(
            loc=0.0,
            scale=self.pca_alpha_std,
            size=3,
        ).astype(np.float64, copy=False)

    def apply_pca(self, image: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Apply one PCA perturbation vector to every pixel in an image."""
        if self.pca is None:
            return np.asarray(image)
        perturbation = self.pca.perturbation(alpha)
        pixels = np.asarray(image, dtype=np.float32)
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError(
                f"image must have shape [H, W, 3], got {pixels.shape}."
            )
        return pixels + perturbation.reshape(1, 1, 3)


class WorkerRandomState:
    """Provide deterministic, worker-specific NumPy random streams."""

    def __init__(self, base_seed: int, worker_id: int = 0) -> None:
        self.base_seed = int(base_seed)
        self.worker_id = int(worker_id)
        self._rng = make_worker_rng(self.worker_id, self.base_seed)

    @property
    def rng(self) -> np.random.Generator:
        """Return this worker's random generator."""
        return self._rng

    def __call__(self, worker_info: Any) -> np.random.Generator:
        """Return a generator, optionally accounting for worker information."""
        worker_id = self.worker_id
        if worker_info is not None and hasattr(worker_info, "id"):
            worker_id = int(worker_info.id)
        if worker_id != self.worker_id:
            self.worker_id = worker_id
            self._rng = make_worker_rng(self.worker_id, self.base_seed)
        return self._rng


def random_crop(
    image: np.ndarray,
    crop_size: int = _DEFAULT_CROP_SIZE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Extract one uniformly positioned square crop from an HWC image."""
    if crop_size <= 0:
        raise ValueError(f"crop_size must be positive, got {crop_size}.")

    pixels = np.asarray(image)
    if pixels.ndim != 3:
        raise ValueError(f"image must have shape [H, W, C], got {pixels.shape}.")

    height, width = pixels.shape[:2]
    if height < crop_size or width < crop_size:
        raise ValueError(
            f"image shape ({height}, {width}) is smaller than crop_size "
            f"{crop_size}."
        )

    generator = rng if rng is not None else np.random.default_rng()
    if not isinstance(generator, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")

    max_top = height - crop_size
    max_left = width - crop_size
    top = int(generator.integers(0, max_top + 1))
    left = int(generator.integers(0, max_left + 1))
    return pixels[
        top : top + crop_size,
        left : left + crop_size,
        :,
    ].copy()


def horizontal_flip(
    image: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Flip an image horizontally with probability one half."""
    pixels = np.asarray(image)
    if pixels.ndim < 2:
        raise ValueError(f"image must have at least two dimensions, got {pixels.shape}.")

    generator = rng if rng is not None else np.random.default_rng()
    if not isinstance(generator, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")

    if generator.random() < 0.5:
        return pixels
    return np.flip(pixels, axis=1).copy()


def apply_pca_perturbation(
    image: np.ndarray,
    pca: PCAParameters,
    rng: np.random.Generator,
    alpha_std: float = _DEFAULT_PCA_ALPHA_STD,
) -> np.ndarray:
    """Apply the paper's global PCA perturbation to an RGB image."""
    if alpha_std < 0.0:
        raise ValueError(f"alpha_std must be nonnegative, got {alpha_std}.")
    if not isinstance(pca, PCAParameters):
        raise TypeError("pca must be a PCAParameters instance.")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")

    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(
            f"image must have shape [H, W, 3], got {pixels.shape}."
        )

    alpha = rng.normal(loc=0.0, scale=alpha_std, size=3)
    perturbation = pca.perturbation(alpha).reshape(1, 1, 3)
    return np.asarray(pixels, dtype=np.float32) + perturbation


def build_training_augmentation(
    config: Mapping[str, Any],
    mean: Sequence[float] | np.ndarray,
    pca: PCAParameters | None,
) -> TrainingAugmentation:
    """Construct the worker-side training transform from resolved configuration."""
    data_config = _mapping(config, "data")
    augment_config = _mapping(data_config, "augment")

    train_config = _mapping(augment_config, "train")
    legacy_augmentation = _mapping(config, "augmentation")

    random_crop_enabled = _first_bool(
        train_config,
        augment_config,
        legacy_augmentation,
        keys=("random_crop", "random_crop_enabled"),
        default=True,
    )
    flip_enabled = _first_bool(
        train_config,
        augment_config,
        legacy_augmentation,
        keys=("horizontal_flip", "horizontal_reflection", "flip"),
        default=True,
    )
    pca_enabled = _first_bool(
        train_config,
        augment_config,
        legacy_augmentation,
        keys=("pca", "pca_color", "pca_enabled"),
        default=True,
    )

    crop_size = _first_int(
        train_config,
        augment_config,
        data_config,
        keys=("crop_size", "patch_size"),
        default=_DEFAULT_CROP_SIZE,
    )
    alpha_std = _first_float(
        train_config,
        augment_config,
        data_config,
        keys=("pca_alpha_std", "pca_alpha_standard_deviation"),
        default=_DEFAULT_PCA_ALPHA_STD,
    )
    interpolation = _first_optional_str(
        train_config,
        augment_config,
        data_config,
        keys=("interpolation",),
        default=None,
    )
    clip_pixels = _first_optional_bool(
        train_config,
        augment_config,
        data_config,
        keys=("clip_pixels",),
        default=None,
    )

    return TrainingAugmentation(
        crop_size=crop_size,
        random_crop=random_crop_enabled,
        horizontal_flip=flip_enabled,
        pca=pca if pca_enabled else None,
        pca_alpha_std=alpha_std,
        interpolation=interpolation,
        mean=mean,
        clip_pixels=clip_pixels,
    )


def make_worker_rng(worker_id: int, base_seed: int) -> np.random.Generator:
    """Derive an independent reproducible random stream for a worker."""
    if worker_id < 0:
        raise ValueError(f"worker_id must be nonnegative, got {worker_id}.")

    seed_sequence = np.random.SeedSequence([int(base_seed), int(worker_id)])
    return np.random.Generator(np.random.PCG64(seed_sequence))


def _mapping(mapping: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = mapping.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"Configuration entry {key!r} must be a mapping.")
    return value


def _first_bool(
    *mappings: Mapping[str, Any],
    keys: Sequence[str],
    default: bool,
) -> bool:
    for mapping in mappings:
        for key in keys:
            if key in mapping:
                value = mapping[key]
                if isinstance(value, Mapping):
                    if "enabled" in value:
                        return bool(value["enabled"])
                    continue
                return bool(value)
    return default


def _first_optional_bool(
    *mappings: Mapping[str, Any],
    keys: Sequence[str],
    default: bool | None,
) -> bool | None:
    for mapping in mappings:
        for key in keys:
            if key in mapping:
                value = mapping[key]
                if isinstance(value, Mapping):
                    if "enabled" in value:
                        return bool(value["enabled"])
                    continue
                return bool(value)
    return default


def _first_int(
    *mappings: Mapping[str, Any],
    keys: Sequence[str],
    default: int,
) -> int:
    for mapping in mappings:
        for key in keys:
            if key in mapping:
                return int(mapping[key])
    return default


def _first_float(
    *mappings: Mapping[str, Any],
    keys: Sequence[str],
    default: float,
) -> float:
    for mapping in mappings:
        for key in keys:
            if key in mapping:
                return float(mapping[key])
    return default


def _first_optional_str(
    *mappings: Mapping[str, Any],
    keys: Sequence[str],
    default: str | None,
) -> str | None:
    for mapping in mappings:
        for key in keys:
            if key in mapping and mapping[key] is not None:
                return str(mapping[key])
    return default