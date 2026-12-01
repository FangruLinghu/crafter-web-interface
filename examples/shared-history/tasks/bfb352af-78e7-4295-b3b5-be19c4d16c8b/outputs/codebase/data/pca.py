## data/pca.py
"""PCA-based RGB augmentation and training-split statistics.

This module reconstructs the PCA color augmentation described in the paper.  The
RGB second-moment matrix is accumulated over raw pixel values in the 0--255
range.  Following the available methodological specification, the accumulated
matrix is used directly by ``numpy.linalg.eigh`` without centering the pixels.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Subset

from data.base import SampleMeta, center_crop, load_image, resize_short_side


PCA_STD = 0.1
"""Standard deviation of the Gaussian PCA coefficients in Equation 3."""

_PCA_CENTER_SIZE = 256
_PCA_SHORT_SIDE = 256


class PCATransform:
    """Represents a deterministic PCA perturbation for RGB images.

    The eigenvectors are stored as columns in descending eigenvalue order.  A
    sign convention is imposed so that the element with the largest magnitude
    in each eigenvector is non-negative.
    """

    def __init__(
        self,
        mean: np.ndarray,
        eigenvectors: np.ndarray,
        eigenvalues: np.ndarray,
        std: float = PCA_STD,
        enabled: bool = True,
    ) -> None:
        mean_array = np.asarray(mean, dtype=np.float32)
        eigenvectors_array = np.asarray(eigenvectors, dtype=np.float32)
        eigenvalues_array = np.asarray(eigenvalues, dtype=np.float32)

        if mean_array.shape != (3,):
            raise ValueError(
                f"mean must have shape (3,), but received {mean_array.shape}."
            )
        if eigenvectors_array.shape != (3, 3):
            raise ValueError(
                "eigenvectors must have shape (3, 3), but received "
                f"{eigenvectors_array.shape}."
            )
        if eigenvalues_array.shape != (3,):
            raise ValueError(
                f"eigenvalues must have shape (3,), but received "
                f"{eigenvalues_array.shape}."
            )
        if not np.isfinite(mean_array).all():
            raise ValueError("mean contains non-finite values.")
        if not np.isfinite(eigenvectors_array).all():
            raise ValueError("eigenvectors contain non-finite values.")
        if not np.isfinite(eigenvalues_array).all():
            raise ValueError("eigenvalues contain non-finite values.")
        if not np.isfinite(std) or std < 0.0:
            raise ValueError(f"std must be a finite non-negative value, got {std}.")
        if np.any(eigenvalues_array[:-1] < eigenvalues_array[1:]):
            raise ValueError("eigenvalues must be sorted in descending order.")

        gram = eigenvectors_array.T @ eigenvectors_array
        if not np.allclose(gram, np.eye(3, dtype=np.float32), atol=1e-5, rtol=0.0):
            raise ValueError("eigenvectors must be orthonormal to within 1e-5.")

        self.mean = mean_array.copy()
        self.eigenvectors = eigenvectors_array.copy()
        self.eigenvalues = eigenvalues_array.copy()
        self.std = float(std)
        self.enabled = bool(enabled)
        self.sign_fix()

    def sign_fix(self) -> None:
        """Canonicalizes eigenvector signs without changing their subspaces."""
        for column_index in range(self.eigenvectors.shape[1]):
            column = self.eigenvectors[:, column_index]
            pivot = int(np.argmax(np.abs(column)))
            if column[pivot] < 0.0:
                self.eigenvectors[:, column_index] *= -1.0

    def sample_alphas(self, rng: np.random.Generator) -> np.ndarray:
        """Draws the three Gaussian coefficients used by Equation 3."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator.")
        return rng.normal(0.0, self.std, size=3).astype(np.float32, copy=False)

    def perturb(self, img: np.ndarray, alphas: np.ndarray) -> np.ndarray:
        """Adds one shared PCA color perturbation to every pixel.

        Args:
            img: RGB image with shape ``[H, W, 3]``.
            alphas: Gaussian PCA coefficients with shape ``[3]``.

        Returns:
            A float32 RGB image with the same shape as ``img``.  Values are not
            clipped because clipping would alter the specified augmentation.
        """
        image = np.asarray(img, dtype=np.float32)
        coefficients = np.asarray(alphas, dtype=np.float32)

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"img must have shape [H, W, 3], but received {image.shape}."
            )
        if coefficients.shape != (3,):
            raise ValueError(
                f"alphas must have shape (3,), but received {coefficients.shape}."
            )
        if not np.isfinite(image).all():
            raise ValueError("img contains non-finite values.")
        if not np.isfinite(coefficients).all():
            raise ValueError("alphas contains non-finite values.")

        delta = self.eigenvectors @ (coefficients * self.eigenvalues)
        output = image + delta[None, None, :]
        return output.astype(np.float32, copy=False)

    def __call__(
        self, img: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        """Applies a newly sampled PCA perturbation to an image."""
        if not self.enabled:
            return img
        generator = rng if rng is not None else np.random.default_rng()
        alphas = self.sample_alphas(generator)
        return self.perturb(img, alphas)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the transform to JSON-compatible primitive values."""
        return {
            "mean": self.mean.astype(float).tolist(),
            "eigenvectors": self.eigenvectors.astype(float).tolist(),
            "eigenvalues": self.eigenvalues.astype(float).tolist(),
            "std": float(self.std),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PCATransform":
        """Reconstructs a transform from its dictionary representation."""
        if not isinstance(d, dict):
            raise TypeError("d must be a dictionary.")

        required = {"mean", "eigenvectors", "eigenvalues"}
        missing = sorted(required.difference(d))
        if missing:
            raise KeyError(f"PCA serialization is missing keys: {missing}.")

        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            eigenvectors=np.asarray(d["eigenvectors"], dtype=np.float32),
            eigenvalues=np.asarray(d["eigenvalues"], dtype=np.float32),
            std=float(d.get("std", PCA_STD)),
            enabled=bool(d.get("enabled", True)),
        )


class PCACollection:
    """Dataset wrapper that applies PCA color augmentation before mean removal.

    The wrapped dataset should expose the standard dataset interface.  When it
    provides ``raw_image(index)``, that method is used so PCA is applied while
    pixels are still on the raw 0--255 RGB scale, before the training mean is
    subtracted.  The wrapped dataset's normal transform is then applied last.
    """

    def __init__(
        self,
        samples: Any,
        config: Any,
        mean: np.ndarray,
        eigenvectors: np.ndarray,
        eigenvalues: np.ndarray,
        std: float = PCA_STD,
        enabled: bool = True,
        max_pixels_per_image: Optional[int] = None,
        seed: int = 0,
    ) -> None:
        if samples is None:
            raise ValueError("samples must be a dataset-like object.")
        if max_pixels_per_image is not None and max_pixels_per_image <= 0:
            raise ValueError("max_pixels_per_image must be positive when provided.")

        self.dataset = samples
        self.config = config
        self.mean = np.asarray(mean, dtype=np.float32).copy()
        self.transform = PCATransform(
            mean=self.mean,
            eigenvectors=eigenvectors,
            eigenvalues=eigenvalues,
            std=std,
            enabled=enabled,
        )
        self.max_pixels_per_image = max_pixels_per_image
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        if self.mean.shape != (3,):
            raise ValueError(
                f"mean must have shape (3,), but received {self.mean.shape}."
            )

    def __len__(self) -> int:
        """Returns the number of samples in the wrapped dataset."""
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        """Returns one wrapped sample with PCA applied before mean subtraction."""
        raw_image_method = getattr(self.dataset, "raw_image", None)
        if callable(raw_image_method):
            raw_image = np.asarray(raw_image_method(index), dtype=np.float32)
            if raw_image.ndim != 3 or raw_image.shape[2] != 3:
                raise ValueError(
                    "dataset.raw_image(index) must return an [H, W, 3] RGB "
                    f"array, but returned {raw_image.shape}."
                )
            perturbed = self.transform(raw_image, self._rng)
            tensor = torch.from_numpy(
                np.ascontiguousarray(perturbed / 255.0)
            ).permute(2, 0, 1)

            normalize_mean = bool(
                getattr(self.config, "normalize_mean", True)
            ) if self.config is not None else True
            if normalize_mean:
                tensor = tensor - torch.from_numpy(self.mean).view(3, 1, 1)

            transform = getattr(self.dataset, "transform", None)
            if callable(transform):
                tensor = transform(tensor)

            label = int(self.dataset.samples[index].label)
            meta = self.dataset.samples[index]
            return tensor, label, meta

        sample = self.dataset[index]
        if not isinstance(sample, tuple) or len(sample) < 2:
            raise TypeError(
                "The wrapped dataset must return at least (image, label), and "
                "must expose raw_image(index) when PCA must precede mean "
                "subtraction."
            )

        image = sample[0]
        if not isinstance(image, torch.Tensor):
            image_array = np.asarray(image, dtype=np.float32)
            image = torch.from_numpy(
                np.ascontiguousarray(image_array)
            ).permute(2, 0, 1)

        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(
                f"Wrapped image must have shape [3, H, W], but received "
                f"{tuple(image.shape)}."
            )

        if self.transform.enabled:
            image_array = image.permute(1, 2, 0).cpu().numpy()
            perturbed = self.transform(image_array, self._rng)
            image = torch.from_numpy(
                np.ascontiguousarray(perturbed)
            ).permute(2, 0, 1)

        return (image, *sample[1:])


def _select_image_indices(
    samples: Sequence[SampleMeta],
    max_images: Optional[int],
    seed: int,
) -> np.ndarray:
    """Returns deterministic selected indices, optionally limited by count."""
    if not samples:
        raise ValueError("samples must not be empty.")
    if max_images is None:
        return np.arange(len(samples), dtype=np.int64)
    if max_images <= 0:
        raise ValueError("max_images must be positive when provided.")

    generator = np.random.default_rng(seed)
    count = min(int(max_images), len(samples))
    return np.sort(
        generator.choice(len(samples), size=count, replace=False)
    ).astype(np.int64)


def _load_centered_raw_image(meta: SampleMeta) -> np.ndarray:
    """Loads an image and applies the paper's centered 256-by-256 crop."""
    image = load_image(meta.path)
    image = resize_short_side(image, short_side=_PCA_SHORT_SIDE)
    image = center_crop(image, size=_PCA_CENTER_SIZE)
    return np.asarray(image, dtype=np.float32)


def estimate_rgb_covariance(
    samples: Sequence[SampleMeta],
    max_images: Optional[int] = 20000,
    max_pixels_per_image: int = 10000,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimates the raw RGB pixel second moment used for PCA.

    The paper specifies a covariance matrix but does not specify whether pixel
    means were subtracted before decomposition.  This reconstruction follows
    the supplied implementation specification: the accumulated matrix is the
    uncentered second moment of raw RGB values in the 0--255 range.  Despite
    its historical name, the returned matrix is therefore not mean-centered.

    Args:
        samples: Image metadata for the training split.
        max_images: Maximum number of images to sample.  ``None`` uses all.
        max_pixels_per_image: Maximum number of pixels sampled per image.
        seed: Seed controlling image selection and per-image pixel sampling.

    Returns:
        A tuple ``(mean, covariance, count)``, where ``mean`` has shape
        ``[3]``, ``covariance`` has shape ``[3, 3]``, and ``count`` is the
        number of sampled pixels.
    """
    if max_pixels_per_image <= 0:
        raise ValueError("max_pixels_per_image must be positive.")

    selected_indices = _select_image_indices(samples, max_images, seed)
    sum_pixels = np.zeros(3, dtype=np.float64)
    sum_outer_products = np.zeros((3, 3), dtype=np.float64)
    count = 0

    for image_index in selected_indices:
        meta = samples[int(image_index)]
        image = _load_centered_raw_image(meta)
        height, width, channels = image.shape
        if channels != 3:
            raise ValueError(f"Expected an RGB image at {meta.path!r}.")

        flat_pixels = image.reshape(-1, 3)
        pixel_count = flat_pixels.shape[0]
        sampled_count = min(int(max_pixels_per_image), pixel_count)

        image_seed = (
            int(seed)
            + 1_000_003 * (int(image_index) + 1)
        )
        image_rng = np.random.default_rng(image_seed)
        sampled_indices = image_rng.choice(
            pixel_count, size=sampled_count, replace=False
        )
        selected_pixels = flat_pixels[sampled_indices].astype(np.float64, copy=False)

        sum_pixels += selected_pixels.sum(axis=0)
        sum_outer_products += selected_pixels.T @ selected_pixels
        count += sampled_count

    if count == 0:
        raise ValueError("No RGB pixels were collected for PCA estimation.")

    mean = (sum_pixels / count).astype(np.float32)
    covariance = (sum_outer_products / count).astype(np.float32)
    return mean, covariance, count


def eigendecompose(
    covariance: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decomposes a 3-by-3 RGB matrix into canonical principal components.

    Args:
        covariance: The 3-by-3 raw RGB second-moment matrix.

    Returns:
        A tuple ``(eigenvectors, eigenvalues)``.  Eigenvectors are columns and
        eigenvalues are ordered from largest to smallest.
    """
    matrix = np.asarray(covariance, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(
            f"covariance must have shape (3, 3), but received {matrix.shape}."
        )
    if not np.isfinite(matrix).all():
        raise ValueError("covariance contains non-finite values.")

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order].astype(np.float32)
    eigenvectors = eigenvectors[:, order].astype(np.float32)

    transform = PCATransform(
        mean=np.zeros(3, dtype=np.float32),
        eigenvectors=eigenvectors,
        eigenvalues=eigenvalues,
    )
    return transform.eigenvectors.copy(), transform.eigenvalues.copy()


def compute_pca_transform(
    samples: Sequence[SampleMeta],
    max_images: Optional[int] = 20000,
    max_pixels_per_image: int = 10000,
    std: float = PCA_STD,
    seed: int = 0,
) -> PCATransform:
    """Estimates RGB statistics and constructs a serializable PCA transform."""
    mean, covariance, _ = estimate_rgb_covariance(
        samples=samples,
        max_images=max_images,
        max_pixels_per_image=max_pixels_per_image,
        seed=seed,
    )
    eigenvectors, eigenvalues = eigendecompose(covariance)
    return PCATransform(
        mean=mean,
        eigenvectors=eigenvectors,
        eigenvalues=eigenvalues,
        std=std,
        enabled=True,
    )


def save_pca(transform: PCATransform, path: str) -> None:
    """Saves a PCA transform and a JSON metadata sidecar.

    The ``.npz`` file contains the numerical transform.  A sibling ``.json``
    file records provenance and distinguishes the uncentered second moment
    used during estimation from a mean-centered covariance matrix.
    """
    if not isinstance(transform, PCATransform):
        raise TypeError("transform must be a PCATransform instance.")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_path,
        mean=transform.mean.astype(np.float32),
        eigenvectors=transform.eigenvectors.astype(np.float32),
        eigenvalues=transform.eigenvalues.astype(np.float32),
        std=np.asarray(transform.std, dtype=np.float32),
        enabled=np.asarray(transform.enabled, dtype=np.bool_),
    )

    metadata = {
        "dataset": None,
        "seed": None,
        "max_images": None,
        "max_pixels_per_image": None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pixel_scale": [0, 255],
        "estimation": "uncentered_raw_rgb_second_moment",
        "covariance_mean_subtracted": False,
        "eigenvalue_order": "descending",
        "eigenvector_layout": "columns",
    }
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_pca(path: str) -> PCATransform:
    """Loads a PCA transform from a ``.npz`` artifact."""
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(
            f"PCA artifact not found at {input_path}. Compute and save the "
            "training-split PCA transform before loading it."
        )

    try:
        with np.load(input_path, allow_pickle=False) as archive:
            required = {"mean", "eigenvectors", "eigenvalues"}
            missing = sorted(required.difference(archive.files))
            if missing:
                raise KeyError(
                    f"PCA artifact {input_path} is missing arrays: {missing}."
                )
            mean = np.asarray(archive["mean"], dtype=np.float32)
            eigenvectors = np.asarray(archive["eigenvectors"], dtype=np.float32)
            eigenvalues = np.asarray(archive["eigenvalues"], dtype=np.float32)
            std = float(np.asarray(archive["std"]).item()) if "std" in archive else PCA_STD
            enabled = (
                bool(np.asarray(archive["enabled"]).item())
                if "enabled" in archive
                else True
            )
    except KeyError:
        raise
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read PCA artifact {input_path}: {error}") from error

    return PCATransform(
        mean=mean,
        eigenvectors=eigenvectors,
        eigenvalues=eigenvalues,
        std=std,
        enabled=enabled,
    )


def compute_training_mean(
    samples: Sequence[SampleMeta],
    max_images: Optional[int] = 20000,
    seed: int = 0,
) -> np.ndarray:
    """Computes the per-channel training-split RGB mean.

    Pixels are sampled from centered 256-by-256 images using the same
    deterministic image subset and per-image pixel sampling policy used by
    :func:`estimate_rgb_covariance`.
    """
    if not samples:
        raise ValueError("samples must not be empty.")

    selected_indices = _select_image_indices(samples, max_images, seed)
    sum_pixels = np.zeros(3, dtype=np.float64)
    count = 0

    for image_index in selected_indices:
        meta = samples[int(image_index)]
        image = _load_centered_raw_image(meta)
        flat_pixels = image.reshape(-1, 3).astype(np.float64, copy=False)
        sum_pixels += flat_pixels.sum(axis=0)
        count += flat_pixels.shape[0]

    if count == 0:
        raise ValueError("No RGB pixels were collected for mean estimation.")
    return (sum_pixels / count).astype(np.float32)