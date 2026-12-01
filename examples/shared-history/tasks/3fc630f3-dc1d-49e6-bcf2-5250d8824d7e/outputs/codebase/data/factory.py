## data/factory.py
"""Factory utilities for constructing paper-faithful datasets and loaders.

This module translates an already-resolved configuration into concrete
datasets, preprocessing transforms, and PyTorch data loaders.  It deliberately
does not reload or re-resolve configuration, since doing so could discard
experiment-level overrides and provenance information.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from data.augmentation import PCAParameters, TrainingAugmentation
from data.base import DatasetManifest
from data.cifar10 import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    CIFAR10Dataset,
    CIFAR10Transform,
)
from data.fall2009 import Fall2009Dataset, build_fall2009_dataset
from data.fall2011 import Fall2011Dataset, build_fall2011_dataset
from data.ilsvrc import build_ilsvrc_dataset
from data.mean import load_channel_mean
from data.pca import load_pca_stats
from data.preprocess import build_preprocess_transform, build_test_patch_transform


__all__ = [
    "DatasetFactory",
    "DataLoaderFactory",
    "build_dataset",
    "build_dataloader",
    "build_train_loader",
    "build_validation_loader",
    "build_test_loader",
    "resolve_dataset_name",
    "resolve_split",
    "worker_init_fn",
]


_DATASET_ALIASES = {
    "cifar10": "cifar10",
    "cifar-10": "cifar10",
    "ilsvrc2010": "ilsvrc2010",
    "imagenet_ilsvrc2010": "ilsvrc2010",
    "ilsvrc-2010": "ilsvrc2010",
    "ilsvrc2012": "ilsvrc2012",
    "imagenet_ilsvrc2012": "ilsvrc2012",
    "imagenet-1k": "ilsvrc2012",
    "ilsvrc-2012": "ilsvrc2012",
    "fall2011": "fall2011",
    "imagenet_fall2011": "fall2011",
    "imagenet-fall-2011": "fall2011",
    "fall2009": "fall2009",
    "imagenet_fall2009": "fall2009",
    "imagenet-fall-2009": "fall2009",
}

_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "test",
    "testing": "test",
    "all": "all",
}

_GLOBAL_SEED: int = 0


def _as_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}.")
    return value


def _nested_mapping(
    config: Mapping[str, Any],
    section: str,
    name: str,
) -> Mapping[str, Any]:
    value = config.get(section)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"config[{section!r}] must be a mapping.")
    return value


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _enabled(value: Any) -> bool:
    """Interpret either a boolean or an ``{enabled: bool}`` setting."""
    if isinstance(value, Mapping):
        return bool(value.get("enabled", False))
    return bool(value)


def resolve_dataset_name(config: Mapping[str, Any]) -> str:
    """Return the canonical identifier for the configured dataset.

    Args:
        config: Resolved configuration mapping.

    Returns:
        One of ``cifar10``, ``ilsvrc2010``, ``ilsvrc2012``, ``fall2011``, or
        ``fall2009``.

    Raises:
        ValueError: If the dataset name is absent or unsupported.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")
    data = _as_mapping(config.get("data"), "data")
    raw_name = _first_present(data, "dataset", "name", "dataset_name")
    if raw_name is None:
        experiment = _as_mapping(config.get("experiment"), "experiment")
        raw_name = _first_present(experiment, "dataset", "dataset_name")
    if raw_name is None:
        raise ValueError("The resolved configuration must specify data.dataset.")
    key = str(raw_name).strip().lower().replace(" ", "_")
    try:
        return _DATASET_ALIASES[key]
    except KeyError as error:
        raise ValueError(
            f"Unsupported dataset {raw_name!r}; expected one of "
            f"{sorted(set(_DATASET_ALIASES.values()))}."
        ) from error


def resolve_split(config: Mapping[str, Any], split: str | None = None) -> str:
    """Return the canonical split name.

    ``val`` and ``validation`` are normalized to ``validation``.  The ``all``
    split is retained for datasets such as Fall 2009 that define an explicit
    all-image corpus.

    Args:
        config: Resolved configuration mapping.
        split: Optional split override.

    Returns:
        Canonical split identifier.

    Raises:
        ValueError: If no split can be resolved or the split is unsupported.
    """
    raw_split = split
    if raw_split is None:
        data = _as_mapping(config.get("data"), "data")
        raw_split = _first_present(data, "split", "default_split")
    if raw_split is None:
        raw_split = "train"
    key = str(raw_split).strip().lower()
    try:
        return _SPLIT_ALIASES[key]
    except KeyError as error:
        raise ValueError(f"Unsupported split {raw_split!r}.") from error


def worker_init_fn(worker_id: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for a data-loader worker.

    The worker seed is derived deterministically from the configured global
    seed and worker ID.  The derivation uses NumPy's seed sequence, avoiding
    Python's process-randomized ``hash`` implementation.

    Args:
        worker_id: Zero-based data-loader worker identifier.
    """
    worker_seed = (
        int(_GLOBAL_SEED) + int(worker_id) * 1_000_003
    ) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _dataset_section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    data = _as_mapping(config.get("data"), "data")
    nested = data.get(name)
    if nested is not None:
        if not isinstance(nested, Mapping):
            raise TypeError(f"config['data'][{name!r}] must be a mapping.")
        return nested
    return data


def _resolve_root(config: Mapping[str, Any], dataset_name: str) -> Path:
    section = _dataset_section(config, dataset_name)
    root = _first_present(section, "root", "path", "dataset_root")
    if root is None:
        raise ValueError(
            f"The resolved configuration must specify data.{dataset_name}.root."
        )
    return Path(str(root)).expanduser()


def _resolve_class_index_path(
    config: Mapping[str, Any],
    dataset_name: str,
) -> Path | None:
    section = _dataset_section(config, dataset_name)
    value = _first_present(
        section,
        "class_index_path",
        "class_index_file",
        "class_mapping_path",
    )
    return None if value is None else Path(str(value)).expanduser()


def _resolve_seed(config: Mapping[str, Any]) -> int:
    reproducibility = _as_mapping(
        config.get("reproducibility"), "reproducibility"
    )
    runtime = _as_mapping(config.get("runtime"), "runtime")
    value = _first_present(
        runtime,
        "seed",
    )
    if value is None:
        value = _first_present(
            reproducibility,
            "seed",
            "global_seed",
        )
    if value is None:
        value = _first_present(config, "seed")
    return 0 if value is None else int(value)


def _resolve_loader_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    runtime = _as_mapping(config.get("runtime"), "runtime")
    loader = runtime.get("data_loader")
    if loader is None:
        loader = config.get("data_loader")
    if loader is None:
        loader = runtime
    if not isinstance(loader, Mapping):
        raise TypeError("The data-loader configuration must be a mapping.")
    return loader


def _resolve_batch_size(config: Mapping[str, Any]) -> int:
    loader = _resolve_loader_config(config)
    value = _first_present(loader, "batch_size")
    if value is None:
        optimizer = _as_mapping(config.get("optimizer"), "optimizer")
        value = optimizer.get("batch_size")
    if value is None:
        raise ValueError(
            "A resolved batch size is required in data_loader.batch_size or "
            "optimizer.batch_size."
        )
    batch_size = int(value)
    if batch_size <= 0:
        raise ValueError("The data-loader batch size must be positive.")
    return batch_size


def _resolve_preprocessing(config: Mapping[str, Any]) -> Mapping[str, Any]:
    preprocessing = _as_mapping(
        config.get("preprocessing"), "preprocessing"
    )
    return preprocessing


def _resolve_interpolation(config: Mapping[str, Any]) -> str:
    preprocessing = _resolve_preprocessing(config)
    interpolation = _first_present(
        preprocessing,
        "interpolation",
        "resize_interpolation",
    )
    if interpolation is None:
        raise ValueError(
            "The resolved configuration must specify "
            "preprocessing.interpolation."
        )
    return str(interpolation)


def _resolve_mean_path(config: Mapping[str, Any]) -> Path | None:
    data = _as_mapping(config.get("data"), "data")
    preprocessing = _resolve_preprocessing(config)
    value = _first_present(
        preprocessing,
        "mean_file",
        "channel_mean_file",
        "mean_path",
    )
    if value is None:
        value = _first_present(data, "mean_file", "mean_path")
    return None if value is None else Path(str(value)).expanduser()


def _resolve_pca_path(config: Mapping[str, Any]) -> Path | None:
    data = _as_mapping(config.get("data"), "data")
    preprocessing = _resolve_preprocessing(config)
    value = _first_present(
        preprocessing,
        "pca_file",
        "pca_path",
    )
    if value is None:
        value = _first_present(data, "pca_file", "pca_path")
    return None if value is None else Path(str(value)).expanduser()


def _augmentation_section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    augmentation = _as_mapping(config.get("augmentation"), "augmentation")
    train = augmentation.get("train")
    if train is None:
        return augmentation
    if not isinstance(train, Mapping):
        raise TypeError("config['augmentation']['train'] must be a mapping.")
    return train


def _resolve_augmentation_switch(
    config: Mapping[str, Any],
    name: str,
    legacy_name: str,
    default: bool,
) -> bool:
    train = _augmentation_section(config)
    value = _first_present(train, name, legacy_name)
    if value is None:
        value = _first_present(config.get("augmentation"), name, legacy_name)
    return default if value is None else _enabled(value)


def _resolve_pca_alpha_std(config: Mapping[str, Any]) -> float:
    train = _augmentation_section(config)
    value = _first_present(train, "pca_alpha_std", "alpha_std")
    if value is None:
        value = _first_present(
            config.get("augmentation"), "pca_alpha_std", "alpha_std"
        )
    return 0.1 if value is None else float(value)


def _resolve_crop_size(config: Mapping[str, Any]) -> int:
    preprocessing = _resolve_preprocessing(config)
    value = _first_present(preprocessing, "crop_size", "patch_size")
    if value is None:
        value = _first_present(config.get("data"), "crop_size")
    return 224 if value is None else int(value)


def _resolve_resize_short_side(config: Mapping[str, Any]) -> int:
    preprocessing = _resolve_preprocessing(config)
    value = _firstPresent = _first_present(
        preprocessing,
        "resize_short_side",
        "resize_size",
        "short_side",
    )
    if value is None:
        value = _first_present(config.get("data"), "resize_short_side")
    return 256 if value is None else int(value)


def _load_mean_artifact(path: Path) -> np.ndarray:
    mean = np.asarray(load_channel_mean(path), dtype=np.float32).reshape(-1)
    if mean.shape != (3,):
        raise ValueError(
            f"Mean artifact {path} must contain exactly three channel values."
        )
    if not np.all(np.isfinite(mean)):
        raise ValueError(f"Mean artifact {path} contains non-finite values.")
    return mean


def _load_pca_artifact(path: Path) -> PCAParameters:
    loaded = load_pca_stats(path)
    if isinstance(loaded, tuple):
        parameters = loaded[0]
    else:
        parameters = loaded
    if not isinstance(parameters, PCAParameters):
        raise TypeError(
            f"PCA artifact {path} did not resolve to PCAParameters."
        )
    return parameters


def _get_cifar10_dataset(
    config: Mapping[str, Any],
    split: str,
    transform: Callable | None,
    download: bool = False,
) -> CIFAR10Dataset:
    """Construct a CIFAR-10 dataset using the repository implementation."""
    canonical_split = resolve_split(config, split)
    if canonical_split == "validation":
        validation = _as_mapping(
            config.get("data"), "data"
        ).get("validation_is_test")
        if not validation:
            raise ValueError(
                "CIFAR-10 has no official validation split. Configure "
                "data.validation_is_test explicitly before aliasing validation "
                "to test."
            )
        canonical_split = "test"
    if canonical_split not in {"train", "test"}:
        raise ValueError("CIFAR-10 supports only the train and test splits.")

    root = _resolve_root(config, "cifar10")
    return CIFAR10Dataset(
        root=root,
        split=canonical_split,
        transform=transform,
        download=download,
    )


def _get_ilsvrc2010_dataset(
    config: Mapping[str, Any],
    split: str,
    transform: Callable | None,
) -> Dataset:
    root = _resolve_root(config, "ilsvrc2010")
    return build_ilsvrc_dataset(
        root=root,
        split=split,
        class_index_path=_resolve_class_index_path(config, "ilsvrc2010"),
        transform=transform,
        source_release="ilsvrc2010",
    )


def _get_ilsvrc2012_dataset(
    config: Mapping[str, Any],
    split: str,
    transform: Callable | None,
) -> Dataset:
    root = _resolve_root(config, "ilsvrc2012")
    return build_ilsvrc_dataset(
        root=root,
        split=split,
        class_index_path=_resolve_class_index_path(config, "ilsvrc2012"),
        transform=transform,
        source_release="ilsvrc2012",
    )


def _get_fall2011_dataset(
    config: Mapping[str, Any],
    split: str,
    transform: Callable | None,
) -> Dataset:
    if resolve_split(config, split) != "train":
        raise ValueError("Fall 2011 is used as a complete training corpus.")
    return build_fall2011_dataset(config, transform=transform)


def _get_fall2009_dataset(
    config: Mapping[str, Any],
    split: str,
    transform: Callable | None,
) -> Dataset:
    section = _dataset_section(config, "fall2009")
    seed = section.get("split_seed")
    if seed is None:
        seed = _resolve_seed(config)
    fraction = section.get("train_fraction", section.get("split_fraction", 0.5))
    class_index_path = _resolve_class_index_path(config, "fall2009")
    return build_fall2009_dataset(
        root=_resolve_root(config, "fall2009"),
        split=split,
        train_fraction=float(fraction),
        seed=int(seed),
        class_index_path=class_index_path,
    )


class DatasetFactory:
    """Build datasets and transforms from a resolved configuration."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        """Initialize the factory.

        Args:
            config: Fully resolved configuration mapping.

        Raises:
            TypeError: If the configuration is not a mapping.
        """
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping.")
        self.config: dict[str, Any] = dict(config)
        self._dataset_name = resolve_dataset_name(self.config)
        self._split = resolve_split(self.config)
        self._seed = _resolve_seed(self.config)
        global _GLOBAL_SEED
        _GLOBAL_SEED = self._seed

        self._root = _resolve_root(self.config, self._dataset_name)
        self._mean_path = _resolve_mean_path(self.config)
        self._pca_path = _resolve_pca_path(self.config)
        self._mean_cache: np.ndarray | None = None
        self._pca_cache: PCAParameters | None = None
        self._pca_cache_loaded = False

    @property
    def dataset_name(self) -> str:
        """Return the canonical dataset identifier."""
        return self._dataset_name

    @property
    def split(self) -> str:
        """Return the canonical configured split identifier."""
        return self._split

    @property
    def seed(self) -> int:
        """Return the configured global random seed."""
        return self._seed

    @property
    def mean(self) -> np.ndarray:
        """Load the configured per-channel training-set mean artifact."""
        if self._mean_cache is None:
            if self._mean_path is None:
                if self._dataset_name == "cifar10":
                    mean = np.asarray(CIFAR10_MEAN, dtype=np.float32)
                else:
                    raise ValueError(
                        "The resolved configuration must specify a mean artifact "
                        f"for {self._dataset_name}."
                    )
            else:
                mean = _load_mean_artifact(self._mean_path)
            self._mean_cache = np.ascontiguousarray(mean, dtype=np.float32)
        return self._mean_cache.copy()

    @property
    def pca(self) -> PCAParameters | None:
        """Load global training-set PCA parameters when enabled."""
        if not self._pca_cache_loaded:
            self._pca_cache_loaded = True
            if self._pca_path is not None:
                self._pca_cache = _load_pca_artifact(self._pca_path)
        return self._pca_cache

    def train_transform(self) -> Callable:
        """Construct the online ImageNet or CIFAR-10 training transform."""
        if self._dataset_name == "cifar10":
            data = _as_mapping(self.config.get("data"), "data")
            preprocessing = _resolve_preprocessing(self.config)
            normalization = _as_mapping(
                preprocessing.get("normalize"), "preprocessing.normalize"
            )
            mean = normalization.get("mean", CIFAR10_MEAN)
            std = normalization.get("std", CIFAR10_STD)
            normalize = bool(normalization.get("enabled", True))
            random_crop = _resolve_augmentation_switch(
                self.config, "random_crop", "random_crop", False
            )
            horizontal_flip = _resolve_augmentation_switch(
                self.config,
                "horizontal_flip",
                "horizontal_reflection",
                False,
            )
            return CIFAR10Transform(
                train=True,
                normalize=normalize,
                random_crop=random_crop,
                horizontal_flip=horizontal_flip,
                mean=mean,
                std=std,
            )

        interpolation = _resolve_interpolation(self.config)
        resize_short_side = _resolve_resize_short_side(self.config)
        crop_size = _resolve_crop_size(self.config)
        random_crop = _resolve_augmentation_switch(
            self.config, "random_crop", "random_crop", True
        )
        horizontal_flip = _resolve_augmentation_switch(
            self.config,
            "horizontal_flip",
            "horizontal_reflection",
            True,
        )
        pca_enabled = _resolve_augmentation_switch(
            self.config, "pca", "pca_color", False
        )
        return TrainingAugmentation(
            crop_size=crop_size,
            random_crop=random_crop,
            horizontal_flip=horizontal_flip,
            pca=self.pca if pca_enabled else None,
            pca_alpha_std=_resolve_pca_alpha_std(self.config),
            interpolation=interpolation,
            mean=self.mean,
        )

    def eval_transform(self) -> Callable:
        """Construct the deterministic centered-image evaluation transform.

        The resulting ImageNet tensor has shape ``[3, 256, 256]``.  Keeping the
        centered 256-pixel source permits the inference layer to extract the
        five exact 224-pixel spatial patches and their reflections.
        """
        if self._dataset_name == "cifar10":
            preprocessing = _resolve_preprocessing(self.config)
            normalization = _as_mapping(
                preprocessing.get("normalize"), "preprocessing.normalize"
            )
            return CIFAR10Transform(
                train=False,
                normalize=bool(normalization.get("enabled", True)),
                random_crop=False,
                horizontal_flip=False,
                mean=normalization.get("mean", CIFAR10_MEAN),
                std=normalization.get("std", CIFAR10_STD),
            )
        return build_preprocess_transform(self.config, self.mean)

    def test_patch_transform(self) -> Callable:
        """Construct the ten-view ImageNet evaluation transform."""
        if self._dataset_name == "cifar10":
            return self.eval_transform()
        return build_test_patch_transform(self.config, self.mean)

    def build_dataset(
        self,
        split: str | None = None,
        transform: Callable | None = None,
    ) -> Dataset:
        """Build the concrete dataset for the configured dataset identifier.

        Args:
            split: Optional split override.
            transform: Optional explicit transform.  When omitted, the
                training transform is used for ``train`` and the deterministic
                evaluation transform is used for other splits.

        Returns:
            A concrete PyTorch dataset.
        """
        canonical_split = resolve_split(self.config, split)
        if transform is None:
            transform = (
                self.train_transform()
                if canonical_split == "train"
                else self.eval_transform()
            )

        if self._dataset_name == "cifar10":
            return _get_cifar10_dataset(
                self.config,
                canonical_split,
                transform,
                download=bool(
                    _as_mapping(self.config.get("data"), "data").get(
                        "download", False
                    )
                ),
            )
        if self._dataset_name == "ilsvrc2010":
            return _get_ilsvrc2010_dataset(
                self.config, canonical_split, transform
            )
        if self._dataset_name == "ilsvrc2012":
            return _get_ilsvrc2012_dataset(
                self.config, canonical_split, transform
            )
        if self._dataset_name == "fall2011":
            return _get_fall2011_dataset(
                self.config, canonical_split, transform
            )
        if self._dataset_name == "fall2009":
            return _get_fall2009_dataset(
                self.config, canonical_split, transform
            )
        raise ValueError(f"Unsupported dataset identifier: {self._dataset_name!r}.")

    def build_dataloader(
        self,
        split: str | None = None,
        distributed: bool = False,
        shuffle: bool | None = None,
        transform: Callable | None = None,
    ) -> DataLoader:
        """Build a configuration-driven PyTorch data loader.

        Args:
            split: Optional split override.
            distributed: Whether to use a ``DistributedSampler``.
            shuffle: Optional shuffle override.  Training data is shuffled by
                default; validation and test data are not shuffled.
            transform: Optional dataset transform override.

        Returns:
            A configured data loader.
        """
        canonical_split = resolve_split(self.config, split)
        dataset = self.build_dataset(
            split=canonical_split,
            transform=transform,
        )
        loader_config = _resolve_loader_config(self.config)
        batch_size = _resolve_batch_size(self.config)
        num_workers = int(loader_config.get("num_workers", 0))
        if num_workers < 0:
            raise ValueError("num_workers must be non-negative.")
        pin_memory = bool(loader_config.get("pin_memory", False))
        persistent_workers = bool(loader_config.get("persistent_workers", False))
        prefetch_factor = loader_config.get("prefetch_factor")
        drop_last = bool(loader_config.get("drop_last", False))

        should_shuffle = canonical_split == "train" if shuffle is None else bool(shuffle)
        sampler: DistributedSampler | None = None
        if distributed:
            sampler = DistributedSampler(
                dataset,
                shuffle=should_shuffle,
                seed=self._seed,
                drop_last=drop_last,
            )
            should_shuffle = False

        generator = torch.Generator()
        generator.manual_seed(self._seed)
        kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "shuffle": should_shuffle,
            "sampler": sampler,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "drop_last": drop_last,
            "worker_init_fn": worker_init_fn,
            "generator": generator,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = persistent_workers
            if prefetch_factor is not None:
                factor = int(prefetch_factor)
                if factor <= 0:
                    raise ValueError("prefetch_factor must be positive.")
                kwargs["prefetch_factor"] = factor
        return DataLoader(dataset, **kwargs)


class DataLoaderFactory:
    """Facade that delegates loader construction to :class:`DatasetFactory`."""

    def __init__(
        self,
        config: Mapping[str, Any],
        factory: DatasetFactory | None = None,
    ) -> None:
        """Initialize the loader factory.

        Args:
            config: Fully resolved configuration mapping.
            factory: Optional preconstructed dataset factory.
        """
        self.config: dict[str, Any] = dict(config)
        self.factory = factory if factory is not None else DatasetFactory(config)

    def build(
        self,
        split: str | None = None,
        distributed: bool = False,
        shuffle: bool | None = None,
        transform: Callable | None = None,
    ) -> DataLoader:
        """Delegate data-loader construction to the dataset factory."""
        return self.factory.build_dataloader(
            split=split,
            distributed=distributed,
            shuffle=shuffle,
            transform=transform,
        )


def build_dataset(
    config: Mapping[str, Any],
    split: str | None = None,
    transform: Callable | None = None,
) -> Dataset:
    """Build a concrete dataset from a resolved configuration."""
    return DatasetFactory(config).build_dataset(
        split=split,
        transform=transform,
    )


def build_dataloader(
    config: Mapping[str, Any],
    split: str | None = None,
    distributed: bool = False,
    shuffle: bool | None = None,
    transform: Callable | None = None,
) -> DataLoader:
    """Build a configuration-driven data loader."""
    return DatasetFactory(config).build_dataloader(
        split=split,
        distributed=distributed,
        shuffle=shuffle,
        transform=transform,
    )


def build_train_loader(
    config: Mapping[str, Any],
    distributed: bool = False,
) -> DataLoader:
    """Build the training data loader."""
    return build_dataloader(
        config,
        split="train",
        distributed=distributed,
    )


def build_validation_loader(
    config: Mapping[str, Any],
    distributed: bool = False,
) -> DataLoader:
    """Build the validation data loader."""
    return build_dataloader(
        config,
        split="validation",
        distributed=distributed,
    )


def build_test_loader(
    config: Mapping[str, Any],
    distributed: bool = False,
) -> DataLoader:
    """Build the test data loader."""
    return build_dataloader(
        config,
        split="test",
        distributed=distributed,
    )