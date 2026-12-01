## evaluation/features.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:  # FAISS is optional: an exact NumPy fallback provides the same results.
    import faiss
except ImportError:  # pragma: no cover - exercised when FAISS is unavailable
    faiss = None  # type: ignore[assignment]
import numpy as np
import torch


class FeatureExtractionResult:
    """Cached final-hidden-layer features and associated metadata."""

    def __init__(
        self,
        features: np.ndarray,
        sample_ids: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        feature_dim: int = 4096,
    ) -> None:
        feature_array = np.asarray(features)
        if feature_array.ndim != 2:
            raise ValueError(
                f"features must have shape [N, D], got {feature_array.shape}"
            )
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        if feature_array.shape[1] != feature_dim:
            raise ValueError(
                "feature_dim does not match the feature matrix: "
                f"{feature_dim} != {feature_array.shape[1]}"
            )
        if sample_ids is not None:
            sample_ids = np.asarray(sample_ids)
            if sample_ids.ndim != 1 or sample_ids.shape[0] != feature_array.shape[0]:
                raise ValueError("sample_ids must have shape [N]")
        if labels is not None:
            labels = np.asarray(labels)
            if labels.ndim != 1 or labels.shape[0] != feature_array.shape[0]:
                raise ValueError("labels must have shape [N]")

        self.features = feature_array
        self.sample_ids = sample_ids
        self.labels = labels
        self.feature_dim = int(feature_dim)

    def save(self, path: Path | str) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        payload: Dict[str, np.ndarray] = {
            "features": self.features,
            "feature_dim": np.asarray(self.feature_dim, dtype=np.int64),
        }
        if self.labels is not None:
            payload["labels"] = self.labels
        if self.sample_ids is not None:
            payload["sample_ids"] = self.sample_ids

        np.savez_compressed(output_path, **payload)
        return output_path

    def load(self, path: Path | str) -> "FeatureExtractionResult":
        input_path = Path(path)
        with np.load(input_path, allow_pickle=False) as cache:
            if "features" not in cache:
                raise ValueError("feature cache is missing the 'features' array")
            features = np.asarray(cache["features"])
            if "feature_dim" not in cache:
                feature_dim = int(features.shape[1]) if features.ndim == 2 else 0
            else:
                feature_dim = int(np.asarray(cache["feature_dim"]).reshape(-1)[0])
            labels = np.asarray(cache["labels"]) if "labels" in cache else None
            sample_ids = (
                np.asarray(cache["sample_ids"]) if "sample_ids" in cache else None
            )

        return FeatureExtractionResult(
            features=features,
            sample_ids=sample_ids,
            labels=labels,
            feature_dim=feature_dim,
        )


class NearestNeighborResult:
    """Retrieval results for one query."""

    def __init__(
        self,
        query_index: int,
        neighbor_indices: List[int],
        distances: List[float],
        neighbor_labels: Optional[List[int]] = None,
    ) -> None:
        if len(neighbor_indices) != len(distances):
            raise ValueError("neighbor_indices and distances must have equal length")
        if neighbor_labels is not None and len(neighbor_labels) != len(distances):
            raise ValueError("neighbor_labels must have the same length as distances")
        if any(
            left > right for left, right in zip(distances[:-1], distances[1:])
        ):
            raise ValueError("distances must be sorted in ascending order")

        self.query_index = int(query_index)
        self.neighbor_indices = [int(index) for index in neighbor_indices]
        self.distances = [float(distance) for distance in distances]
        self.neighbor_labels = (
            None
            if neighbor_labels is None
            else [int(label) for label in neighbor_labels]
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_index": self.query_index,
            "neighbor_indices": self.neighbor_indices,
            "distances": self.distances,
            "neighbor_labels": self.neighbor_labels,
        }


class _NumpyIndexFlatL2:
    """Exact NumPy stand-in for ``faiss.IndexFlatL2``.

    Implements the small subset of the FAISS API used by
    :class:`EuclideanFeatureIndex`: ``reset()``, ``add()`` and ``search()``.
    ``search`` returns squared L2 distances and neighbor indices, matching
    FAISS semantics exactly.
    """

    def __init__(self, dimension: int) -> None:
        self.d = int(dimension)
        self._vectors = np.empty((0, self.d), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return int(self._vectors.shape[0])

    def reset(self) -> None:
        self._vectors = np.empty((0, self.d), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        array = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
        if array.ndim != 2 or array.shape[1] != self.d:
            raise ValueError(
                f"vectors must have shape [N, {self.d}], got {array.shape}"
            )
        if self._vectors.shape[0] == 0:
            self._vectors = array
        else:
            self._vectors = np.vstack([self._vectors, array])

    def search(
        self,
        queries: np.ndarray,
        k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        query_array = np.ascontiguousarray(np.asarray(queries, dtype=np.float32))
        if query_array.ndim != 2 or query_array.shape[1] != self.d:
            raise ValueError(
                f"queries must have shape [Q, {self.d}], got {query_array.shape}"
            )
        if self._vectors.shape[0] == 0:
            raise ValueError("cannot search an empty feature index")

        distances = euclidean_distances(query_array, self._vectors) ** 2
        indices = np.argsort(distances, axis=1, kind="stable")[:, : int(k)]
        squared = np.take_along_axis(distances, indices, axis=1)
        return squared.astype(np.float32), indices.astype(np.int64)


def _make_flat_index(dimension: int) -> Any:
    """Create the fastest available exact L2 index for ``dimension``."""
    if faiss is not None:
        return faiss.IndexFlatL2(int(dimension))
    return _NumpyIndexFlatL2(int(dimension))


class EuclideanFeatureIndex:
    """Exact Euclidean feature index (FAISS IndexFlatL2 when available)."""
    """Exact Euclidean feature index backed by FAISS IndexFlatL2."""

    def __init__(self, dimension: int, use_faiss: bool = True) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")

        self.dimension = int(dimension)
        self.use_faiss = bool(use_faiss)
        self.index: Optional[Any] = None
        self.num_vectors = 0

        if self.use_faiss:
            self.index = _make_flat_index(self.dimension)

    def build(self, features: np.ndarray) -> None:
        feature_array = np.asarray(features)
        if feature_array.ndim != 2:
            raise ValueError(
                f"features must have shape [N, D], got {feature_array.shape}"
            )
        if feature_array.shape[1] != self.dimension:
            raise ValueError(
                f"expected feature dimension {self.dimension}, "
                f"got {feature_array.shape[1]}"
            )

        contiguous = np.ascontiguousarray(feature_array, dtype=np.float32)
        if not np.isfinite(contiguous).all():
            raise ValueError("features must contain only finite values")

        if self.use_faiss:
            if self.index is None:
                self.index = _make_flat_index(self.dimension)
            self.index.reset()
            self.index.add(contiguous)
        self.num_vectors = int(contiguous.shape[0])

    def search(
        self,
        queries: np.ndarray,
        k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}")
        if not self.use_faiss or self.index is None:
            raise RuntimeError(
                "the FAISS index has not been built; call build() before search()"
            )

        query_array = np.asarray(queries)
        if query_array.ndim != 2:
            raise ValueError(
                f"queries must have shape [Q, D], got {query_array.shape}"
            )
        if query_array.shape[1] != self.dimension:
            raise ValueError(
                f"expected query dimension {self.dimension}, "
                f"got {query_array.shape[1]}"
            )
        if self.num_vectors == 0:
            raise ValueError("cannot search an empty feature index")

        contiguous = np.ascontiguousarray(query_array, dtype=np.float32)
        if not np.isfinite(contiguous).all():
            raise ValueError("queries must contain only finite values")

        requested_k = min(int(k), self.num_vectors)
        squared_distances, indices = self.index.search(contiguous, requested_k)
        distances = np.sqrt(np.maximum(squared_distances, 0.0)).astype(np.float32)

        if requested_k < int(k):
            padding = int(k) - requested_k
            indices = np.pad(indices, ((0, 0), (0, padding)), constant_values=-1)
            distances = np.pad(distances, ((0, 0), (0, padding)), constant_values=np.inf)

        return indices.astype(np.int64), distances.astype(np.float32)

    def search_bruteforce(
        self,
        queries: np.ndarray,
        database: np.ndarray,
        k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        indices, distances = nearest_neighbors(queries, database, k=k)
        return indices, distances


class FeatureExtractor:
    """Extract final hidden-layer activations from a CNN."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device | str,
        feature_dim: int = 4096,
    ) -> None:
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        if not (
            hasattr(model, "forward_features")
            or hasattr(model, "extract_features")
            or isinstance(getattr(model, "forward", None), Mapping)
        ):
            raise TypeError(
                "model must expose forward_features(), extract_features(), or a "
                "factory-provided forward output containing 'features'"
            )

        self.model = model.to(device)
        self.device = torch.device(device)
        self.feature_dim = int(feature_dim)
        self.model.eval()

    def _extract_tensor(self, images: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "forward_features"):
            output = self.model.forward_features(images)
        elif hasattr(self.model, "extract_features"):
            output = self.model.extract_features(images)
        else:
            output = self.model(images)
            if isinstance(output, Mapping):
                if "features" not in output:
                    raise TypeError(
                        "model output mapping does not contain a 'features' tensor"
                    )
                output = output["features"]

        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"feature extraction returned {type(output).__name__}, expected Tensor"
            )
        if output.ndim != 2:
            raise ValueError(
                f"features must have shape [B, D], got {tuple(output.shape)}"
            )
        if output.shape[1] != self.feature_dim:
            raise ValueError(
                f"expected feature dimension {self.feature_dim}, "
                f"got {output.shape[1]}"
            )
        return output

    def extract(self, images: torch.Tensor) -> np.ndarray:
        if images.ndim != 4:
            raise ValueError(
                f"images must have shape [B, C, H, W], got {tuple(images.shape)}"
            )

        image_batch = images.to(self.device, non_blocking=True)
        with torch.inference_mode():
            features = self._extract_tensor(image_batch)
            feature_array = features.detach().float().cpu().numpy()

        if feature_array.shape[1] != self.feature_dim:
            raise ValueError(
                f"expected feature dimension {self.feature_dim}, "
                f"got {feature_array.shape[1]}"
            )
        return np.ascontiguousarray(feature_array, dtype=np.float32)

    def extract_dataset(
        self,
        dataloader: torch.utils.data.DataLoader,
        collect_labels: bool = True,
        collect_sample_ids: bool = True,
    ) -> FeatureExtractionResult:
        feature_batches: List[np.ndarray] = []
        label_batches: List[np.ndarray] = []
        sample_id_batches: List[np.ndarray] = []

        for batch in dataloader:
            if isinstance(batch, Mapping):
                images = batch["image"]
                labels = batch.get("label")
                sample_ids = batch.get("sample_id")
            elif isinstance(batch, (tuple, list)):
                if not batch:
                    raise ValueError("dataloader yielded an empty batch")
                images = batch[0]
                labels = batch[1] if len(batch) > 1 else None
                sample_ids = batch[2] if len(batch) > 2 else None
            else:
                raise TypeError(
                    "dataloader batches must be mappings or sequences"
                )

            features = self.extract(images)
            feature_batches.append(features)

            if collect_labels and labels is not None:
                label_batches.append(
                    np.asarray(
                        labels.detach().cpu().numpy()
                        if isinstance(labels, torch.Tensor)
                        else labels,
                        dtype=np.int64,
                    )
                )

            if collect_sample_ids and sample_ids is not None:
                sample_id_batches.append(np.asarray(sample_ids))

        features_array = (
            np.concatenate(feature_batches, axis=0)
            if feature_batches
            else np.empty((0, self.feature_dim), dtype=np.float32)
        )
        labels_array = (
            np.concatenate(label_batches, axis=0)
            if label_batches
            else None
        )
        sample_ids_array = (
            np.concatenate(sample_id_batches, axis=0)
            if sample_id_batches
            else None
        )

        return FeatureExtractionResult(
            features=features_array,
            sample_ids=sample_ids_array,
            labels=labels_array,
            feature_dim=self.feature_dim,
        )


def extract_features(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device | str,
    feature_dim: int = 4096,
) -> FeatureExtractionResult:
    """Extract final-hidden features from an entire dataset."""
    extractor = FeatureExtractor(
        model=model,
        device=device,
        feature_dim=feature_dim,
    )
    return extractor.extract_dataset(dataloader)


def save_feature_cache(result: FeatureExtractionResult, path: Path | str) -> Path:
    """Save a compressed NumPy feature cache."""
    return result.save(path)


def load_feature_cache(path: Path | str) -> FeatureExtractionResult:
    """Load and validate a cached feature matrix."""
    input_path = Path(path)
    with np.load(input_path, allow_pickle=False) as cache:
        if "features" not in cache:
            raise ValueError("feature cache is missing the 'features' array")
        features = np.asarray(cache["features"])
        if "feature_dim" not in cache:
            feature_dim = int(features.shape[1]) if features.ndim == 2 else 0
        else:
            feature_dim = int(np.asarray(cache["feature_dim"]).reshape(-1)[0])
        labels = np.asarray(cache["labels"]) if "labels" in cache else None
        sample_ids = (
            np.asarray(cache["sample_ids"]) if "sample_ids" in cache else None
        )

    return FeatureExtractionResult(
        features=features,
        sample_ids=sample_ids,
        labels=labels,
        feature_dim=feature_dim,
    )


def euclidean_distances(
    queries: np.ndarray,
    database: np.ndarray,
) -> np.ndarray:
    """Compute pairwise Euclidean distances without materializing all differences."""
    query_array = np.asarray(queries, dtype=np.float32)
    database_array = np.asarray(database, dtype=np.float32)

    if query_array.ndim != 2:
        raise ValueError(
            f"queries must have shape [Q, D], got {query_array.shape}"
        )
    if database_array.ndim != 2:
        raise ValueError(
            f"database must have shape [N, D], got {database_array.shape}"
        )
    if query_array.shape[1] != database_array.shape[1]:
        raise ValueError(
            "queries and database must have the same feature dimension"
        )
    if not np.isfinite(query_array).all() or not np.isfinite(database_array).all():
        raise ValueError("features must contain only finite values")

    query_count = int(query_array.shape[0])
    database_count = int(database_array.shape[0])
    distances = np.empty((query_count, database_count), dtype=np.float32)

    if database_count == 0:
        return distances

    # The chunk size bounds temporary memory while preserving the direct formula.
    chunk_size = max(1, min(database_count, 8192))
    database_norm = np.sum(database_array * database_array, axis=1)

    for start in range(0, database_count, chunk_size):
        end = min(start + chunk_size, database_count)
        database_chunk = database_array[start:end]
        differences = query_array[:, None, :] - database_chunk[None, :, :]
        squared = np.sum(differences * differences, axis=2)
        distances[:, start:end] = np.sqrt(np.maximum(squared, 0.0))

    return distances


def nearest_neighbors(
    query_features: np.ndarray,
    database_features: np.ndarray,
    k: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find exact Euclidean nearest neighbors with deterministic tie breaking."""
    if not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")

    query_array = np.asarray(query_features, dtype=np.float32)
    database_array = np.asarray(database_features, dtype=np.float32)

    if query_array.ndim != 2:
        raise ValueError(
            f"query_features must have shape [Q, D], got {query_array.shape}"
        )
    if database_array.ndim != 2:
        raise ValueError(
            f"database_features must have shape [N, D], got {database_array.shape}"
        )
    if query_array.shape[1] != database_array.shape[1]:
        raise ValueError(
            "query_features and database_features must have the same dimension"
        )
    if database_array.shape[0] == 0:
        raise ValueError("database_features must contain at least one vector")
    if not np.isfinite(query_array).all() or not np.isfinite(database_array).all():
        raise ValueError("features must contain only finite values")

    distances = euclidean_distances(query_array, database_array)
    requested_k = min(int(k), database_array.shape[0])

    all_indices = np.arange(database_array.shape[0], dtype=np.int64)
    neighbor_indices = np.empty(
        (query_array.shape[0], requested_k), dtype=np.int64
    )
    neighbor_distances = np.empty(
        (query_array.shape[0], requested_k), dtype=np.float32
    )

    for query_index in range(query_array.shape[0]):
        # lexsort uses the last key as primary: distance ascending, then index.
        order = np.lexsort((all_indices, distances[query_index]))
        selected = order[:requested_k]
        neighbor_indices[query_index] = selected
        neighbor_distances[query_index] = distances[query_index, selected]

    return neighbor_indices, neighbor_distances


def search_feature_index(
    index: EuclideanFeatureIndex,
    query_features: np.ndarray,
    k: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Search an exact FAISS IndexFlatL2 and convert squared distances to L2."""
    if not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    if not index.use_faiss:
        raise ValueError("search_feature_index requires a FAISS-backed index")
    return index.search(query_features, int(k))


def retrieve_neighbors(
    query_features: np.ndarray,
    database_features: np.ndarray,
    k: int = 6,
    use_faiss: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retrieve neighbors using exact FAISS or exact NumPy search."""
    if use_faiss:
        query_array = np.asarray(query_features, dtype=np.float32)
        database_array = np.asarray(database_features, dtype=np.float32)
        if query_array.ndim != 2 or database_array.ndim != 2:
            raise ValueError("query and database features must be rank-two arrays")
        if query_array.shape[1] != database_array.shape[1]:
            raise ValueError(
                "query_features and database_features must have the same dimension"
            )
        index = EuclideanFeatureIndex(
            dimension=int(database_array.shape[1]),
            use_faiss=True,
        )
        index.build(database_array)
        return search_feature_index(index, query_array, k=k)
    return nearest_neighbors(query_features, database_features, k=k)


def write_neighbor_results(
    results: Sequence[NearestNeighborResult],
    path: Path | str,
    query_ids: Optional[Sequence[Any]] = None,
    database_ids: Optional[Sequence[Any]] = None,
) -> Path:
    """Write nearest-neighbor retrieval results as JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if query_ids is not None and len(query_ids) != len(results):
        raise ValueError("query_ids must have one identifier per query result")

    query_payload: List[Dict[str, Any]] = []
    for result_index, result in enumerate(results):
        payload: Dict[str, Any] = result.to_dict()
        if query_ids is not None:
            payload["query_id"] = query_ids[result_index]

        if database_ids is not None:
            payload["neighbor_database_ids"] = [
                database_ids[index] if index >= 0 else None
                for index in result.neighbor_indices
            ]
        query_payload.append(payload)

    document = {
        "feature_dim": 4096,
        "distance": "euclidean",
        "queries": query_payload,
    }
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(document, output_file, indent=2, sort_keys=True)
        output_file.write("\n")
    return output_path