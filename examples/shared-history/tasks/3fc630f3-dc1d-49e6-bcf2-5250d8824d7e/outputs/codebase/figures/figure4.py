## figures/figure4.py
"""Generate the qualitative classification and retrieval panels for Figure 4."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from data.factory import build_dataloader
from evaluation.features import FeatureExtractor, retrieve_neighbors
from evaluation.prediction import PatchPredictor
from model.factory import build_model
from utils.checkpoint import load_checkpoint


__all__ = ["generate_figure4", "run_figure4"]


def _resolve_checkpoint_path(config: Mapping[str, Any]) -> Path:
    """Resolve the configured Figure 4 checkpoint without inventing a path."""
    experiment = config.get("experiment", {})
    paths = config.get("paths", {})
    candidates: list[Any] = []

    if isinstance(experiment, Mapping):
        candidates.extend(
            [
                experiment.get("checkpoint_path"),
                experiment.get("checkpoint"),
            ]
        )
    candidates.extend(
        [
            config.get("checkpoint_path"),
            config.get("checkpoint"),
        ]
    )
    if isinstance(paths, Mapping):
        candidates.extend(
            [
                paths.get("best_checkpoint"),
                paths.get("checkpoint"),
                paths.get("latest_checkpoint"),
            ]
        )

    for candidate in candidates:
        if candidate is not None:
            return Path(str(candidate)).expanduser().resolve()
    raise ValueError(
        "Figure 4 requires an explicitly configured checkpoint path."
    )


def _resolve_class_names(config: Mapping[str, Any]) -> list[str]:
    """Load the configured class-name-to-index mapping."""
    data = config.get("data", {})
    experiment = config.get("experiment", {})
    candidates: list[Any] = []

    if isinstance(data, Mapping):
        candidates.extend(
            [
                data.get("class_mapping_path"),
                data.get("class_index_path"),
                data.get("class_mapping_file"),
            ]
        )
    if isinstance(experiment, Mapping):
        candidates.extend(
            [
                experiment.get("class_mapping_path"),
                experiment.get("class_index_path"),
            ]
        )

    mapping_path = next(
        (Path(str(value)).expanduser() for value in candidates if value is not None),
        None,
    )
    if mapping_path is None:
        raise ValueError(
            "Figure 4 requires an explicitly configured class mapping path."
        )
    if not mapping_path.is_file():
        raise FileNotFoundError(
            f"Figure 4 class mapping does not exist: {mapping_path}"
        )

    with mapping_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError("Figure 4 class mapping must contain an object.")

    class_mapping = payload.get("class_index", payload)
    if not isinstance(class_mapping, Mapping):
        raise ValueError("Figure 4 class mapping must contain an index mapping.")

    indexed_names: list[tuple[int, str]] = []
    for raw_name, raw_index in class_mapping.items():
        if isinstance(raw_index, Mapping):
            raw_name = raw_index.get("name", raw_index.get("wnid", raw_name))
        indexed_names.append((int(raw_index), str(raw_name)))
    indexed_names.sort(key=lambda item: item[0])
    return [name for _, name in indexed_names]


def _load_model(
    config: Mapping[str, Any],
    checkpoint_path: Path,
) -> torch.nn.Module:
    """Construct the configured model and restore its trusted checkpoint."""
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model = build_model(config)
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not contain model_state_dict."
        )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def _load_image(path: str | Path) -> np.ndarray:
    """Load one RGB image as a floating-point NumPy array."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def _render_classification_panel(
    axes: Sequence[plt.Axes],
    records: Sequence[Mapping[str, Any]],
    class_names: Sequence[str],
) -> None:
    """Render the eight qualitative top-five classification examples."""
    for axis, record in zip(axes, records):
        image = _load_image(record["image_path"])
        axis.imshow(image)
        axis.set_axis_off()

        predictions = record["top5"]
        labels = [
            f"{index}: {class_names[index]}" if index < len(class_names) else str(index)
            for index in predictions
        ]
        axis.set_title("\n".join(labels), fontsize=6, loc="left")

        correct_index = int(record["label"])
        if correct_index in predictions:
            probability = float(record["probabilities"][correct_index])
            axis.text(
                0.02,
                0.02,
                f"correct: {probability:.3f}",
                transform=axis.transAxes,
                color="red",
                fontsize=7,
                fontweight="bold",
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
            )


def _render_retrieval_panel(
    axes: np.ndarray,
    query_records: Sequence[Mapping[str, Any]],
    neighbor_indices: np.ndarray,
    train_samples: Sequence[Any],
) -> None:
    """Render five queries and their six nearest training images."""
    for row, query in enumerate(query_records):
        axis = axes[row, 0]
        axis.imshow(_load_image(query["image_path"]))
        axis.set_axis_off()
        axis.set_title("query", fontsize=7)

        for column, database_index in enumerate(neighbor_indices[row], start=1):
            sample = train_samples[int(database_index)]
            axis = axes[row, column]
            axis.imshow(_load_image(sample.image_path))
            axis.set_axis_off()
            axis.set_title(sample.class_name, fontsize=5)


def generate_figure4(
    config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Generate Figure 4 using the configured predictor and feature retriever.

    Args:
        config: Fully resolved experiment configuration.
        output_dir: Directory receiving the rendered and cached artifacts.

    Returns:
        A mapping describing the generated artifacts and query metadata.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    checkpoint_path = _resolve_checkpoint_path(config)
    class_names = _resolve_class_names(config)
    model = _load_model(config, checkpoint_path)

    test_loader = build_dataloader(config, split="test", shuffle=False)
    train_loader = build_dataloader(config, split="train", shuffle=False)

    predictor = PatchPredictor(model=model, device=None)
    test_records: list[dict[str, Any]] = []
    probabilities_batches: list[np.ndarray] = []

    with torch.inference_mode():
        for batch in test_loader:
            if not isinstance(batch, (tuple, list)) or len(batch) < 3:
                raise ValueError(
                    "Figure 4 test batches must contain images, labels, and metadata."
                )
            images, labels, metadata = batch[:3]
            probabilities = predictor.predict_probabilities(images)
            top5 = probabilities.topk(k=5, dim=1).indices.cpu().numpy()
            probabilities_batches.append(probabilities.cpu().numpy())

            for row, sample in enumerate(metadata):
                test_records.append(
                    {
                        "image_path": sample.image_path,
                        "label": int(labels[row].item()),
                        "class_name": sample.class_name,
                        "probabilities": probabilities[row].cpu().numpy(),
                        "top5": [int(index) for index in top5[row]],
                    }
                )

    if len(test_records) < 8:
        raise ValueError(
            "Figure 4 requires at least eight labeled test examples."
        )

    feature_extractor = FeatureExtractor(
        model=model,
        device="cpu",
        feature_dim=4096,
    )
    feature_result = feature_extractor.extract_dataset(
        train_loader,
        collect_labels=True,
        collect_sample_ids=False,
    )
    query_result = feature_extractor.extract(
        next(iter(test_loader))[0][:5]
    )
    neighbor_indices, neighbor_distances = retrieve_neighbors(
        query_result,
        feature_result.features,
        k=6,
        use_faiss=True,
    )

    train_dataset = train_loader.dataset
    train_samples = train_dataset.manifest.samples
    if len(train_samples) != feature_result.features.shape[0]:
        raise ValueError(
            "Feature rows and training dataset samples have different lengths."
        )

    selected_test_records = test_records[:8]
    selected_query_records = test_records[:5]

    figure = plt.figure(figsize=(16, 10), constrained_layout=True)
    classification_grid = figure.add_gridspec(
        2,
        4,
        left=0.02,
        right=0.46,
        top=0.94,
        bottom=0.04,
        wspace=0.12,
        hspace=0.12,
    )
    classification_axes = [
        figure.add_subplot(classification_grid[row // 4, row % 4])
        for row in range(8)
    ]
    _render_classification_panel(
        classification_axes,
        selected_test_records,
        class_names,
    )

    retrieval_grid = figure.add_gridspec(
        5,
        7,
        left=0.49,
        right=0.98,
        top=0.94,
        bottom=0.04,
        wspace=0.04,
        hspace=0.08,
    )
    retrieval_axes = np.array(
        [
            [figure.add_subplot(retrieval_grid[row, column]) for column in range(7)]
            for row in range(5)
        ]
    )
    _render_retrieval_panel(
        retrieval_axes,
        selected_query_records,
        neighbor_indices,
        train_samples,
    )

    png_path = destination / "figure4.png"
    pdf_path = destination / "figure4.pdf"
    figure.savefig(png_path, dpi=300)
    figure.savefig(pdf_path)
    plt.close(figure)

    features_path = destination / "features.npz"
    np.savez_compressed(
        features_path,
        query_features=query_result,
        training_features=feature_result.features,
        neighbor_indices=neighbor_indices,
        neighbor_distances=neighbor_distances,
        test_probabilities=np.concatenate(probabilities_batches, axis=0),
        test_labels=np.asarray(
            [record["label"] for record in test_records],
            dtype=np.int64,
        ),
        test_top5=np.asarray(
            [record["top5"] for record in test_records],
            dtype=np.int64,
        ),
    )

    return {
        "figure": "figure4",
        "checkpoint": str(checkpoint_path),
        "classification_examples": selected_test_records,
        "retrieval_queries": selected_query_records,
        "neighbor_indices": neighbor_indices.tolist(),
        "neighbor_distances": neighbor_distances.tolist(),
        "artifacts": {
            "png": str(png_path),
            "pdf": str(pdf_path),
            "features": str(features_path),
        },
    }


def run_figure4(
    config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Compatibility entry point for programmatic Figure 4 generation."""
    return generate_figure4(config, output_dir)