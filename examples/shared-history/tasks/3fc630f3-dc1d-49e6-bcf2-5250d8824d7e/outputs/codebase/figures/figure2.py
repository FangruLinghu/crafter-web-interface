## figures/figure2.py
"""Generate the eight-layer CNN schematic with its two-GPU partition (Figure 2).

The figure is an architecture schematic: it renders the eight weight-bearing
layers of the paper's network, the 1000-way softmax, the per-layer neuron
counts, the placement of each layer segment on GPU 1 and GPU 2, the
cross-GPU connectivity boundaries, and the positions of local response
normalization and overlapping max pooling.

All architectural numbers are read from the resolved configuration and from
the model implementations in :mod:`model.cnn` and :mod:`model.two_gpu`.
Nothing about the network is re-implemented here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from model.cnn import AlexNetCNN
from model.factory import build_model, describe_model
from model.two_gpu import TwoGPUAlexNetCNN, build_two_gpu


__all__ = [
    "Figure2Generator",
    "generate_figure2",
    "run_figure2",
    "main",
]


#: Canonical ordering of the weighted layers rendered in the schematic.
LAYER_ORDER: tuple[str, ...] = (
    "conv1",
    "conv2",
    "conv3",
    "conv4",
    "conv5",
    "fc1",
    "fc2",
    "output",
)

#: Human-readable titles of the rendered boxes.
LAYER_TITLES: dict[str, str] = {
    "input": "Input\n224x224x3",
    "conv1": "Conv1\n96 kernels, 11x11x3, stride 4",
    "conv2": "Conv2\n256 kernels, 5x5x48",
    "conv3": "Conv3\n384 kernels, 3x3x256",
    "conv4": "Conv4\n384 kernels, 3x3x192",
    "conv5": "Conv5\n256 kernels, 3x3x192",
    "fc1": "FC1\n4096 units",
    "fc2": "FC2\n4096 units",
    "output": "Output projection\n1000 units",
    "softmax": "Softmax\n1000-way",
}

#: Fallback per-layer neuron counts used only when the resolved configuration
#: omits the reported counts.  These are the counts stated in the paper.
DEFAULT_NEURON_COUNTS: dict[str, int] = {
    "input": 150528,
    "conv1": 253440,
    "conv2": 186624,
    "conv3": 64896,
    "conv4": 64896,
    "conv5": 43264,
    "fc1": 4096,
    "fc2": 4096,
    "output": 1000,
}

#: Per-layer GPU connectivity taken from the paper's restricted partition.
DEFAULT_CONNECTIVITY: dict[str, str] = {
    "conv1": "same_gpu",
    "conv2": "same_gpu",
    "conv3": "cross_gpu",
    "conv4": "same_gpu",
    "conv5": "same_gpu",
    "fc1": "global",
    "fc2": "global",
    "output": "global",
}


def _resolve_model_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the ``model`` section of a resolved configuration."""
    model = config.get("model", config)
    if not isinstance(model, Mapping):
        raise TypeError("configuration['model'] must be a mapping.")
    return model


def _resolve_neuron_counts(
    config: Mapping[str, Any],
    model_config: Mapping[str, Any],
) -> dict[str, int]:
    """Return the per-layer neuron counts from the resolved configuration."""
    reported = model_config.get("reported_neuron_counts", {})
    counts: dict[str, int] = {}
    for key in DEFAULT_NEURON_COUNTS:
        value = None
        if isinstance(reported, Mapping):
            value = reported.get(key)
        if value is None:
            value = DEFAULT_NEURON_COUNTS[key]
        counts[key] = int(value)
    return counts


def _resolve_connectivity(
    model_config: Mapping[str, Any],
) -> dict[str, str]:
    """Return the per-layer GPU connectivity description."""
    partition = model_config.get("gpu_partition", {})
    connectivity: dict[str, str] = dict(DEFAULT_CONNECTIVITY)
    if isinstance(partition, Mapping):
        for layer in ("conv1", "conv2", "conv3", "conv4", "conv5"):
            entry = partition.get(layer)
            if isinstance(entry, Mapping):
                value = entry.get("connectivity")
                if value is not None:
                    connectivity[layer] = str(value)
        fully_connected = partition.get("fully_connected")
        if isinstance(fully_connected, Mapping):
            value = fully_connected.get("connectivity")
            if value is not None:
                connectivity["fc1"] = str(value)
                connectivity["fc2"] = str(value)
                connectivity["output"] = str(value)
    return connectivity


def _resolve_lrn_placement(
    model_config: Mapping[str, Any],
) -> list[str]:
    """Return the layers that receive local response normalization."""
    lrn = model_config.get("local_response_normalization", {})
    if not isinstance(lrn, Mapping):
        return []
    if not bool(lrn.get("enabled", True)):
        return []
    placement = lrn.get("placement", [])
    if isinstance(placement, Sequence) and not isinstance(placement, (str, bytes)):
        return [str(item) for item in placement]
    return []


def _resolve_pooling_placement(
    model_config: Mapping[str, Any],
) -> list[str]:
    """Return the layers that receive overlapping max pooling."""
    pooling = model_config.get("pooling", {})
    if not isinstance(pooling, Mapping):
        return []
    placement = pooling.get("placement", [])
    if isinstance(placement, Sequence) and not isinstance(placement, (str, bytes)):
        return [str(item) for item in placement]
    return []


def _placement_targets(placement: Sequence[str], layer_names: Sequence[str]) -> set[str]:
    """Map human-readable placement labels onto layer identifiers."""
    targets: set[str] = set()
    for label in placement:
        normalized = str(label).lower()
        for name in layer_names:
            if name in normalized:
                targets.add(name)
    return targets


class Figure2Generator:
    """Render the paper's CNN architecture schematic with its GPU partition."""

    def __init__(
        self,
        config: Mapping[str, Any],
        output_dir: Path,
        *,
        dpi: int = 300,
    ) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping.")
        self.config: dict[str, Any] = dict(config)
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.dpi = int(dpi)

        self.model_config = _resolve_model_config(self.config)
        self.neuron_counts = _resolve_neuron_counts(self.config, self.model_config)
        self.connectivity = _resolve_connectivity(self.model_config)
        self.lrn_layers = _placement_targets(
            _resolve_lrn_placement(self.model_config), LAYER_ORDER
        )
        self.pooling_layers = _placement_targets(
            _resolve_pooling_placement(self.model_config), LAYER_ORDER
        )
        self.num_gpus = int(
            self.model_config.get("gpu_partition", {}).get("num_gpus", 2)
            if isinstance(self.model_config.get("gpu_partition", {}), Mapping)
            else 2
        )

    # ------------------------------------------------------------------
    # Model introspection
    # ------------------------------------------------------------------
    def build_reference_models(self) -> dict[str, Any]:
        """Construct the canonical and two-GPU models for metadata checks."""
        models: dict[str, Any] = {}
        try:
            models["standard"] = AlexNetCNN(self.config)
        except Exception:  # pragma: no cover - metadata is best effort.
            models["standard"] = None
        try:
            models["two_gpu"] = build_two_gpu(self.config)
        except Exception:  # pragma: no cover - metadata is best effort.
            models["two_gpu"] = None
        return models

    def architecture_summary(self) -> dict[str, Any]:
        """Return a JSON-serializable description of the rendered schematic."""
        summary: dict[str, Any] = {
            "figure": "figure2",
            "weighted_layers": 8,
            "layer_order": list(LAYER_ORDER),
            "neuron_counts": dict(self.neuron_counts),
            "connectivity": dict(self.connectivity),
            "gpu_partition": {
                "num_gpus": self.num_gpus,
                "conv1_kernels_per_gpu": int(
                    self.model_config.get("gpu_partition", {}).get(
                        "conv1_kernels_per_gpu", 48
                    )
                    if isinstance(self.model_config.get("gpu_partition", {}), Mapping)
                    else 48
                ),
            },
            "local_response_normalization": sorted(self.lrn_layers),
            "overlapping_pooling": sorted(self.pooling_layers),
        }
        try:
            model = build_model(self.config)
            summary["model"] = describe_model(model)
        except Exception:  # pragma: no cover - metadata is best effort.
            summary["model"] = None
        return summary

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _box_centers(self) -> dict[str, tuple[float, float]]:
        """Return the normalized drawing coordinates of every box."""
        centers: dict[str, tuple[float, float]] = {}
        names = ["input", *LAYER_ORDER, "softmax"]
        total = len(names)
        for index, name in enumerate(names):
            x = 0.04 + index * (0.92 / (total - 1))
            centers[name] = (x, 0.5)
        return centers

    def _draw_gpu_columns(self, axes: plt.Axes) -> None:
        """Shade the GPU 1 and GPU 2 columns of the schematic."""
        height = 0.34
        gpu1 = Rectangle((0.0, 0.5 - height), 0.5, height, facecolor="#dbe9f6",
                         edgecolor="#4a6fa5", linewidth=1.2, alpha=0.45, zorder=0)
        gpu2 = Rectangle((0.5, 0.5 - height), 0.5, height, facecolor="#f6e3d3",
                         edgecolor="#a5673f", linewidth=1.2, alpha=0.45, zorder=0)
        axes.add_patch(gpu1)
        axes.add_patch(gpu2)
        axes.text(0.25, 0.5 + height / 2 + 0.02, "GPU 1", ha="center",
                  va="center", fontsize=11, fontweight="bold", color="#2c4a7a")
        axes.text(0.75, 0.5 + height / 2 + 0.02, "GPU 2", ha="center",
                  va="center", fontsize=11, fontweight="bold", color="#7a4527")

    def _draw_box(
        self,
        axes: plt.Axes,
        center: tuple[float, float],
        title: str,
        neuron_count: int,
        *,
        color: str = "#ffffff",
        edgecolor: str = "#333333",
        width: float = 0.075,
        height: float = 0.20,
    ) -> None:
        """Draw one labeled layer box."""
        x, y = center
        box = Rectangle(
            (x - width / 2.0, y - height / 2.0),
            width,
            height,
            facecolor=color,
            edgecolor=edgecolor,
            linewidth=1.4,
            zorder=3,
        )
        axes.add_patch(box)
        axes.text(x, y + 0.02, title, ha="center", va="center", fontsize=6.5,
                  zorder=4, linespacing=1.25)
        axes.text(x, y - 0.055, f"{neuron_count:,} neurons", ha="center",
                  va="center", fontsize=5.5, color="#555555", zorder=4)

    def _draw_arrow(
        self,
        axes: plt.Axes,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        color: str = "#333333",
        style: str = "-",
        linewidth: float = 1.2,
        label: str | None = None,
    ) -> None:
        """Draw one directed connection arrow."""
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linestyle=style,
            linewidth=linewidth,
            color=color,
            zorder=2,
        )
        axes.add_patch(arrow)
        if label is not None:
            axes.text(
                (start[0] + end[0]) / 2.0,
                (start[1] + end[1]) / 2.0 + 0.045,
                label,
                ha="center",
                va="center",
                fontsize=5,
                color=color,
            )

    def _layer_color(self, layer: str) -> tuple[str, str]:
        """Return the fill and edge colors used for one layer box."""
        if layer in self.lrn_layers:
            return "#e8f6e8", "#3f7a3f"
        if layer in self.pooling_layers:
            return "#fdf3d8", "#9a7b1f"
        if layer.startswith("conv"):
            return "#eef2fb", "#3a4b7a"
        return "#f2f2f2", "#444444"

    def render(self) -> Path:
        """Render the schematic and write the PNG artifact."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        centers = self._box_centers()

        figure, axes = plt.subplots(figsize=(16.0, 6.0))
        axes.set_xlim(0.0, 1.0)
        axes.set_ylim(0.0, 1.0)
        axes.axis("off")
        self._draw_gpu_columns(axes)

        # Input and output boxes.
        self._draw_box(
            axes,
            centers["input"],
            LAYER_TITLES["input"],
            self.neuron_counts["input"],
            color="#ffffff",
            edgecolor="#333333",
        )
        self._draw_box(
            axes,
            centers["softmax"],
            LAYER_TITLES["softmax"],
            self.neuron_counts["output"],
            color="#ffffff",
            edgecolor="#333333",
        )

        # Weighted layer boxes.
        for layer in LAYER_ORDER:
            fill, edge = self._layer_color(layer)
            self._draw_box(
                axes,
                centers[layer],
                LAYER_TITLES[layer],
                self.neuron_counts[layer],
                color=fill,
                edgecolor=edge,
            )

        # Connections between consecutive layers.
        sequence = ["input", *LAYER_ORDER, "softmax"]
        for previous, current in zip(sequence, sequence[1:]):
            start = (centers[previous][0] + 0.0375, centers[previous][1])
            end = (centers[current][0] - 0.0375, centers[current][1])
            self._draw_arrow(axes, start, end)

        # Cross-GPU boundaries and per-layer connectivity annotations.
        cross_gpu = [
            layer
            for layer in LAYER_ORDER
            if self.connectivity.get(layer) == "cross_gpu"
        ]
        for layer in cross_gpu:
            x = centers[layer][0]
            axes.plot([x, x], [0.16, 0.84], color="#b03030", linestyle="--",
                      linewidth=1.4, zorder=1)
            axes.text(x, 0.13, "cross-GPU boundary", ha="center", va="center",
                      fontsize=6, color="#b03030", rotation=0)

        for layer in LAYER_ORDER:
            connectivity = self.connectivity.get(layer)
            if connectivity is None:
                continue
            x = centers[layer][0]
            axes.text(x, 0.08, connectivity.replace("_", " "), ha="center",
                      va="center", fontsize=5, color="#444444")

        # Normalization and pooling annotations.
        for layer in sorted(self.lrn_layers):
            x = centers[layer][0]
            axes.text(x, 0.89, "LRN", ha="center", va="center", fontsize=6,
                      color="#3f7a3f", fontweight="bold")
        for layer in sorted(self.pooling_layers):
            x = centers[layer][0]
            axes.text(x, 0.94, "pool", ha="center", va="center", fontsize=6,
                      color="#9a7b1f", fontweight="bold")

        # ReLU annotation applies to every weighted layer.
        axes.text(0.5, 0.99, "ReLU after every weighted layer", ha="center",
                  va="center", fontsize=8, color="#333333")

        axes.set_title(
            "Figure 2: Eight-layer CNN with the restricted two-GPU partition",
            fontsize=13,
            fontweight="bold",
            pad=18,
        )

        png_path = self.output_dir / "figure2.png"
        figure.savefig(png_path, dpi=self.dpi)
        plt.close(figure)
        return png_path

    def run(self) -> dict[str, Any]:
        """Render the figure and write every artifact."""
        summary = self.architecture_summary()
        png_path = self.render()
        pdf_path = self.output_dir / "figure2.pdf"
        if pdf_path.exists():
            pdf_path.unlink()

        # Re-render into PDF so both formats share the same layout.
        figure_paths = self._save_pdf()
        summary["artifacts"] = {
            "png": str(png_path),
            "pdf": str(figure_paths),
        }
        summary_path = self.output_dir / "figure2.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        summary["artifacts"]["summary"] = str(summary_path)
        return summary

    def _save_pdf(self) -> Path:
        """Write the schematic to a PDF file."""
        centers = self._box_centers()
        figure, axes = plt.subplots(figsize=(16.0, 6.0))
        axes.set_xlim(0.0, 1.0)
        axes.set_ylim(0.0, 1.0)
        axes.axis("off")
        self._draw_gpu_columns(axes)
        self._draw_box(axes, centers["input"], LAYER_TITLES["input"],
                       self.neuron_counts["input"])
        self._draw_box(axes, centers["softmax"], LAYER_TITLES["softmax"],
                       self.neuron_counts["output"])
        for layer in LAYER_ORDER:
            fill, edge = self._layer_color(layer)
            self._draw_box(axes, centers[layer], LAYER_TITLES[layer],
                           self.neuron_counts[layer], color=fill, edgecolor=edge)
        sequence = ["input", *LAYER_ORDER, "softmax"]
        for previous, current in zip(sequence, sequence[1:]):
            self._draw_arrow(
                axes,
                (centers[previous][0] + 0.0375, centers[previous][1]),
                (centers[current][0] - 0.0375, centers[current][1]),
            )
        for layer in LAYER_ORDER:
            if self.connectivity.get(layer) == "cross_gpu":
                x = centers[layer][0]
                axes.plot([x, x], [0.16, 0.84], color="#b03030",
                          linestyle="--", linewidth=1.4, zorder=1)
        axes.set_title(
            "Figure 2: Eight-layer CNN with the restricted two-GPU partition",
            fontsize=13,
            fontweight="bold",
            pad=18,
        )
        pdf_path = self.output_dir / "figure2.pdf"
        figure.savefig(pdf_path)
        plt.close(figure)
        return pdf_path


def generate_figure2(
    config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Generate Figure 2 from a resolved configuration.

    Args:
        config: Fully resolved experiment configuration.
        output_dir: Directory receiving the rendered and summary artifacts.

    Returns:
        A mapping describing the generated artifacts and the rendered
        architecture summary.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")
    generator = Figure2Generator(config, Path(output_dir))
    return generator.run()


def run_figure2(
    config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Compatibility entry point for programmatic Figure 2 generation."""
    return generate_figure2(config, output_dir)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for Figure 2 generation."""
    parser = argparse.ArgumentParser(
        description="Render the eight-layer CNN schematic with its two-GPU partition."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the resolved YAML configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/figures/figure2"),
        help="Directory receiving the rendered figure artifacts.",
    )
    args = parser.parse_args(argv)

    from utils.config import resolve_config

    config = resolve_config(args.config)
    result = generate_figure2(config, args.output_dir)
    print(json.dumps(result.get("artifacts", {}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())