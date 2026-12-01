## figures/figure3.py
"""Generate Figure 3 by rendering the learned Conv1 kernels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from model.factory import build_model
from utils.checkpoint import load_checkpoint


__all__ = ["generate_figure3", "run_figure3", "main"]


def _resolve_checkpoint_path(config: Mapping[str, Any]) -> Path:
    """Resolve the configured Figure 3 checkpoint."""
    experiment = config.get("experiment", {})
    paths = config.get("paths", {})
    candidates: list[Any] = []

    if isinstance(experiment, Mapping):
        candidates.extend(
            [
                experiment.get("checkpoint_path"),
                experiment.get("checkpoint"),
                experiment.get("best_checkpoint"),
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
        "Figure 3 requires an explicitly configured checkpoint path."
    )


def _checkpoint_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    """Extract the model state dictionary from a supported checkpoint."""
    for key in ("model_state_dict", "state_dict", "model", "weights"):
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            return value
    raise ValueError(
        "Checkpoint does not contain a recognized model state dictionary."
    )


def _conv1_weight(model: nn.Module) -> torch.Tensor:
    """Return the learned Conv1 kernel tensor from a constructed model."""
    convolution = getattr(model, "conv1", None)
    if not isinstance(convolution, nn.Conv2d):
        raise TypeError("The configured model does not expose a Conv2d conv1 layer.")
    weight = convolution.weight.detach().cpu()
    if weight.ndim != 4 or weight.shape[1] != 3:
        raise ValueError(
            "Conv1 weights must have shape [kernels, 3, height, width]; "
            f"received {tuple(weight.shape)}."
        )
    return weight


def _kernel_image(kernel: torch.Tensor) -> np.ndarray:
    """Convert one RGB kernel into a displayable HWC array."""
    if kernel.shape != (3, 11, 11):
        raise ValueError(
            "Figure 3 requires 11-by-11 RGB Conv1 kernels; "
            f"received {tuple(kernel.shape)}."
        )
    array = kernel.permute(1, 2, 0).numpy().astype(np.float64)
    minimum = float(array.min())
    maximum = float(array.max())
    if maximum > minimum:
        array = (array - minimum) / (maximum - minimum)
    else:
        array = np.zeros_like(array)
    return array


def _render_kernels(
    weights: torch.Tensor,
    output_dir: Path,
    dpi: int,
) -> dict[str, str]:
    """Render all Conv1 kernels in their fixed checkpoint order."""
    if weights.shape[0] != 96:
        raise ValueError(
            f"Figure 3 requires exactly 96 Conv1 kernels; found {weights.shape[0]}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(8, 12, figsize=(18, 12))
    for kernel_index, axis in enumerate(axes.flat):
        axis.imshow(_kernel_image(weights[kernel_index]))
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(
            str(kernel_index + 1),
            fontsize=6,
            pad=1,
        )
        gpu = "GPU 1" if kernel_index < 48 else "GPU 2"
        axis.set_xlabel(gpu, fontsize=5, labelpad=1)

    figure.suptitle(
        "Figure 3: Learned first-layer convolutional kernels",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))

    png_path = output_dir / "figure3.png"
    pdf_path = output_dir / "figure3.pdf"
    figure.savefig(png_path, dpi=dpi)
    figure.savefig(pdf_path)
    plt.close(figure)

    return {
        "png": str(png_path),
        "pdf": str(pdf_path),
    }


def generate_figure3(
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    dpi: int = 300,
) -> dict[str, Any]:
    """Generate Figure 3 from a resolved experiment configuration.

    Args:
        config: Fully resolved Figure 3 experiment configuration.
        output_dir: Directory receiving the rendered artifacts.
        dpi: Resolution used for the PNG artifact.

    Returns:
        A summary containing the checkpoint, kernel ordering, and artifact paths.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer.")

    destination = Path(output_dir).expanduser().resolve()
    checkpoint_path = _resolve_checkpoint_path(config)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    state_dict = _checkpoint_state_dict(checkpoint)

    model = build_model(config)
    if not isinstance(model, nn.Module):
        raise TypeError("model.factory.build_model must return a torch.nn.Module.")

    state = model.state_dict()
    conv1_state = state.get("conv1.weight")
    if conv1_state is None:
        raise KeyError("The configured model does not contain conv1.weight.")
    checkpoint_conv1 = state_dict.get("conv1.weight")
    if not isinstance(checkpoint_conv1, torch.Tensor):
        raise KeyError("The checkpoint does not contain the Conv1 weight tensor.")
    if tuple(checkpoint_conv1.shape) != tuple(conv1_state.shape):
        raise ValueError(
            "Checkpoint Conv1 weights are incompatible with the configured model: "
            f"{tuple(checkpoint_conv1.shape)} != {tuple(conv1_state.shape)}."
        )

    model.load_state_dict(state_dict, strict=True)
    weights = _conv1_weight(model)
    artifacts = _render_kernels(weights, destination, dpi)

    summary: dict[str, Any] = {
        "figure": "figure3",
        "checkpoint": str(checkpoint_path),
        "num_kernels": int(weights.shape[0]),
        "kernel_shape": list(weights.shape[1:]),
        "gpu_assignment": {
            "gpu_1": list(range(0, 48)),
            "gpu_2": list(range(48, 96)),
        },
        "artifacts": artifacts,
    }
    summary_path = destination / "figure3.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary["artifacts"]["summary"] = str(summary_path)
    return summary


def run_figure3(
    config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Compatibility entry point for programmatic Figure 3 generation."""
    return generate_figure3(config, output_dir)


def main(argv: list[str] | None = None) -> int:
    """Run Figure 3 generation from the command line."""
    parser = argparse.ArgumentParser(
        description="Render the learned Conv1 kernels for Figure 3."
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
        default=Path("results/figures/figure3"),
        help="Directory receiving the rendered figure artifacts.",
    )
    args = parser.parse_args(argv)

    from utils.config import resolve_config

    config = resolve_config(args.config)
    result = generate_figure3(config, args.output_dir)
    print(json.dumps(result.get("artifacts", {}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())