## baselines/no_response_normalization.py
"""CNN ablation that disables local response normalization."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Mapping

from model import factory as model_factory
from training.trainer import Trainer
from utils.config import load_config
from utils.logging import setup_logger


class NoResponseNormalizationConfig:
    """Resolve a configuration with local response normalization disabled.

    The base configuration is never mutated.  The response-normalization
    settings are the only architectural settings changed; convolution counts,
    pooling, dropout, optimizer, augmentation, and class count are preserved.
    """

    def __init__(self, base_config: Mapping[str, Any]) -> None:
        if not isinstance(base_config, Mapping):
            raise TypeError("base_config must be a mapping")

        self._config: dict[str, Any] = copy.deepcopy(dict(base_config))
        model_config = self._config.setdefault("model", {})
        if not isinstance(model_config, dict):
            raise TypeError("model configuration must be a mapping")

        response_config = model_config.setdefault("response_normalization", {})
        if not isinstance(response_config, dict):
            raise TypeError(
                "model.response_normalization must be a mapping"
            )
        response_config["enabled"] = False

        # The CNN implementation uses the canonical local_response_normalization
        # spelling.  Keep both synchronized so the ablation remains effective
        # when a base configuration uses either supported spelling.
        local_response_config = model_config.setdefault(
            "local_response_normalization", {}
        )
        if not isinstance(local_response_config, dict):
            raise TypeError(
                "model.local_response_normalization must be a mapping"
            )
        local_response_config["enabled"] = False

        provenance = self._config.setdefault("provenance", {})
        if not isinstance(provenance, dict):
            raise TypeError("provenance configuration must be a mapping")
        provenance["baseline"] = {
            "name": "no_response_normalization",
            "status": "paper",
            "changed_fields": [
                "model.response_normalization.enabled",
                "model.local_response_normalization.enabled",
            ],
            "description": (
                "Local response normalization is disabled while all other "
                "architecture and training settings are preserved."
            ),
        }

    def resolved(self) -> dict[str, Any]:
        """Return a copy of the fully resolved ablation configuration."""
        return copy.deepcopy(self._config)


class NoResponseNormalizationExperiment:
    """Train and evaluate a CNN without local response normalization."""

    def __init__(
        self,
        config: Mapping[str, Any],
        seed: int = 0,
    ) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping")
        self.config: dict[str, Any] = copy.deepcopy(dict(config))
        self.seed = int(seed)
        self.config.setdefault("seed", self.seed)
        self.config["seed"] = self.seed

        model_config = self.config.get("model")
        if not isinstance(model_config, Mapping):
            raise ValueError("resolved configuration must contain a model mapping")
        response_config = model_config.get("response_normalization")
        if not isinstance(response_config, Mapping):
            raise ValueError(
                "resolved configuration must contain "
                "model.response_normalization"
            )
        if response_config.get("enabled") is not False:
            raise ValueError(
                "model.response_normalization.enabled must be false"
            )

    def run(self) -> dict[str, Any]:
        """Train from scratch and evaluate using the configured protocol."""
        model = model_factory.build_model(self.config)
        trainer = Trainer(
            config=self.config,
            model=model,
            output_dir=Path(self.config.get("output_dir", "results")),
            seed=self.seed,
        )

        train_result = trainer.run()
        if not isinstance(train_result, Mapping):
            raise TypeError("Trainer.run() must return a mapping")

        result = dict(train_result)
        result.setdefault("experiment", "no_response_normalization")
        result.setdefault("baseline", "no_response_normalization")
        result.setdefault("provenance", "paper")
        result.setdefault("dataset", {})
        result.setdefault("model", {})
        result.setdefault("evaluation", {})
        result.setdefault("paper_reference", {})
        result.setdefault("artifacts", {})

        model_section = result["model"]
        if not isinstance(model_section, dict):
            raise TypeError("result model section must be a mapping")
        model_section.setdefault("response_normalization_enabled", False)
        model_section.setdefault(
            "parameter_count",
            sum(parameter.numel() for parameter in model.parameters()),
        )

        evaluation = result["evaluation"]
        if not isinstance(evaluation, dict):
            raise TypeError("result evaluation section must be a mapping")
        evaluation.setdefault("top1_error", None)
        evaluation.setdefault("top5_error", None)
        evaluation.setdefault("loss", None)

        return result


def run_experiment(config_path: str, output_dir: str) -> dict[str, Any]:
    """Run the no-response-normalization experiment from a YAML config."""
    resolved_base = load_config(config_path)
    resolved = NoResponseNormalizationConfig(resolved_base).resolved()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    resolved["output_dir"] = str(output_path)

    config_output = output_path / "config_resolved.yaml"
    try:
        import yaml

        with config_output.open("w", encoding="utf-8") as file:
            yaml.safe_dump(resolved, file, sort_keys=False)
    except ImportError:
        with config_output.open("w", encoding="utf-8") as file:
            json.dump(resolved, file, indent=2, sort_keys=True)

    logger = setup_logger("no_response_normalization", output_path)
    experiment = NoResponseNormalizationExperiment(resolved)
    result = experiment.run()
    result["artifacts"] = {
        **dict(result.get("artifacts", {})),
        "config_resolved": str(config_output),
    }
    return result


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Train the CNN ablation without local response normalization."
    )
    parser.add_argument("--config", required=True, help="Resolved YAML config path.")
    parser.add_argument(
        "--output",
        required=True,
        help="Directory in which experiment artifacts are written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic experiment seed.",
    )
    arguments = parser.parse_args(argv)

    result = run_experiment(arguments.config, arguments.output)
    experiment = NoResponseNormalizationExperiment(
        result.get("model", {}) and result.get("config", {})
        if isinstance(result.get("config", {}), Mapping)
        else result.get("model", {})
    )
    del experiment
    return 0


if __name__ == "__main__":
    raise SystemExit(main())