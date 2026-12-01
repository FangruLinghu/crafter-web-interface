## baselines/no_pca_augmentation.py
"""PCA-augmentation ablation for the ImageNet CNN experiments.

This wrapper changes only the PCA color/intensity augmentation switch.  The
training split, PCA statistics, crop/reflection augmentation, model,
optimizer, and evaluation protocol are inherited from the resolved base
configuration.
"""

from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import yaml

from data.augmentation import TrainingAugmentation
from data.factory import build_dataloader
from model.factory import build_model
from training.trainer import Trainer
from utils.config import resolve_config
from utils.logging import get_logger
from utils.seed import seed_everything


class NoPCAAugmentationConfig:
    """Configuration for the CNN trained without PCA augmentation.

    The controlled intervention is limited to ``augmentation.pca_color``.
    Crop/reflection settings and all PCA-statistic paths remain unchanged.
    """

    def __init__(self, base_config: Mapping[str, Any]) -> None:
        if not isinstance(base_config, Mapping):
            raise TypeError("base_config must be a mapping.")

        self._resolved = copy.deepcopy(dict(base_config))
        augmentation = self._resolved.get("augmentation")
        if not isinstance(augmentation, Mapping):
            raise ValueError(
                "base_config must contain an 'augmentation' mapping to run "
                "the no-PCA ablation."
            )
        if "pca_color" not in augmentation:
            raise ValueError(
                "base_config must explicitly define 'augmentation.pca_color' "
                "so this wrapper changes only the controlled field."
            )

        original_value = augmentation["pca_color"]
        if isinstance(original_value, Mapping):
            if "enabled" not in original_value:
                raise ValueError(
                    "'augmentation.pca_color' must define an 'enabled' field."
                )
            resolved_augmentation = copy.deepcopy(dict(augmentation))
            pca_value = copy.deepcopy(dict(original_value))
            pca_value["enabled"] = False
            resolved_augmentation["pca_color"] = pca_value
        else:
            resolved_augmentation = copy.deepcopy(dict(augmentation))
            resolved_augmentation["pca_color"] = False

        self._resolved["augmentation"] = resolved_augmentation
        self._resolved["provenance"] = self._build_provenance(original_value)

    @staticmethod
    def _build_provenance(original_value: Any) -> dict[str, Any]:
        original_enabled = (
            bool(original_value.get("enabled"))
            if isinstance(original_value, Mapping)
            else bool(original_value)
        )
        return {
            "baseline": "no_pca_augmentation",
            "provenance": "reconstructed",
            "controlled_field": "augmentation.pca_color",
            "original_value": copy.deepcopy(original_value),
            "resolved_value": False,
            "original_pca_enabled": original_enabled,
            "changed_fields": ["augmentation.pca_color"],
            "preserved_fields": [
                "augmentation.random_crop",
                "augmentation.horizontal_flip",
                "PCA statistics",
                "data split",
                "model",
                "optimizer",
                "evaluation protocol",
            ],
        }

    def resolved(self) -> dict[str, Any]:
        """Return the resolved, deep-copied ablation configuration."""
        return copy.deepcopy(self._resolved)


class NoPCAAugmentationExperiment:
    """Train and evaluate a CNN with PCA augmentation disabled."""

    def __init__(self, config: Mapping[str, Any], seed: int = 0) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping.")
        if isinstance(config.get("augmentation"), Mapping):
            augmentation = config["augmentation"]
            if "pca_color" not in augmentation:
                raise ValueError(
                    "config must explicitly define 'augmentation.pca_color'."
                )
            if isinstance(augmentation["pca_color"], Mapping):
                enabled = augmentation["pca_color"].get("enabled")
                if enabled is None:
                    raise ValueError(
                        "'augmentation.pca_color.enabled' is required."
                    )
                if bool(enabled):
                    raise ValueError(
                        "NoPCAAugmentationExperiment requires PCA augmentation "
                        "to be disabled."
                    )
            elif bool(augmentation["pca_color"]):
                raise ValueError(
                    "NoPCAAugmentationExperiment requires PCA augmentation to "
                    "be disabled."
                )

        self.config = copy.deepcopy(dict(config))
        self.seed = int(seed)
        self.logger = get_logger("baselines.no_pca_augmentation")

    def run(self) -> dict[str, Any]:
        """Run the from-scratch training and evaluation experiment."""
        seed_everything(self.seed)
        output_dir = self._resolve_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)

        config = copy.deepcopy(self.config)
        config.setdefault("seed", self.seed)
        config.setdefault("experiment", {})
        config["experiment"] = {
            **dict(config.get("experiment", {})),
            "name": "no_pca_augmentation",
            "baseline": "no_pca_augmentation",
            "provenance": "reconstructed",
        }

        train_loader = build_dataloader(config, split="train")
        validation_loader = build_dataloader(config, split="validation")
        model = build_model(config)
        trainer = self._build_trainer(
            config=config,
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            output_dir=output_dir,
        )

        start_time = time.perf_counter()
        training_result = self._train(trainer)
        runtime_seconds = time.perf_counter() - start_time

        evaluation_result = self._evaluate(
            trainer,
            config,
            output_dir=output_dir,
        )
        curves = self._extract_curves(training_result, evaluation_result)
        self._write_curves(curves, output_dir / "curves.csv")

        checkpoint_paths = self._save_checkpoints(trainer, output_dir)
        metrics = self._build_metrics(
            training_result=training_result,
            evaluation_result=evaluation_result,
            runtime_seconds=runtime_seconds,
            checkpoint_paths=checkpoint_paths,
        )
        self._write_json(output_dir / "metrics.json", metrics)
        self._write_json(output_dir / "runtime.json", {"runtime_seconds": runtime_seconds})
        self._write_json(
            output_dir / "provenance.json",
            config.get(
                "provenance",
                {
                    "baseline": "no_pca_augmentation",
                    "provenance": "reconstructed",
                    "controlled_field": "augmentation.pca_color",
                    "resolved_value": False,
                },
            ),
        )
        self._write_yaml(output_dir / "config_resolved.yaml", config)

        metrics["artifacts"] = {
            "config_resolved": str(output_dir / "config_resolved.yaml"),
            "metrics": str(output_dir / "metrics.json"),
            "curves": str(output_dir / "curves.csv"),
            "runtime": str(output_dir / "runtime.json"),
            "provenance": str(output_dir / "provenance.json"),
            **checkpoint_paths,
        }
        return metrics

    def _resolve_output_dir(self) -> Path:
        experiment = self.config.get("experiment", {})
        if isinstance(experiment, Mapping):
            configured = experiment.get("output_dir")
            if configured:
                return Path(str(configured))
        configured = self.config.get("output_dir")
        if configured:
            return Path(str(configured))
        raise ValueError(
            "The resolved configuration must define 'experiment.output_dir' "
            "or 'output_dir'."
        )

    @staticmethod
    def _build_trainer(
        config: Mapping[str, Any],
        model: torch.nn.Module,
        train_loader: Any,
        validation_loader: Any,
        output_dir: Path,
    ) -> Trainer:
        """Construct a Trainer across compatible repository interfaces."""
        candidate_arguments: dict[str, Any] = {
            "model": model,
            "train_loader": train_loader,
            "val_loader": validation_loader,
            "validation_loader": validation_loader,
            "config": config,
            "output_dir": output_dir,
            "seed": int(config.get("seed", 0)),
        }
        signature = inspect.signature(Trainer.__init__)
        accepted = {
            name
            for name, parameter in signature.parameters.items()
            if parameter.kind
            in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        }
        if not accepted:
            return Trainer(model, train_loader, validation_loader)
        arguments = {
            name: value for name, value in candidate_arguments.items() if name in accepted
        }
        required = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.default is parameter.empty
            and parameter.kind
            in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        ]
        missing = [
            parameter.name
            for parameter in required
            if parameter.name not in arguments
        ]
        if missing:
            raise TypeError(
                "The repository Trainer interface requires unsupported "
                f"arguments: {', '.join(missing)}."
            )
        return Trainer(**arguments)

    @staticmethod
    def _train(trainer: Trainer) -> dict[str, Any]:
        method = getattr(trainer, "train", None)
        if method is None:
            raise TypeError("Trainer must provide a train() method.")
        result = method()
        return result if isinstance(result, Mapping) else {"result": result}

    def _evaluate(
        self,
        trainer: Trainer,
        config: Mapping[str, Any],
        output_dir: Path,
    ) -> dict[str, Any]:
        evaluate = getattr(trainer, "evaluate", None)
        if evaluate is None:
            raise TypeError("Trainer must provide an evaluate() method.")

        signature = inspect.signature(evaluate)
        candidate_arguments: dict[str, Any] = {
            "config": config,
            "split": "test",
            "output_dir": output_dir,
            "save_predictions": True,
        }
        arguments = {
            name: value
            for name, value in candidate_arguments.items()
            if name in signature.parameters
        }
        result = evaluate(**arguments)
        return dict(result) if isinstance(result, Mapping) else {"result": result}

    @staticmethod
    def _extract_curves(
        training_result: Mapping[str, Any],
        evaluation_result: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        for key in ("curves", "history", "metrics_history"):
            value = training_result.get(key)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                return [dict(record) for record in value if isinstance(record, Mapping)]
        return []

    @staticmethod
    def _write_curves(records: Sequence[Mapping[str, Any]], path: Path) -> None:
        if not records:
            path.write_text("", encoding="utf-8")
            return
        fieldnames: list[str] = []
        for record in records:
            for key in record:
                if key not in fieldnames:
                    fieldnames.append(str(key))
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    @staticmethod
    def _save_checkpoints(trainer: Trainer, output_dir: Path) -> dict[str, str]:
        artifacts: dict[str, str] = {}
        for name in ("checkpoint_best.pt", "checkpoint_final.pt"):
            source: Path | None = None
            candidate = getattr(trainer, name, None)
            if candidate is not None:
                source = Path(str(candidate))
            else:
                trainer_output = getattr(trainer, "output_dir", None)
                if trainer_output is not None:
                    candidate = Path(str(trainer_output)) / name
                    if candidate.exists():
                        source = candidate
            if source is not None and source.exists():
                destination = output_dir / name
                if source.resolve() != destination.resolve():
                    destination.write_bytes(source.read_bytes())
                artifacts[name] = str(destination)
        return artifacts

    @staticmethod
    def _build_metrics(
        training_result: Mapping[str, Any],
        evaluation_result: Mapping[str, Any],
        runtime_seconds: float,
        checkpoint_paths: Mapping[str, str],
    ) -> dict[str, Any]:
        evaluation = dict(evaluation_result.get("evaluation", evaluation_result))
        top1_error = evaluation.get("top1_error")
        top5_error = evaluation.get("top5_error")
        loss = evaluation.get("loss", evaluation.get("mean_loss"))
        return {
            "experiment": "no_pca_augmentation",
            "baseline": "no_pca_augmentation",
            "provenance": "reconstructed",
            "dataset": dict(evaluation_result.get("dataset", {})),
            "model": {
                "pca_augmentation_enabled": False,
                "training": dict(training_result),
            },
            "evaluation": {
                "top1_error": top1_error,
                "top5_error": top5_error,
                "loss": loss,
            },
            "paper_reference": {
                "top1_error": None,
                "top5_error": None,
            },
            "runtime_seconds": runtime_seconds,
            "artifacts": dict(checkpoint_paths),
        }

    @staticmethod
    def _write_json(path: Path, value: Mapping[str, Any]) -> None:
        path.write_text(
            json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _write_yaml(path: Path, value: Mapping[str, Any]) -> None:
        path.write_text(
            yaml.safe_dump(dict(value), sort_keys=False, default_flow_style=False),
            encoding="utf-8",
        )


def run_experiment(config_path: str, output_dir: str) -> dict[str, Any]:
    """Load, materialize, and execute the no-PCA augmentation experiment."""
    if not config_path:
        raise ValueError("config_path must not be empty.")
    if not output_dir:
        raise ValueError("output_dir must not be empty.")

    base_config = resolve_config(config_path)
    ablation_config = NoPCAAugmentationConfig(base_config).resolved()
    ablation_config["output_dir"] = str(output_dir)
    experiment = ablation_config.get("experiment")
    if isinstance(experiment, Mapping):
        ablation_config["experiment"] = {
            **dict(experiment),
            "output_dir": str(output_dir),
        }
    seed = int(ablation_config.get("seed", 0))
    return NoPCAAugmentationExperiment(ablation_config, seed=seed).run()


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Train the ImageNet CNN without PCA augmentation."
    )
    parser.add_argument("--config", required=True, help="Resolved YAML configuration path.")
    parser.add_argument("--output", required=True, help="Output artifact directory.")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic training seed.")
    args = parser.parse_args(argv)

    base_config = resolve_config(args.config)
    ablation_config = NoPCAAugmentationConfig(base_config).resolved()
    ablation_config["seed"] = int(args.seed)
    ablation_config["output_dir"] = str(args.output)
    experiment = ablation_config.get("experiment")
    if isinstance(experiment, Mapping):
        ablation_config["experiment"] = {
            **dict(experiment),
            "output_dir": str(args.output),
        }

    result = NoPCAAugmentationExperiment(
        ablation_config,
        seed=int(args.seed),
    ).run()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())