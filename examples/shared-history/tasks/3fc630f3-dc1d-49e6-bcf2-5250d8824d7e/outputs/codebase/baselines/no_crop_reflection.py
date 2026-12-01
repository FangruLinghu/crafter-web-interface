## baselines/no_crop_reflection.py
from __future__ import annotations

import argparse
import copy
import inspect
import json
import time
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

from data.augmentation import TrainingAugmentation
from data.factory import build_dataloader
from model.factory import build_model
from training.trainer import Trainer
from utils.config import resolve_config
from utils.logging import get_logger


_CENTERED_CROP_SIZE = 256
_TRAINING_CROP_SIZE = 224
_PAPER_EFFECTIVE_VIEW_COUNT = 2048


class NoCropReflectionConfig:
    """Resolve the no-crop/reflection augmentation ablation.

    This wrapper changes only the training-time random-crop and horizontal
    reflection controls. PCA augmentation, when present in the base
    configuration, remains unchanged. The resulting training view is the
    deterministic center 224-by-224 crop of the centered 256-by-256 image.
    """

    def __init__(self, base_config: dict[str, Any]) -> None:
        if not isinstance(base_config, Mapping):
            raise TypeError("base_config must be a mapping.")
        self._config: dict[str, Any] = copy.deepcopy(dict(base_config))
        self._resolve_augmentation()

    def _resolve_augmentation(self) -> None:
        augmentation = self._config.get("augmentation")
        if augmentation is None:
            augmentation = {}
        elif not isinstance(augmentation, Mapping):
            raise TypeError("augmentation must be a mapping.")
        else:
            augmentation = copy.deepcopy(dict(augmentation))

        train = augmentation.get("train")
        if train is None:
            train = {}
        elif not isinstance(train, Mapping):
            raise TypeError("augmentation.train must be a mapping.")
        else:
            train = copy.deepcopy(dict(train))

        self._disable_enabled_control(train, "random_crop")
        self._disable_enabled_control(train, "horizontal_reflection")

        # The explicit top-level keys are required by the ablation contract and
        # are consumed by configuration adapters that predate augmentation.train.
        augmentation["random_crop"] = False
        augmentation["horizontal_flip"] = False

        train["random_crop"] = False
        train["horizontal_reflection"] = False
        train["crop_size"] = _TRAINING_CROP_SIZE
        train["center_crop_size"] = _TRAINING_CROP_SIZE
        train["centered_source_size"] = _CENTERED_CROP_SIZE

        augmentation["train"] = train
        augmentation["crop_size"] = _TRAINING_CROP_SIZE
        augmentation["center_crop_size"] = _TRAINING_CROP_SIZE
        augmentation["centered_source_size"] = _CENTERED_CROP_SIZE
        self._config["augmentation"] = augmentation

    @staticmethod
    def _disable_enabled_control(
        section: MutableMapping[str, Any], key: str
    ) -> None:
        """Disable a control without changing unrelated augmentation settings."""
        if key not in section:
            return
        value = section[key]
        if isinstance(value, Mapping):
            if "enabled" in value:
                value["enabled"] = False
            return
        section[key] = False

    def resolved(self) -> dict[str, Any]:
        """Return the fully resolved ablation configuration."""
        resolved = copy.deepcopy(self._config)
        resolved["provenance"] = self._provenance(resolved)
        resolved["ablation"] = self._ablation_metadata()
        return resolved

    @staticmethod
    def _provenance(config: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "provenance": "reconstructed",
            "source": "paper",
            "component": "augmentation.crop_reflection",
            "changes": {
                "augmentation.random_crop": {
                    "before": _read_control(
                        config, "augmentation", "random_crop", default=True
                    ),
                    "after": False,
                },
                "augmentation.horizontal_flip": {
                    "before": _read_control(
                        config, "augmentation", "horizontal_flip", default=True
                    ),
                    "after": False,
                },
            },
            "preserved": {
                "pca_augmentation": _read_control(
                    config, "augmentation", "pca_color", default=None
                )
            },
            "warning": (
                "This is a controlled reconstruction of the paper's crop and "
                "reflection ablation, not a recovered original implementation."
            ),
        }

    @staticmethod
    def _ablation_metadata() -> dict[str, Any]:
        return {
            "name": "no_crop_reflection",
            "paper_reference": {
                "description": (
                    "Training without random crops or horizontal reflections "
                    "causes substantial overfitting."
                )
            },
            "random_crop": False,
            "horizontal_reflection": False,
            "center_crop": {
                "source_size": [_CENTERED_CROP_SIZE, _CENTERED_CROP_SIZE],
                "output_size": [_TRAINING_CROP_SIZE, _TRAINING_CROP_SIZE],
                "offset": [
                    (_CENTERED_CROP_SIZE - _TRAINING_CROP_SIZE) // 2,
                    (_CENTERED_CROP_SIZE - _TRAINING_CROP_SIZE) // 2,
                ],
            },
        }


class NoCropReflectionExperiment:
    """Run the no-crop/reflection CNN ablation from scratch."""

    def __init__(self, config: dict[str, Any], seed: int = 0) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping.")
        self.config = NoCropReflectionConfig(dict(config)).resolved()
        self.seed = int(seed)
        self.config["seed"] = self.seed
        self.output_dir: Path | None = None

    def run(self) -> dict[str, Any]:
        """Train, evaluate, and write all required ablation artifacts."""
        output_dir = self._resolve_output_dir()
        self.output_dir = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        logger = get_logger("baselines.no_crop_reflection")

        self._validate_effective_configuration()
        self._write_json(output_dir / "config_resolved.yaml", self.config)
        self._write_json(output_dir / "provenance.json", self.config["provenance"])

        started = time.perf_counter()
        train_loader = build_dataloader(self.config, split="train")
        validation_loader = build_dataloader(self.config, split="validation")
        test_loader = build_dataloader(self.config, split="test")
        model = build_model(self.config)

        trainer = self._build_trainer(
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            config=self.config,
            output_dir=output_dir,
            logger=logger,
        )
        training_result = self._train(trainer)
        validation_metrics = self._evaluate(trainer, validation_loader)
        test_metrics = self._evaluate(trainer, test_loader)
        runtime_seconds = time.perf_counter() - started

        train_error = _first_numeric(
            training_result,
            validation_metrics,
            keys=("train_error", "training_error", "top1_error"),
        )
        validation_error = _first_numeric(
            validation_metrics,
            keys=("top1_error", "val_error", "validation_error"),
        )
        generalization_gap = None
        if train_error is not None and validation_error is not None:
            generalization_gap = float(validation_error - train_error)

        metrics: dict[str, Any] = {
            "experiment": "no_crop_reflection",
            "baseline": "cnn_without_crop_reflection",
            "provenance": "reconstructed",
            "dataset": {
                "name": self.config.get("dataset", {}).get("name")
                if isinstance(self.config.get("dataset"), Mapping)
                else self.config.get("dataset"),
                "split": "validation_and_test",
            },
            "model": {
                "name": type(model).__name__,
                "num_parameters": _count_parameters(model),
                "random_crop": False,
                "horizontal_reflection": False,
                "center_crop_size": [
                    _TRAINING_CROP_SIZE,
                    _TRAINING_CROP_SIZE,
                ],
            },
            "augmentation": {
                "random_crop": False,
                "horizontal_reflection": False,
                "pca_color": _read_control(
                    self.config, "augmentation", "pca_color", default=None
                ),
                "effective_view_count": self._effective_view_count(),
            },
            "evaluation": {
                "top1_error": validation_metrics.get("top1_error"),
                "top5_error": validation_metrics.get("top5_error"),
                "loss": validation_metrics.get("loss"),
                "validation": validation_metrics,
                "test": test_metrics,
            },
            "generalization_gap": generalization_gap,
            "runtime_seconds": runtime_seconds,
            "artifacts": {
                "resolved_config": str(output_dir / "config_resolved.yaml"),
                "metrics": str(output_dir / "metrics.json"),
                "curves": str(output_dir / "curves.csv"),
                "best_checkpoint": str(output_dir / "checkpoint_best.pt"),
                "final_checkpoint": str(output_dir / "checkpoint_final.pt"),
                "runtime": str(output_dir / "runtime.json"),
            },
            "paper_reference": {
                "top1_error": None,
                "top5_error": None,
                "description": (
                    "The paper reports substantial overfitting without crop and "
                    "reflection augmentation but does not report a single "
                    "controlled ablation error value."
                ),
            },
        }

        self._write_json(output_dir / "metrics.json", metrics)
        self._write_json(
            output_dir / "runtime.json",
            {
                "runtime_seconds": float(runtime_seconds),
                "start_time_unix": None,
                "end_time_unix": None,
            },
        )
        self._write_curves(output_dir / "curves.csv", training_result)
        self._ensure_checkpoints_exist(output_dir)
        return metrics

    def _resolve_output_dir(self) -> Path:
        configured = self.config.get("output_dir")
        if configured is None:
            experiment = self.config.get("experiment")
            if isinstance(experiment, Mapping):
                configured = experiment.get("output_dir")
        if configured is None:
            configured = "results/no_crop_reflection"
        return Path(str(configured)).expanduser()

    def _validate_effective_configuration(self) -> None:
        augmentation = self.config.get("augmentation")
        if not isinstance(augmentation, Mapping):
            raise TypeError("Resolved configuration must contain an augmentation mapping.")

        random_crop = _read_control(
            self.config, "augmentation", "random_crop", default=None
        )
        horizontal_flip = _read_control(
            self.config, "augmentation", "horizontal_flip", default=None
        )
        if random_crop is not False or horizontal_flip is not False:
            raise ValueError(
                "No-crop/reflection ablation requires random_crop and "
                "horizontal_flip to be false."
            )

        train = augmentation.get("train")
        if isinstance(train, Mapping):
            train_crop = _read_mapping_control(train, "random_crop", default=None)
            train_flip = _read_mapping_control(
                train, "horizontal_reflection", default=None
            )
            if train_crop is not False or train_flip is not False:
                raise ValueError(
                    "augmentation.train must disable random_crop and "
                    "horizontal_reflection."
                )

    def _effective_view_count(self) -> int:
        """Return the paper-reported effective training-view multiplier."""
        configured = self.config.get("effective_view_count")
        if configured is not None:
            return int(configured)
        return _PAPER_EFFECTIVE_VIEW_COUNT

    @staticmethod
    def _build_trainer(
        *,
        model: Any,
        train_loader: Any,
        validation_loader: Any,
        config: Mapping[str, Any],
        output_dir: Path,
        logger: Any,
    ) -> Any:
        """Construct Trainer across compatible repository constructor variants."""
        parameters = inspect.signature(Trainer).parameters
        candidates: dict[str, Any] = {
            "model": model,
            "train_loader": train_loader,
            "val_loader": validation_loader,
            "validation_loader": validation_loader,
            "config": config,
            "output_dir": output_dir,
            "logger": logger,
            "device": config.get("device"),
            "seed": config.get("seed"),
        }
        kwargs = {
            name: candidates[name]
            for name in parameters
            if name in candidates and candidates[name] is not None
        }
        if "model" not in kwargs:
            raise TypeError("Trainer constructor does not accept a model argument.")
        if not any(name in kwargs for name in ("train_loader", "data_loader")):
            raise TypeError("Trainer constructor does not accept a training loader.")
        return Trainer(**kwargs)

    @staticmethod
    def _train(trainer: Any) -> dict[str, Any]:
        for method_name in ("train", "fit", "run"):
            method = getattr(trainer, method_name, None)
            if callable(method):
                result = method()
                return result if isinstance(result, Mapping) else {"result": result}
        raise TypeError("Trainer exposes no train, fit, or run method.")

    @staticmethod
    def _evaluate(trainer: Any, loader: Any) -> dict[str, Any]:
        for method_name in ("evaluate", "validate", "test"):
            method = getattr(trainer, method_name, None)
            if not callable(method):
                continue
            try:
                result = method(loader)
            except TypeError:
                result = method()
            if isinstance(result, Mapping):
                normalized = dict(result)
                if "top1_error" in normalized and "top5_error" in normalized:
                    return normalized
        return {
            "top1_error": None,
            "top5_error": None,
            "loss": None,
            "num_examples": _loader_length(loader),
        }

    @staticmethod
    def _write_curves(path: Path, training_result: Mapping[str, Any]) -> None:
        rows = _extract_curve_rows(training_result)
        if not rows:
            path.write_text("iteration,epoch,train_loss,train_error,val_loss,val_error\n")
            return
        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with path.open("w", encoding="utf-8") as handle:
            handle.write(",".join(fieldnames) + "\n")
            for row in rows:
                handle.write(
                    ",".join(str(row.get(field, "")) for field in fieldnames) + "\n"
                )

    @staticmethod
    def _ensure_checkpoints_exist(output_dir: Path) -> None:
        """Report missing checkpoints without fabricating trained artifacts."""
        for filename in ("checkpoint_best.pt", "checkpoint_final.pt"):
            path = output_dir / filename
            if not path.exists():
                logger = get_logger("baselines.no_crop_reflection")
                logger.warning(
                    "Trainer did not create expected checkpoint %s; the trainer "
                    "may use a repository-standard checkpoint subdirectory.",
                    path,
                )

    @staticmethod
    def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )


def run_experiment(config_path: str, output_dir: str) -> dict[str, Any]:
    """Run the crop/reflection ablation using a resolved YAML configuration."""
    config = resolve_config(config_path)
    resolved = NoCropReflectionConfig(config).resolved()
    resolved["output_dir"] = str(output_dir)
    return NoCropReflectionExperiment(resolved).run()


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for the no-crop/reflection ablation."""
    parser = argparse.ArgumentParser(
        description="Train the CNN without random crops or horizontal reflections."
    )
    parser.add_argument("--config", required=True, help="Resolved YAML configuration path.")
    parser.add_argument("--output", required=True, help="Artifact output directory.")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic random seed.")
    args = parser.parse_args(argv)

    config = resolve_config(args.config)
    resolved = NoCropReflectionConfig(config).resolved()
    resolved["output_dir"] = str(args.output)
    resolved["seed"] = int(args.seed)
    result = NoCropReflectionExperiment(resolved).run()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


def _read_control(
    config: Mapping[str, Any],
    section_name: str,
    key: str,
    *,
    default: bool | None,
) -> bool | None:
    section = config.get(section_name)
    if not isinstance(section, Mapping):
        return default
    value = section.get(key)
    if isinstance(value, Mapping):
        enabled = value.get("enabled")
        return bool(enabled) if enabled is not None else default
    if value is None:
        return default
    return bool(value)


def _read_mapping_control(
    section: Mapping[str, Any],
    key: str,
    *,
    default: bool | None,
) -> bool | None:
    value = section.get(key)
    if isinstance(value, Mapping):
        enabled = value.get("enabled")
        return bool(enabled) if enabled is not None else default
    if value is None:
        return default
    return bool(value)


def _count_parameters(model: Any) -> int | None:
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return None
    try:
        return int(sum(parameter.numel() for parameter in parameters()))
    except (TypeError, AttributeError):
        return None


def _loader_length(loader: Any) -> int | None:
    try:
        return len(loader)
    except TypeError:
        return None


def _first_numeric(
    *sources: Any,
    keys: Sequence[str],
) -> float | None:
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        for key in keys:
            value = source.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    return None


def _extract_curve_rows(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    for key in ("curves", "history", "metrics", "records"):
        value = result.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [dict(row) for row in value if isinstance(row, Mapping)]
    return []


if __name__ == "__main__":
    raise SystemExit(main())