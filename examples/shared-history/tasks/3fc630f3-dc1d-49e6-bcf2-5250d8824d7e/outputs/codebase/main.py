## main.py
"""Command-line orchestration for the AlexNet reproduction experiments."""

from __future__ import annotations

import argparse
import copy
import json
import os
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from data.factory import build_dataloader
from evaluation.ensembles import EnsembleEvaluator, EnsembleMember
from evaluation.evaluator import EvaluationConfig, Evaluator
from figures.figure1 import generate_figure1
from figures.figure2 import generate_figure2
from figures.figure3 import generate_figure3
from figures.figure4 import generate_figure4
from model.factory import build_model
from tables.fall2009_table import generate_fall2009_table
from tables.table1 import generate_table1
from tables.table2 import generate_table2
from training.optimizer import build_optimizer
from training.scheduler import ValidationPlateauScheduler
from training.trainer import Trainer
from utils.checkpoint import load_checkpoint
from utils.config import resolve_config
from utils.logging import capture_run_metadata, setup_logger, write_csv, write_json
from utils.paths import PROJECT_ROOT, get_project_paths
from utils.seed import seed_everything


_SUPPORTED_OPERATIONS = {
    "train",
    "train_and_evaluate",
    "evaluate",
    "ensemble",
    "ensemble_evaluation",
    "ablation",
    "figure",
    "table",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for configured experiments."""
    parser = argparse.ArgumentParser(
        description="Run a configured training, evaluation, ablation, figure, or table experiment."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Path to the YAML configuration file "
            "(defaults to configs/reproduce.yaml)."
        ),
    )
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        help=(
            "Experiment identifier in the resolved configuration "
            "(defaults to the configuration's own experiment entry)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override the resolved experiment output directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the resolved random seed.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the experiment's configured latest checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override the configured training device.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and display the experiment without executing it.",
    )

    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--variants", type=str, default=None)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--activations", type=str, default=None)
    parser.add_argument("--remove-layers", type=str, default=None)
    parser.add_argument("--lr-search", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--test-split", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    return parser


def _experiment_section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = config.get("experiment")
    return value if isinstance(value, Mapping) else {}


def _operation(config: Mapping[str, Any]) -> str:
    experiment = _experiment_section(config)
    operation = experiment.get("type", experiment.get("operation"))
    if operation is None:
        raise ValueError(
            "The resolved experiment must define experiment.type or experiment.operation."
        )
    return str(operation).strip().lower()


def _output_directory(config: Mapping[str, Any]) -> Path:
    experiment = _experiment_section(config)
    value = config.get("output_dir", experiment.get("output_dir"))
    if value is None:
        return get_project_paths().output_root
    return Path(str(value)).expanduser()


def _seed(config: Mapping[str, Any]) -> int:
    experiment = _experiment_section(config)
    reproducibility = config.get("reproducibility")
    if isinstance(reproducibility, Mapping):
        value = reproducibility.get("seed")
        if value is not None:
            return int(value)
    value = experiment.get("seed", config.get("seed"))
    return 0 if value is None else int(value)


def _required_section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"The resolved configuration must contain a '{name}' section.")
    return value


def _validate_experiment(config: Mapping[str, Any], experiment_name: str) -> None:
    operation = _operation(config)
    if operation not in _SUPPORTED_OPERATIONS:
        raise ValueError(
            f"Unsupported operation type {operation!r}; supported operations are: "
            f"{', '.join(sorted(_SUPPORTED_OPERATIONS))}."
        )
    if not experiment_name.strip():
        raise ValueError("The experiment name must not be empty.")
    _output_directory(config)

    if operation in {"train", "train_and_evaluate"}:
        for section in ("data", "model", "optimizer", "training"):
            _required_section(config, section)


def load_experiment(
    config_path: Path,
    experiment_name: str,
    overrides: dict | None = None,
) -> dict:
    """Load, resolve, and validate one experiment from a YAML configuration."""
    resolved = resolve_config(
        Path(config_path),
        experiment_name,
        overrides=overrides,
    )
    if not isinstance(resolved, dict):
        raise TypeError("The resolved experiment configuration must be a dictionary.")
    _validate_experiment(resolved, experiment_name)
    return resolved


def _without_secrets(value: Any) -> Any:
    """Recursively remove secret-like configuration entries."""
    secret_markers = ("token", "secret", "password", "credential")
    if isinstance(value, Mapping):
        return {
            str(key): _without_secrets(child)
            for key, child in value.items()
            if not any(marker in str(key).lower() for marker in secret_markers)
        }
    if isinstance(value, list):
        return [_without_secrets(child) for child in value]
    return value


def log_resolved_configuration(config: dict, output_dir: Path) -> None:
    """Persist the resolved configuration and run metadata."""
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    sanitized = _without_secrets(config)
    config_path = destination / "config_resolved.yaml"
    with config_path.open("w", encoding="utf-8") as output_file:
        yaml.safe_dump(sanitized, output_file, sort_keys=False)

    metadata = capture_run_metadata(sanitized)
    experiment = _experiment_section(sanitized)
    data = sanitized.get("data", {})
    model = sanitized.get("model", {})
    metadata.update(
        {
            "seed": _seed(sanitized),
            "dataset": (
                data.get("name", data.get("dataset"))
                if isinstance(data, Mapping)
                else None
            ),
            "model": (
                {
                    "name": model.get("name"),
                    "variant": model.get("model_variant", experiment.get("model_variant")),
                }
                if isinstance(model, Mapping)
                else None
            ),
            "output_dir": str(destination),
            "resolved_config": str(config_path),
        }
    )
    write_json(metadata, destination / "run_metadata.json")


def _evaluation_split(config: Mapping[str, Any]) -> str:
    experiment = _experiment_section(config)
    evaluation = config.get("evaluation")
    if isinstance(evaluation, Mapping):
        value = evaluation.get("split", evaluation.get("test_split"))
        if value is not None:
            return str(value)
    value = experiment.get("evaluation_split", experiment.get("split"))
    return "test" if value is None else str(value)


def _checkpoint_path(config: Mapping[str, Any], output_dir: Path) -> Path:
    experiment = _experiment_section(config)
    paths = config.get("paths")
    candidates: list[Any] = [
        config.get("checkpoint"),
        config.get("checkpoint_path"),
        experiment.get("checkpoint"),
        experiment.get("checkpoint_path"),
    ]
    if isinstance(paths, Mapping):
        candidates.extend(
            [
                paths.get("best_checkpoint"),
                paths.get("latest_checkpoint"),
                paths.get("final_checkpoint"),
            ]
        )
    for candidate in candidates:
        if candidate is not None:
            path = Path(str(candidate)).expanduser()
            return path if path.is_absolute() else (output_dir / path).resolve()

    explicit = experiment.get("checkpoints")
    if isinstance(explicit, list) and explicit:
        path = Path(str(explicit[0])).expanduser()
        return path if path.is_absolute() else path.resolve()

    return (output_dir / "checkpoint_best.pt").resolve()


def _write_metrics(
    metrics: Mapping[str, Any],
    output_dir: Path,
    name: str = "metrics",
) -> Path:
    """Write one metrics dictionary as JSON and CSV."""
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    json_path = write_json(dict(metrics), destination / f"{name}.json")
    csv_rows = [
        {str(key): value for key, value in metrics.items() if not isinstance(value, (dict, list))}
    ]
    csv_path = write_csv(csv_rows, destination / f"{name}.csv")
    return json_path if csv_path is None else json_path


def _trainer(config: dict, model: Any, train_loader: Any, validation_loader: Any, output_dir: Path) -> Trainer:
    optimizer = build_optimizer(model, config)
    scheduler = ValidationPlateauScheduler(optimizer, config)
    return Trainer(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        output_dir=output_dir,
        distributed=bool(config.get("distributed", {}).get("enabled", False)),
        logger=setup_logger("training", output_dir),
    )


def run_training(config: dict, output_dir: Path) -> dict:
    """Train the configured model and evaluate the resulting checkpoint."""
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    train_loader = build_dataloader(config, split="train")
    validation_loader = build_dataloader(config, split="validation")
    model = build_model(config)
    trainer = _trainer(config, model, train_loader, validation_loader, destination)

    training_result = trainer.train()
    checkpoint_path = _checkpoint_path(config, destination)
    if not checkpoint_path.is_file():
        candidates = [
            Path(str(training_result.get("best_checkpoint_path"))),
            Path(str(training_result.get("final_checkpoint_path"))),
        ]
        checkpoint_path = next(
            (path for path in candidates if path.is_file()),
            checkpoint_path,
        )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Training did not produce a checkpoint: {checkpoint_path}")

    evaluation_config = EvaluationConfig(config)
    evaluator = Evaluator(
        evaluation_config,
        model=model,
        dataloader=build_dataloader(config, split=_evaluation_split(config), shuffle=False),
    )
    evaluator.load_checkpoint(checkpoint_path)
    metrics, _ = evaluator.evaluate(
        collect_predictions=True,
        prediction_path=destination / "predictions.npz",
    )
    metrics_dict = metrics.to_dict()
    metrics_dict.update(
        {
            "training": dict(training_result),
            "checkpoint": str(checkpoint_path),
            "prediction_protocol": evaluation_config.prediction_protocol(),
        }
    )
    _write_metrics(metrics_dict, destination)
    return metrics_dict


def run_evaluation(config: dict, output_dir: Path) -> dict:
    """Evaluate the configured checkpoint through the shared evaluator."""
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_path = _checkpoint_path(config, destination)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Evaluation checkpoint does not exist: {checkpoint_path}")

    evaluation_config = EvaluationConfig(config)
    model = build_model(config)
    evaluator = Evaluator(
        evaluation_config,
        model=model,
        dataloader=build_dataloader(config, split=_evaluation_split(config), shuffle=False),
    )
    evaluator.load_checkpoint(checkpoint_path)
    metrics, _ = evaluator.evaluate(
        collect_predictions=True,
        prediction_path=destination / "predictions.npz",
    )
    result = metrics.to_dict()
    result.update(
        {
            "checkpoint": str(checkpoint_path),
            "prediction_protocol": evaluation_config.prediction_protocol(),
        }
    )
    _write_metrics(result, destination)
    return result


def _ensemble_members(config: Mapping[str, Any]) -> list[EnsembleMember]:
    ensemble = config.get("ensemble", config.get("cnn_ensemble"))
    if not isinstance(ensemble, Mapping):
        raise ValueError("The resolved configuration must contain an 'ensemble' section.")
    raw_members = ensemble.get("members")
    if not isinstance(raw_members, list) or not raw_members:
        raise ValueError("The ensemble configuration must contain a non-empty members list.")

    members: list[EnsembleMember] = []
    for index, raw_member in enumerate(raw_members):
        if isinstance(raw_member, str):
            specification: Mapping[str, Any] = {"checkpoint_path": raw_member}
        elif isinstance(raw_member, Mapping):
            specification = raw_member
        else:
            raise TypeError("Ensemble member entries must be paths or mappings.")
        checkpoint_value = specification.get(
            "checkpoint_path",
            specification.get("path", specification.get("checkpoint")),
        )
        if checkpoint_value is None:
            raise ValueError(f"Ensemble member {index} has no checkpoint path.")
        members.append(
            EnsembleMember(
                checkpoint_path=Path(str(checkpoint_value)).expanduser().resolve(),
                name=str(specification.get("name", f"member_{index}")),
                variant=str(specification.get("variant", "standard")),
                seed=int(specification.get("seed", 0)),
                pretrained=bool(specification.get("pretrained", False)),
                class_mapping_hash=str(specification.get("class_mapping_hash", "")),
            )
        )
    return members


def run_ensemble(config: dict, output_dir: Path) -> dict:
    """Evaluate the configured ensemble through the shared ensemble evaluator."""
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    members = _ensemble_members(config)
    models = []
    for member in members:
        checkpoint = load_checkpoint(member.checkpoint_path, map_location="cpu")
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
        if not isinstance(state, Mapping):
            raise ValueError(
                f"Ensemble checkpoint has no model state dictionary: {member.checkpoint_path}"
            )
        model = build_model(config)
        model.load_state_dict(state, strict=True)
        model.eval()
        models.append(model)

    evaluator = EnsembleEvaluator(models, members)
    evaluation = evaluator.evaluate(
        build_dataloader(config, split=_evaluation_split(config), shuffle=False)
    )
    result = evaluation.to_dict()
    result["members"] = [
        {
            "name": member.name,
            "checkpoint": str(member.checkpoint_path),
            "variant": member.variant,
            "seed": member.seed,
            "pretrained": member.pretrained,
        }
        for member in members
    ]
    _write_metrics(result, destination)
    write_json(result, destination / "member_metrics.json")
    return result


def _variant_overrides(variant: Any) -> dict:
    if isinstance(variant, Mapping):
        return copy.deepcopy(dict(variant))
    return {}


def run_ablation(config: dict, output_dir: Path) -> dict:
    """Materialize and execute each configured ablation variant."""
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    experiment = _experiment_section(config)
    raw_variants = experiment.get("variants", config.get("variants"))
    if isinstance(raw_variants, list) and raw_variants:
        variants = [_variant_overrides(variant) for variant in raw_variants]
    else:
        catalog = config.get("experiment_catalog", config.get("experiments", {}))
        if not isinstance(catalog, Mapping):
            raise ValueError("No ablation variants were found in the resolved configuration.")
        descriptor = catalog.get(str(experiment.get("name")), {})
        if not isinstance(descriptor, Mapping):
            raise ValueError("No ablation variants were found for this experiment.")
        selected = descriptor.get("variants", [])
        if not isinstance(selected, list):
            raise TypeError("Ablation variants must be a list.")
        variants = [_variant_overrides(variant) for variant in selected]

    variant_results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    for index, variant in enumerate(variants):
        name = str(variant.get("name", f"variant_{index}"))
        variant_config = copy.deepcopy(config)
        for key, value in variant.items():
            if key == "name":
                continue
            if isinstance(value, Mapping) and isinstance(variant_config.get(key), Mapping):
                variant_config[key] = _merge_mappings(variant_config[key], value)
            else:
                variant_config[key] = copy.deepcopy(value)
        variant_config["output_dir"] = str(destination / name)
        variant_config.setdefault("experiment", {})
        if isinstance(variant_config["experiment"], dict):
            variant_config["experiment"] = dict(variant_config["experiment"])
            variant_config["experiment"]["name"] = name
            variant_config["experiment"]["output_dir"] = str(destination / name)

        variant_dir = destination / name
        variant_dir.mkdir(parents=True, exist_ok=True)
        log_resolved_configuration(variant_config, variant_dir)
        result = run_training(variant_config, variant_dir)
        variant_results[name] = result
        summary_rows.append(
            {
                "variant": name,
                "top1_error": result.get("top1_error"),
                "top5_error": result.get("top5_error"),
                "mean_loss": result.get("mean_loss"),
            }
        )
        training = result.get("training", {})
        if isinstance(training, Mapping):
            rows = training.get("curves", training.get("history", []))
            if isinstance(rows, list):
                curve_rows.extend({"variant": name, **dict(row)} for row in rows if isinstance(row, Mapping))

    aggregate = {"variants": variant_results, "summary": summary_rows}
    write_json(aggregate, destination / "metrics.json")
    write_csv(summary_rows, destination / "summary.csv")
    write_csv(curve_rows, destination / "curves.csv")
    return aggregate


def _merge_mappings(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(result.get(key), Mapping) and isinstance(value, Mapping):
            result[key] = _merge_mappings(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def run_figure(config: dict, output_dir: Path) -> dict:
    """Dispatch to exactly one configured figure generator."""
    experiment = _experiment_section(config)
    identifier = str(experiment.get("figure", config.get("figure", ""))).lower()
    generators = {
        "figure1": generate_figure1,
        "figure2": generate_figure2,
        "figure3": generate_figure3,
        "figure4": generate_figure4,
    }
    generator = generators.get(identifier)
    if generator is None:
        raise ValueError(f"Unsupported figure identifier: {identifier!r}.")
    result = generator(config, Path(output_dir))
    if isinstance(result, Mapping):
        return dict(result)
    return {"artifacts": {}}


def run_table(config: dict, output_dir: Path) -> dict:
    """Dispatch to exactly one configured table generator."""
    experiment = _experiment_section(config)
    identifier = str(experiment.get("table", config.get("table", ""))).lower()
    generators = {
        "table1": generate_table1,
        "table2": generate_table2,
        "fall2009": generate_fall2009_table,
    }
    generator = generators.get(identifier)
    if generator is None:
        raise ValueError(f"Unsupported table identifier: {identifier!r}.")
    result = generator(config, Path(output_dir))
    if isinstance(result, Mapping):
        return dict(result)
    return {"artifacts": {}}


def run_experiment(config: dict, output_dir: Path) -> dict:
    """Dispatch the resolved configuration to its operation implementation."""
    operation = _operation(config)
    if operation == "train":
        return run_training(config, output_dir)
    if operation == "train_and_evaluate":
        return run_training(config, output_dir)
    if operation == "evaluate":
        return run_evaluation(config, output_dir)
    if operation in {"ensemble", "ensemble_evaluation"}:
        return run_ensemble(config, output_dir)
    if operation == "ablation":
        return run_ablation(config, output_dir)
    if operation == "figure":
        return run_figure(config, output_dir)
    if operation == "table":
        return run_table(config, output_dir)
    raise ValueError(f"Unsupported operation type: {operation!r}.")


def _cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    mapping = {
        "dataset": "dataset",
        "model": "model",
        "variants": "variants",
        "seeds": "seeds",
        "activations": "activations",
        "remove_layers": "remove_layers",
        "lr_search": "lr_search",
        "split": "split",
        "test_split": "test_split",
        "checkpoint": "checkpoint",
    }
    for attribute, key in mapping.items():
        value = getattr(args, attribute, None)
        if value is not None:
            overrides[key] = value
    if args.output_dir is not None:
        overrides["output_dir"] = str(args.output_dir)
    if args.seed is not None:
        overrides["seed"] = int(args.seed)
    if args.device is not None:
        overrides["device"] = args.device
    if args.resume:
        overrides["resume"] = True
    return overrides


def _default_config_path() -> Path:
    """Return the repository's default reproduction configuration."""
    return PROJECT_ROOT / "configs" / "reproduce.yaml"


def _available_experiments(config: Mapping[str, Any]) -> list[str]:
    """List the experiment identifiers declared by a configuration."""
    manifest = config.get("manifest")
    if isinstance(manifest, Mapping):
        defaults = manifest.get("default_experiments")
        if isinstance(defaults, list) and defaults:
            return [str(item) for item in defaults]
    catalog = config.get("experiment_catalog", config.get("experiments"))
    if isinstance(catalog, Mapping):
        return [str(name) for name in catalog]
    return []


def _default_experiment(config: Mapping[str, Any]) -> str | None:
    """Determine the experiment to run when --exp was not supplied."""
    experiment = _experiment_section(config)
    name = experiment.get("name")
    if name:
        return str(name)
    catalog = config.get("experiment_catalog", config.get("experiments"))
    if isinstance(catalog, Mapping) and catalog:
        return str(next(iter(catalog)))
    return None


def main(argv: list[str] | None = None) -> int:
    """Run the selected configured experiment."""
    args = build_parser().parse_args(argv)
    logger = setup_logger("main")
    try:
        config_path = (
            Path(args.config) if args.config is not None else _default_config_path()
        )
        if not config_path.is_file():
            config_path = _default_config_path()
        experiment_name = args.exp
        if experiment_name is None:
            try:
                overview = resolve_config(config_path)
            except Exception:  # pragma: no cover - configuration diagnostics only.
                overview = {}
            experiment_name = _default_experiment(overview)
            if experiment_name is None:
                print("No experiments are available in the configuration.")
                return 0
            if not argv:
                available = _available_experiments(overview)
                if available:
                    print("Available experiments:")
                    for item in available:
                        print(f"  {item}")
                    print(f"Default experiment: {experiment_name}")
                    return 0
        overrides = _cli_overrides(args)
        config = load_experiment(
            config_path,
            experiment_name,
            overrides=overrides,
        )
        output_dir = (
            Path(args.output_dir).expanduser().resolve()
            if args.output_dir is not None
            else _output_directory(config)
        )
        seed = int(args.seed) if args.seed is not None else _seed(config)
        config["seed"] = seed
        seed_everything(
            seed,
            deterministic=bool(
                config.get("reproducibility", {}).get("deterministic", False)
            ),
        )
        log_resolved_configuration(config, output_dir)

        experiment = _experiment_section(config)
        if args.dry_run:
            print(f"operation: {_operation(config)}")
            print(f"experiment: {experiment_name}")
            print(f"model_variant: {experiment.get('model_variant')}")
            print(f"dataset_split: {experiment.get('split')}")
            print(f"requested_variants: {experiment.get('variants')}")
            print(f"requested_seeds: {experiment.get('seeds')}")
            return 0

        result = run_experiment(config, output_dir)
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0
    except Exception as error:
        logger.exception("Experiment failed: %s", error)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())