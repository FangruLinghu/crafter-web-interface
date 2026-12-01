## training/run_experiments.py
"""Manifest-driven experiment runner for the AlexNet reproduction."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from training.pretrain_finetune import run_fine_tuning, run_pretraining
from utils.config import deep_merge, resolve_config
from utils.logging import write_json


DEFAULT_CONFIG: Path = Path("configs/reproduce.yaml")
DEFAULT_EXPERIMENTS: tuple[str, ...] = ()
_MAIN_ENTRY_POINT: Path = Path("main.py")


_ABLATION_EXPERIMENTS: dict[str, str] = {
    "ablation_two_gpu": "two_gpu_connectivity",
    "ablation_single_gpu": "two_gpu_connectivity",
    "ablation_response_normalization": "response_normalization",
    "ablation_overlapping_pooling": "pooling_overlap",
    "ablation_crop_reflection": "crop_reflection_augmentation",
    "ablation_pca_augmentation": "pca_color_augmentation",
    "ablation_dropout": "dropout",
    "ablation_remove_conv1": "convolution_depth",
    "ablation_remove_conv2": "convolution_depth",
    "ablation_remove_conv3": "convolution_depth",
    "ablation_remove_conv4": "convolution_depth",
    "ablation_remove_conv5": "convolution_depth",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for manifest experiment execution."""
    parser = argparse.ArgumentParser(
        description="Execute experiments declared in a YAML reproduction manifest."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Reproduction manifest or experiment configuration.",
    )
    parser.add_argument(
        "--exp",
        "--experiment",
        dest="experiment",
        type=str,
        default=None,
        help="Run one named experiment from the configuration.",
    )
    parser.add_argument(
        "--experiments",
        type=str,
        nargs="+",
        default=list(DEFAULT_EXPERIMENTS),
        help="Run the named experiments in manifest order.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run every experiment listed by the manifest's default experiment list.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override the selected experiment output directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the selected experiment random seed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and print selected jobs without executing them.",
    )
    return parser


def _repository_root() -> Path:
    """Return the repository root containing the runner."""
    return Path(__file__).resolve().parent.parent


def _absolute(path: str | Path) -> Path:
    """Resolve a repository-relative path against the repository root."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (_repository_root() / candidate).resolve()


def _mapping(value: Any, description: str) -> Mapping[str, Any]:
    """Return a mapping or raise a descriptive error."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{description} must be a mapping.")
    return value


def _experiment_descriptor(
    config: Mapping[str, Any],
    experiment_name: str,
) -> Mapping[str, Any]:
    """Return the manifest descriptor for one named experiment."""
    catalog = config.get("experiment_catalog", config.get("experiments", {}))
    catalog = _mapping(catalog, "experiment catalog")
    descriptor = catalog.get(experiment_name)
    if not isinstance(descriptor, Mapping):
        raise ValueError(f"Unknown experiment {experiment_name!r}.")
    return descriptor


def _experiment_operation(
    config: Mapping[str, Any],
    experiment_name: str,
) -> str:
    """Return the normalized operation for one named experiment."""
    descriptor = _experiment_descriptor(config, experiment_name)
    operation = descriptor.get("type", descriptor.get("operation"))
    if operation is None:
        raise ValueError(
            f"Experiment {experiment_name!r} does not define an operation type."
        )
    return str(operation).strip().lower()


def _selected_experiment_names(
    config: Mapping[str, Any],
    arguments: argparse.Namespace,
) -> list[str]:
    """Return selected experiment names in manifest order."""
    if arguments.experiment is not None:
        return [arguments.experiment]

    explicit = list(arguments.experiments)
    if explicit:
        catalog = _mapping(
            config.get("experiment_catalog", config.get("experiments", {})),
            "experiment catalog",
        )
        unknown = [name for name in explicit if name not in catalog]
        if unknown:
            raise ValueError(f"Unknown experiments: {', '.join(unknown)}")
        return explicit

    if arguments.all:
        manifest = _mapping(config.get("manifest", {}), "manifest")
        defaults = manifest.get("default_experiments", [])
        if not isinstance(defaults, list) or not defaults:
            raise ValueError(
                "The manifest does not define manifest.default_experiments."
            )
        return [str(name) for name in defaults]

    raise ValueError("Select an experiment with --exp, --experiments, or --all.")


def _write_resolved_config(
    config: Mapping[str, Any],
    output_dir: Path,
) -> Path:
    """Write a resolved configuration for a subprocess entry point."""
    destination = output_dir / "config_resolved_input.yaml"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output_file:
        yaml.safe_dump(dict(config), output_file, sort_keys=False)
    return destination


def _invoke_main(
    config: Mapping[str, Any],
    experiment_name: str,
    output_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Invoke the canonical main orchestrator in a subprocess."""
    resolved_path = _write_resolved_config(config, output_dir)
    command = [
        sys.executable,
        str(_absolute(_MAIN_ENTRY_POINT)),
        "--config",
        str(resolved_path),
        "--exp",
        experiment_name,
        "--output-dir",
        str(output_dir),
    ]
    if dry_run:
        command.append("--dry-run")
    completed = subprocess.run(
        command,
        cwd=str(_repository_root()),
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Experiment {experiment_name!r} failed with exit status "
            f"{completed.returncode}."
        )
    return {
        "experiment": experiment_name,
        "command": command,
        "exit_code": completed.returncode,
        "output_dir": str(output_dir),
    }


def _ablation_variants(
    manifest_config: Mapping[str, Any],
    experiment_name: str,
    descriptor: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    """Resolve requested ablation names into explicit YAML variant overrides."""
    ablation_name = _ABLATION_EXPERIMENTS.get(experiment_name)
    if ablation_name is None:
        raise ValueError(
            f"No ablation-matrix experiment is configured for {experiment_name!r}."
        )

    manifest = _mapping(manifest_config.get("manifest", {}), "manifest")
    ablation_path = manifest.get("ablation_config")
    if ablation_path is None:
        raise ValueError("The manifest does not define manifest.ablation_config.")

    ablation_config = resolve_config(_absolute(ablation_path), ablation_name)
    catalog = _mapping(
        ablation_config.get("experiment_catalog", ablation_config.get("experiments", {})),
        "ablation experiment catalog",
    )
    ablation_descriptor = _mapping(
        catalog.get(ablation_name),
        f"ablation experiment {ablation_name!r}",
    )
    available = ablation_descriptor.get("variants", [])
    if not isinstance(available, list):
        raise TypeError("Ablation variants must be configured as a list.")

    requested = descriptor.get("variants")
    if not isinstance(requested, list) or not requested:
        selected = list(available)
    else:
        selected = []
        for requested_name in requested:
            matches = [
                variant
                for variant in available
                if isinstance(variant, Mapping)
                and str(variant.get("name")) == str(requested_name)
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Ablation variant {requested_name!r} is not uniquely defined "
                    f"in {ablation_name!r}."
                )
            selected.append(matches[0])

    return [dict(variant) for variant in selected if isinstance(variant, Mapping)]


def _resolve_experiment(
    manifest_config: Mapping[str, Any],
    experiment_name: str,
    arguments: argparse.Namespace,
) -> tuple[dict[str, Any], Mapping[str, Any], Path]:
    """Resolve one manifest experiment and its final output directory."""
    resolved = resolve_config(_absolute(arguments.config), experiment_name)
    descriptor = _experiment_descriptor(manifest_config, experiment_name)

    experiment = resolved.get("experiment")
    if not isinstance(experiment, dict):
        experiment = {}
    experiment["name"] = experiment_name
    experiment["type"] = _experiment_operation(manifest_config, experiment_name)
    resolved["experiment"] = experiment

    if arguments.seed is not None:
        resolved["seed"] = int(arguments.seed)
        experiment["seed"] = int(arguments.seed)
    if arguments.output_dir is not None:
        resolved["output_dir"] = str(arguments.output_dir)
        experiment["output_dir"] = str(arguments.output_dir)

    output_value = resolved.get("output_dir", experiment.get("output_dir"))
    if output_value is None:
        raise ValueError(
            f"Experiment {experiment_name!r} does not define an output directory."
        )
    output_dir = _absolute(output_value)
    return resolved, descriptor, output_dir


def _run_ablation(
    manifest_config: Mapping[str, Any],
    resolved: dict[str, Any],
    descriptor: Mapping[str, Any],
    experiment_name: str,
    output_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    """Materialize explicit ablation overrides and invoke the main runner."""
    variants = _ablation_variants(
        manifest_config,
        experiment_name,
        descriptor,
    )
    experiment = resolved["experiment"]
    experiment["variants"] = variants
    experiment["type"] = "ablation"
    resolved["experiment"] = experiment
    return _invoke_main(
        resolved,
        experiment_name,
        output_dir,
        dry_run=dry_run,
    )


def _run_ensemble(
    resolved: dict[str, Any],
    descriptor: Mapping[str, Any],
    experiment_name: str,
    output_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    """Materialize explicit ensemble membership and invoke the main runner."""
    member_names = descriptor.get("member_experiments")
    if not isinstance(member_names, list) or not member_names:
        raise ValueError(
            f"Ensemble experiment {experiment_name!r} does not define "
            "member_experiments."
        )

    catalog = _mapping(
        resolved.get("experiment_catalog", resolved.get("experiments", {})),
        "experiment catalog",
    )
    members: list[dict[str, Any]] = []
    for member_name in member_names:
        member_descriptor = _mapping(
            catalog.get(str(member_name)),
            f"ensemble member {member_name!r}",
        )
        outputs = _mapping(member_descriptor.get("outputs", {}), "member outputs")
        checkpoint = outputs.get("checkpoint")
        if checkpoint is None:
            raise ValueError(
                f"Ensemble member {member_name!r} does not define a checkpoint "
                "output."
            )
        checkpoint_path = _absolute(checkpoint)
        members.append(
            {
                "name": str(member_name),
                "checkpoint_path": str(checkpoint_path),
                "variant": "pretrained"
                if "pretrained" in str(member_name)
                else "standard",
                "seed": int(member_descriptor.get("seed", 0)),
                "pretrained": "pretrained" in str(member_name),
                "class_mapping_hash": "",
            }
        )

    resolved["ensemble"] = {"members": members}
    resolved["experiment"]["type"] = "ensemble"
    return _invoke_main(
        resolved,
        experiment_name,
        output_dir,
        dry_run=dry_run,
    )


def _run_baseline(
    resolved: dict[str, Any],
    descriptor: Mapping[str, Any],
    output_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    """Execute a configured baseline through its existing entry point."""
    if dry_run:
        return {
            "operation": "baseline",
            "output_dir": str(output_dir),
            "dry_run": True,
        }

    baseline_name = descriptor.get("baseline")
    if baseline_name == "sparse_coding":
        from baselines.sparse_coding import run_sparse_coding_evaluation

        result = run_sparse_coding_evaluation(resolved, output_dir)
    elif baseline_name == "sift_fisher_vectors":
        from baselines.sift_fisher_vectors import (
            run_sift_fisher_vectors_evaluation,
        )

        result = run_sift_fisher_vectors_evaluation(resolved, output_dir)
    else:
        raise ValueError(f"Unsupported baseline {baseline_name!r}.")

    write_json(dict(result), output_dir / "metrics.json")
    return dict(result)


def _run_pretraining(
    resolved: dict[str, Any],
    output_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    """Execute the configured Fall 2011 pretraining stage."""
    if dry_run:
        return {
            "operation": "pretrain",
            "output_dir": str(output_dir),
            "dry_run": True,
        }
    result = run_pretraining(resolved)
    write_json(dict(result), output_dir / "metrics.json")
    return dict(result)


def _run_fine_tuning(
    resolved: dict[str, Any],
    descriptor: Mapping[str, Any],
    output_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    """Execute the configured ILSVRC-2012 fine-tuning stage."""
    if dry_run:
        return {
            "operation": "fine_tune",
            "output_dir": str(output_dir),
            "dry_run": True,
        }

    checkpoints = descriptor.get("checkpoints")
    checkpoint_path: Path | None = None
    if isinstance(checkpoints, Mapping):
        value = checkpoints.get("pretrained")
        if value is not None:
            checkpoint_path = _absolute(value)
    if checkpoint_path is None:
        raise ValueError(
            "Fine-tuning requires an explicit pretrained checkpoint path."
        )

    result = run_fine_tuning(
        resolved,
        pretrained_checkpoint_path=checkpoint_path,
    )
    write_json(dict(result), output_dir / "metrics.json")
    return dict(result)


def run_experiment(
    manifest_config: Mapping[str, Any],
    experiment_name: str,
    arguments: argparse.Namespace,
) -> dict[str, Any]:
    """Resolve and execute one manifest experiment."""
    resolved, descriptor, output_dir = _resolve_experiment(
        manifest_config,
        experiment_name,
        arguments,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    operation = _experiment_operation(manifest_config, experiment_name)

    if operation == "ablation":
        return _run_ablation(
            manifest_config,
            resolved,
            descriptor,
            experiment_name,
            output_dir,
            arguments.dry_run,
        )
    if operation in {"ensemble", "ensemble_evaluation"}:
        return _run_ensemble(
            resolved,
            descriptor,
            experiment_name,
            output_dir,
            arguments.dry_run,
        )
    if operation == "baseline":
        return _run_baseline(
            resolved,
            descriptor,
            output_dir,
            arguments.dry_run,
        )
    if operation == "pretrain":
        return _run_pretraining(
            resolved,
            output_dir,
            arguments.dry_run,
        )
    if operation == "fine_tune":
        return _run_fine_tuning(
            resolved,
            descriptor,
            output_dir,
            arguments.dry_run,
        )
    if operation in {
        "train",
        "train_and_evaluate",
        "evaluate",
        "figure",
        "table",
    }:
        return _invoke_main(
            resolved,
            experiment_name,
            output_dir,
            dry_run=arguments.dry_run,
        )
    raise ValueError(f"Unsupported operation type {operation!r}.")


def verify_required_outputs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Verify required manifest artifacts and write an audit report."""
    required = config.get("required_outputs", [])
    if not isinstance(required, list):
        raise TypeError("required_outputs must be a list.")

    records: list[dict[str, Any]] = []
    missing: list[str] = []
    for entry in required:
        if not isinstance(entry, Mapping):
            raise TypeError("Each required output entry must be a mapping.")
        path_value = entry.get("path")
        if path_value is None:
            raise ValueError("Each required output entry must define a path.")
        path = _absolute(path_value)
        exists = path.is_file()
        is_required = bool(entry.get("required", True))
        records.append(
            {
                "experiment": entry.get("experiment"),
                "path": str(path),
                "required": is_required,
                "exists": exists,
            }
        )
        if is_required and not exists:
            missing.append(str(path))

    report = {
        "required_outputs": records,
        "missing_required_outputs": missing,
        "status": "passed" if not missing else "failed",
    }
    write_json(report, _absolute("results/audit/audit_report.json"))
    if missing:
        raise FileNotFoundError(
            "Required reproduction artifacts are missing:\n"
            + "\n".join(missing)
        )
    return report


def main(argv: list[str] | None = None) -> int:
    """Execute selected manifest experiments."""
    arguments = build_parser().parse_args(argv)
    config_path = _absolute(arguments.config)
    manifest_config = resolve_config(config_path)
    experiment_names = _selected_experiment_names(manifest_config, arguments)

    results: list[dict[str, Any]] = []
    for experiment_name in experiment_names:
        result = run_experiment(
            manifest_config,
            experiment_name,
            arguments,
        )
        results.append(result)
        print(json.dumps(result, indent=2, sort_keys=True, default=str))

    if "final_audit" in experiment_names and not arguments.dry_run:
        verify_required_outputs(manifest_config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())