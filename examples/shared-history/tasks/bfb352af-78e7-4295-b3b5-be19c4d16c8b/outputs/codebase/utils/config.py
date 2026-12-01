## utils/config.py
"""Dataclass-backed configuration for the AlexNet reproduction experiments.

Configuration precedence is:

1. Paper-exact dataclass defaults.
2. A registered preset.
3. A YAML or JSON configuration file.
4. Dotted-path command-line overrides.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import os
import warnings
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# --- Image preprocessing (Section 2 of the paper) ---
CENTERED_SIZE = 256
CROP_SIZE = 224
INPUT_CHANNELS = 3

# --- Architecture (Section 3.5) ---
CONV1_KERNEL = 11
CONV1_STRIDE = 4
CONV1_OUT = 96
CONV2_KERNEL = 5
CONV2_OUT = 256
CONV3_KERNEL = 3
CONV3_OUT = 384
CONV4_KERNEL = 3
CONV4_OUT = 384
CONV5_KERNEL = 3
CONV5_OUT = 256
FC_HIDDEN = 4096
NUM_CLASSES_ILSVRC = 1000
NUM_CLASSES_FALL2011 = 22000
NUM_CLASSES_FALL2009 = 10184

# --- Local response normalization (Section 3.3, Equation 2) ---
LRN_K = 2.0
LRN_N = 5
LRN_ALPHA = 1e-4
LRN_BETA = 0.75

# --- Overlapping max pooling (Section 3.4) ---
POOL_KERNEL = 3
POOL_STRIDE = 2
POOL_KERNEL_NON_OVERLAPPING = 2

# --- Dropout (Section 4.2) ---
DROPOUT_P = 0.5

# --- Weight initialization (Section 5, Algorithm A5) ---
WEIGHT_INIT_STD = 0.01
BIAS_INIT_POSITIVE_LAYERS = ("conv2", "conv4", "conv5", "fc1", "fc2")
BIAS_INIT_ZERO_LAYERS = ("conv1", "conv3", "fc3")

# --- Optimization (Section 5, Equation 4) ---
BATCH_SIZE = 128
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
INITIAL_LR = 0.01

# --- Learning-rate schedule (Algorithm A12) ---
LR_REDUCTION_FACTOR = 0.1
MAX_LR_REDUCTIONS = 3
EPOCHS = 90

# --- PCA color augmentation (Section 4.1, Equation 3) ---
PCA_ALPHA_STD = 0.1

# --- Test-time evaluation (Section 4.1) ---
NUM_TEST_PATCHES = 5
NUM_TEST_PATCHES_WITH_FLIP = 10


@dataclass
class LRNConfig:
    """Local response normalization parameters from Equation 2."""

    enabled: bool = True
    k: float = LRN_K
    n: int = LRN_N
    alpha: float = LRN_ALPHA
    beta: float = LRN_BETA
    apply_after: Tuple[str, ...] = ("conv1", "conv2")


@dataclass
class PoolingConfig:
    """Max-pooling geometry and insertion points."""

    kernel_size: int = POOL_KERNEL
    stride: int = POOL_STRIDE
    padding: int = 0
    overlapping: bool = True
    apply_after: Tuple[str, ...] = ("conv1", "conv2", "conv5")


@dataclass
class DropoutConfig:
    """Dropout probabilities and the canonical inference-time scale."""

    fc1: float = DROPOUT_P
    fc2: float = DROPOUT_P
    enabled: bool = True
    inference_scale: float = 0.5


@dataclass
class ConvLayerSpec:
    """Description of a single convolutional layer."""

    name: str
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    groups: int = 1
    bias_init: float = 0.0


@dataclass
class InitConfig:
    """Weight and bias initialization from Algorithm A5."""

    weight_std: float = WEIGHT_INIT_STD
    weight_mean: float = 0.0
    distribution: str = "normal"
    bias_values: Dict[str, float] = field(
        default_factory=lambda: {
            "conv1": 0.0,
            "conv2": 1.0,
            "conv3": 0.0,
            "conv4": 1.0,
            "conv5": 1.0,
            "fc1": 1.0,
            "fc2": 1.0,
            "fc3": 0.0,
        }
    )
    num_classes_bias_init: float = 0.0


@dataclass
class ModelConfig:
    """Architecture selection and model dimensions."""

    name: str = "alexnet"
    num_classes: int = NUM_CLASSES_ILSVRC
    activation: str = "relu"
    conv1_width: int = CONV1_OUT
    conv2_width: int = CONV2_OUT
    conv3_width: int = CONV3_OUT
    conv4_width: int = CONV4_OUT
    conv5_width: int = CONV5_OUT
    fc_width: int = FC_HIDDEN
    conv_padding_2to5: int = 2
    lrn: LRNConfig = field(default_factory=LRNConfig)
    pooling: PoolingConfig = field(default_factory=PoolingConfig)
    dropout: DropoutConfig = field(default_factory=DropoutConfig)
    init: InitConfig = field(default_factory=InitConfig)
    removed_layers: Tuple[str, ...] = ()
    extra_conv_layer: bool = False
    sixth_conv_width: int = 384
    sixth_conv_kernel: int = 3
    sixth_conv_padding: int = 1
    partition: str = "two_gpu"


@dataclass
class DataConfig:
    """Dataset, preprocessing, and augmentation configuration."""

    dataset: str = "ilsvrc2010"
    root: str = "data/ilsvrc-2010"
    num_classes: int = 1000
    centered_size: int = CENTERED_SIZE
    crop_size: int = CROP_SIZE
    mean_file: str = "artifacts/ilsvrc2010_mean.npz"
    pca_file: str = "artifacts/ilsvrc2010_pca.npz"
    random_crop: bool = True
    random_horizontal_flip: bool = True
    pca_augmentation: bool = True
    pca_alpha_std: float = PCA_ALPHA_STD
    num_workers: int = 8
    prefetch_factor: int = 2
    persistent_workers: bool = True
    split_seed: int = 0
    split_ratio: float = 0.5


@dataclass
class OptimConfig:
    """Stochastic-gradient-descent configuration."""

    optimizer: str = "sgd"
    batch_size: int = BATCH_SIZE
    learning_rate: float = INITIAL_LR
    momentum: float = MOMENTUM
    weight_decay: float = WEIGHT_DECAY
    nesterov: bool = False
    grad_clip: Optional[float] = None
    amp: bool = False
    epochs: int = EPOCHS


@dataclass
class SchedulerConfig:
    """Validation-monitored divide-by-ten learning-rate schedule."""

    name: str = "manual_divide_by_10"
    initial_lr: float = INITIAL_LR
    factor: float = LR_REDUCTION_FACTOR
    max_reductions: int = MAX_LR_REDUCTIONS
    monitor: str = "val_top1_error"
    mode: str = "min"
    patience: int = 5
    validation_interval_steps: int = 5000
    min_lr: float = INITIAL_LR * LR_REDUCTION_FACTOR**MAX_LR_REDUCTIONS


@dataclass
class EvalConfig:
    """Test-time crop and reflection evaluation configuration."""

    patch_count: int = NUM_TEST_PATCHES
    use_reflections: bool = True
    protocol: str = "ten_patch"
    topk: Tuple[int, ...] = (1, 5)
    save_predictions: bool = True


@dataclass
class ExperimentConfig:
    """Top-level resolved experiment configuration."""

    name: str
    output_dir: str = "results"
    seed: int = 0
    deterministic: bool = False
    distributed: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    notes: str = ""

    # Ensemble and transfer controls used by the ILSVRC-2012 experiments.
    num_models: int = 1
    pretrained_checkpoints: List[str] = field(default_factory=list)
    pretrained_model: bool = False
    init_checkpoint: Optional[str] = None

    # CIFAR-10 Figure 1 reconstruction controls.
    lr_sweep: List[float] = field(
        default_factory=lambda: [0.01, 0.05, 0.1, 0.2, 0.5]
    )
    criterion_train_error: float = 0.25
    four_layer_cnn: bool = True

    def __post_init__(self) -> None:
        """Validate cross-section consistency and normalize collection fields."""
        if self.model.num_classes != self.data.num_classes:
            raise ValueError(
                "model.num_classes and data.num_classes must match "
                f"(got {self.model.num_classes} and {self.data.num_classes})"
            )

        if self.model.pooling.kernel_size > self.model.pooling.stride:
            self.model.pooling.overlapping = True
        else:
            self.model.pooling.overlapping = False

        if not self.model.pooling.overlapping and not (
            self.model.pooling.kernel_size == 2
            and self.model.pooling.stride == 2
        ):
            raise ValueError(
                "Non-overlapping pooling requires kernel_size=2 and stride=2"
            )

        self.model.removed_layers = tuple(self.model.removed_layers)
        self.model.lrn.apply_after = tuple(self.model.lrn.apply_after)
        self.model.pooling.apply_after = tuple(self.model.pooling.apply_after)
        self.eval.topk = tuple(self.eval.topk)
        self.pretrained_checkpoints = list(self.pretrained_checkpoints)
        self.lr_sweep = list(self.lr_sweep)

    def to_dict(self) -> Dict[str, Any]:
        """Recursively convert this configuration to plain Python values."""

        def convert(value: Any) -> Any:
            if is_dataclass(value) and not isinstance(value, type):
                return {
                    item.name: convert(getattr(value, item.name))
                    for item in fields(value)
                }
            if isinstance(value, dict):
                return {str(key): convert(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [convert(item) for item in value]
            if isinstance(value, Path):
                return str(value)
            return value

        return convert(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        """Construct a configuration from a nested dictionary.

        Unknown keys are ignored with a warning, as required by the public
        module contract. Known nested dataclass sections are constructed using
        their own field types.
        """
        if not isinstance(d, dict):
            raise TypeError("Configuration input must be a dictionary")

        values: Dict[str, Any] = {}
        top_level_fields = {item.name: item for item in fields(cls)}

        for key, value in d.items():
            if key not in top_level_fields:
                warnings.warn(
                    f"Ignoring unknown configuration key: {key}",
                    stacklevel=2,
                )
                continue
            values[key] = value

        nested_types = {
            "model": ModelConfig,
            "data": DataConfig,
            "optim": OptimConfig,
            "scheduler": SchedulerConfig,
            "eval": EvalConfig,
        }
        for key, nested_type in nested_types.items():
            if key in values and isinstance(values[key], dict):
                values[key] = _construct_dataclass(nested_type, values[key])

        return cls(**values)

    def apply_overrides(self, overrides: Dict[str, Any]) -> "ExperimentConfig":
        """Return a deep copy with dotted-path overrides applied."""
        if not isinstance(overrides, dict):
            raise TypeError("Overrides must be a dictionary")

        result = copy.deepcopy(self)
        for dotted_path, value in overrides.items():
            _set_dotted_value(result, dotted_path, value)
        result.__post_init__()
        return result


ConfigType = TypeVar("ConfigType", bound="ExperimentConfig")


def _construct_dataclass(
    dataclass_type: Type[ConfigType], values: Dict[str, Any]
) -> ConfigType:
    """Construct a dataclass while warning about unsupported keys."""
    valid_fields = {item.name for item in fields(dataclass_type)}
    selected: Dict[str, Any] = {}
    for key, value in values.items():
        if key not in valid_fields:
            warnings.warn(
                f"Ignoring unknown configuration key: {key}",
                stacklevel=3,
            )
            continue
        selected[key] = value
    return dataclass_type(**selected)


def _set_dotted_value(
    config: ExperimentConfig, dotted_path: str, value: Any
) -> None:
    """Set a nested configuration attribute using a dotted path."""
    if not dotted_path:
        raise ValueError("Override path must not be empty")

    parts = dotted_path.split(".")
    current: Any = config
    for part in parts[:-1]:
        if not hasattr(current, part):
            raise KeyError(f"Unknown configuration path: {dotted_path}")
        current = getattr(current, part)

    leaf = parts[-1]
    if not hasattr(current, leaf):
        raise KeyError(f"Unknown configuration path: {dotted_path}")

    if leaf == "removed_layers" and isinstance(value, str):
        value = [item.strip() for item in value.split(",") if item.strip()]

    setattr(current, leaf, value)


def merge_dicts(
    base: Dict[str, Any], override: Dict[str, Any]
) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    if not isinstance(base, dict) or not isinstance(override, dict):
        raise TypeError("Both arguments to merge_dicts must be dictionaries")

    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _default_experiment() -> ExperimentConfig:
    """Create the canonical ILSVRC-2010 configuration."""
    return ExperimentConfig(
        name="alexnet_ilsvrc2010",
        model=ModelConfig(name="alexnet", partition="two_gpu"),
        data=DataConfig(dataset="ilsvrc2010"),
        optim=OptimConfig(
            batch_size=BATCH_SIZE,
            learning_rate=INITIAL_LR,
            momentum=MOMENTUM,
            weight_decay=WEIGHT_DECAY,
            epochs=EPOCHS,
        ),
        scheduler=SchedulerConfig(initial_lr=INITIAL_LR),
        eval=EvalConfig(protocol="ten_patch"),
    )


def _preset_registry() -> Dict[str, ExperimentConfig]:
    """Build all registered presets."""
    main = _default_experiment()

    ilsvrc2012 = copy.deepcopy(main)
    ilsvrc2012.name = "alexnet_ilsvrc2012"
    ilsvrc2012.data.dataset = "ilsvrc2012"
    ilsvrc2012.data.root = "data/ilsvrc-2012"
    ilsvrc2012.data.mean_file = "artifacts/ilsvrc2012_mean.npz"
    ilsvrc2012.data.pca_file = "artifacts/ilsvrc2012_pca.npz"

    no_lrn = copy.deepcopy(main)
    no_lrn.name = "ablation_no_lrn"
    no_lrn.model.lrn.enabled = False

    non_overlapping = copy.deepcopy(main)
    non_overlapping.name = "ablation_non_overlapping_pool"
    non_overlapping.model.pooling.kernel_size = POOL_KERNEL_NON_OVERLAPPING
    non_overlapping.model.pooling.stride = 2
    non_overlapping.model.pooling.overlapping = False

    no_translation = copy.deepcopy(main)
    no_translation.name = "ablation_no_translation"
    no_translation.data.random_crop = False
    no_translation.data.random_horizontal_flip = False

    no_pca = copy.deepcopy(main)
    no_pca.name = "ablation_no_pca"
    no_pca.data.pca_augmentation = False

    no_dropout = copy.deepcopy(main)
    no_dropout.name = "ablation_no_dropout"
    no_dropout.model.dropout.enabled = False
    no_dropout.model.dropout.fc1 = 0.0
    no_dropout.model.dropout.fc2 = 0.0

    shallow = copy.deepcopy(main)
    shallow.name = "ablation_shallow"
    shallow.model.name = "shallow_cnn"
    shallow.model.removed_layers = ()

    cifar = copy.deepcopy(main)
    cifar.name = "cifar_relu_speed"
    cifar.model.name = "shallow_cnn"
    cifar.model.num_classes = 10
    cifar.data.dataset = "cifar10"
    cifar.data.root = "data/cifar10"
    cifar.data.num_classes = 10
    cifar.data.centered_size = 32
    cifar.data.crop_size = 32
    cifar.data.mean_file = "artifacts/cifar10_mean.npz"
    cifar.data.pca_file = "artifacts/cifar10_pca.npz"
    cifar.data.random_crop = False
    cifar.data.random_horizontal_flip = False
    cifar.data.pca_augmentation = False
    cifar.optim.weight_decay = 0.0
    cifar.eval.protocol = "single_center"

    fall2009 = copy.deepcopy(main)
    fall2009.name = "imagenet_fall2009"
    fall2009.model.name = "columnar_cnn"
    fall2009.model.num_classes = NUM_CLASSES_FALL2009
    fall2009.model.extra_conv_layer = True
    fall2009.data.dataset = "imagenet_fall2009"
    fall2009.data.root = "data/imagenet-fall2009"
    fall2009.data.num_classes = NUM_CLASSES_FALL2009
    fall2009.data.mean_file = "artifacts/imagenet_fall2009_mean.npz"
    fall2009.data.pca_file = "artifacts/imagenet_fall2009_pca.npz"
    fall2009.data.split_seed = 0
    fall2009.data.split_ratio = 0.5

    fall2011 = copy.deepcopy(main)
    fall2011.name = "imagenet_fall2011_pretrain"
    fall2011.model.num_classes = NUM_CLASSES_FALL2011
    fall2011.model.extra_conv_layer = True
    fall2011.data.dataset = "imagenet_fall2011"
    fall2011.data.root = "data/imagenet-fall2011"
    fall2011.data.num_classes = NUM_CLASSES_FALL2011
    fall2011.data.mean_file = "artifacts/imagenet_fall2011_mean.npz"
    fall2011.data.pca_file = "artifacts/imagenet_fall2011_pca.npz"
    fall2011.optim.batch_size = BATCH_SIZE
    fall2011.optim.learning_rate = INITIAL_LR

    return {
        "ablation_no_dropout": no_dropout,
        "ablation_no_lrn": no_lrn,
        "ablation_no_pca": no_pca,
        "ablation_no_translation": no_translation,
        "ablation_non_overlapping_pool": non_overlapping,
        "ablation_shallow": shallow,
        "alexnet_ilsvrc2010": main,
        "alexnet_ilsvrc2012": ilsvrc2012,
        "cifar_relu_speed": cifar,
        "imagenet_fall2009": fall2009,
        "imagenet_fall2011_pretrain": fall2011,
    }


PRESETS: Dict[str, ExperimentConfig] = _preset_registry()


def preset_names() -> List[str]:
    """Return all registered preset names in sorted order."""
    return sorted(PRESETS)


def get_preset(name: str) -> ExperimentConfig:
    """Return a deep copy of a registered preset."""
    if name not in PRESETS:
        raise KeyError(
            f"Unknown preset {name!r}; valid presets are: "
            f"{', '.join(preset_names())}"
        )
    return copy.deepcopy(PRESETS[name])


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML mapping from a file."""
    config_path = Path(path)
    if not config_path.exists():
        available = sorted(
            item.name for item in CONFIG_DIR.glob("*.y*ml") if item.is_file()
        )
        raise FileNotFoundError(
            f"YAML configuration not found: {config_path}. "
            f"Available configurations in {CONFIG_DIR}: {available}"
        )

    with config_path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"YAML configuration must contain a mapping: {config_path}")
    return loaded


def load_json(path: str | Path) -> Dict[str, Any]:
    """Load a JSON object from a file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"JSON configuration not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as stream:
        loaded = json.load(stream)
    if not isinstance(loaded, dict):
        raise ValueError(f"JSON configuration must contain an object: {config_path}")
    return loaded


def _load_config_file(path: str | Path) -> Dict[str, Any]:
    """Load either a YAML or JSON configuration according to its suffix."""
    config_path = Path(path)
    if config_path.suffix.lower() == ".json":
        return load_json(config_path)
    return load_yaml(config_path)


def load_config(
    path: Optional[str | Path] = None,
    preset: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> ExperimentConfig:
    """Resolve a configuration using preset, file, and override precedence."""
    base = get_preset(preset) if preset is not None else get_preset(
        "alexnet_ilsvrc2010"
    )

    if path is not None:
        file_values = _load_config_file(path)
        merged = merge_dicts(base.to_dict(), file_values)
        base = ExperimentConfig.from_dict(merged)

    if overrides:
        base = base.apply_overrides(overrides)
    return base


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    """Write a configuration as YAML or JSON."""
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = cfg.to_dict()

    if config_path.suffix.lower() == ".json":
        with config_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
    else:
        with config_path.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(payload, stream, sort_keys=False)


def _coerce_override_value(value: str) -> Any:
    """Convert a command-line string to a scalar, list, or JSON-compatible value."""
    stripped = value.strip()

    lowered = stripped.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None

    if "," in stripped:
        return [_coerce_override_value(item) for item in stripped.split(",")]

    try:
        return int(stripped)
    except ValueError:
        pass

    try:
        return float(stripped)
    except ValueError:
        pass

    if stripped.startswith(("[", "{")):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

    return stripped


def parse_overrides(items: List[str]) -> Dict[str, Any]:
    """Parse repeated ``key=value`` overrides into a nested dictionary."""
    parsed: Dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid override {item!r}; expected key=value")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid override {item!r}; key must not be empty")
        value = _coerce_override_value(raw_value)
        _set_nested_mapping(parsed, key, value)
    return parsed


def _set_nested_mapping(target: Dict[str, Any], dotted_path: str, value: Any) -> None:
    """Set a value in a nested dictionary using a dotted path."""
    parts = dotted_path.split(".")
    current = target
    for part in parts[:-1]:
        nested = current.get(part)
        if not isinstance(nested, dict):
            nested = {}
            current[part] = nested
        current = nested
    current[parts[-1]] = value


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line interface for experiment configuration."""
    parser = argparse.ArgumentParser(
        description="Train or evaluate the AlexNet reproduction experiments."
    )
    parser.add_argument("--exp", dest="name", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--model",
        choices=(
            "alexnet",
            "two_gpu",
            "single_gpu_half_width",
            "no_lrn",
            "non_overlapping_pool",
            "no_translation_augmentation",
            "no_pca_augmentation",
            "no_dropout",
            "shallow_cnn",
            "local_contrast_normalization",
            "columnar_cnn",
        ),
        default=None,
    )
    parser.add_argument(
        "--activation", choices=("relu", "tanh", "sigmoid"), default=None
    )
    parser.add_argument(
        "--removed-layer",
        choices=("conv1", "conv2", "conv3", "conv4", "conv5"),
        default=None,
    )
    parser.add_argument("--num-models", type=int, default=None)
    parser.add_argument("--checkpoint", "--init-checkpoint", dest="checkpoint", default=None)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    return build_arg_parser().parse_args(argv)


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    """Create the final configuration from parsed command-line arguments."""
    raw_overrides = getattr(args, "overrides", None) or []
    overrides = parse_overrides(raw_overrides)
    cfg = load_config(
        path=getattr(args, "config", None),
        preset=getattr(args, "preset", None),
        overrides=overrides,
    )

    name = getattr(args, "name", None)
    if name:
        cfg.name = name

    output_dir = getattr(args, "output_dir", None)
    if output_dir is not None:
        cfg.output_dir = output_dir

    seed = getattr(args, "seed", None)
    if seed is not None:
        cfg.seed = seed

    epochs = getattr(args, "epochs", None)
    if epochs is not None:
        cfg.optim.epochs = epochs

    model_name = getattr(args, "model", None)
    if model_name is not None:
        cfg.model.name = model_name

    activation = getattr(args, "activation", None)
    if activation is not None:
        cfg.model.activation = activation

    removed_layer = getattr(args, "removed_layer", None)
    if removed_layer is not None:
        cfg.model.removed_layers = (removed_layer,)

    num_models = getattr(args, "num_models", None)
    if num_models is not None:
        cfg.num_models = num_models

    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint is not None:
        cfg.init_checkpoint = checkpoint

    if bool(getattr(args, "distributed", False)):
        cfg.distributed = True

    cfg.__post_init__()
    return cfg


def describe_config(cfg: ExperimentConfig) -> str:
    """Return a compact one-line configuration summary."""
    return (
        f"model={cfg.model.name} dataset={cfg.data.dataset} "
        f"batch_size={cfg.optim.batch_size} lr={cfg.optim.learning_rate} "
        f"momentum={cfg.optim.momentum} "
        f"weight_decay={cfg.optim.weight_decay} epochs={cfg.optim.epochs} "
        f"patches={cfg.eval.protocol}"
    )


def config_hash(cfg: ExperimentConfig) -> str:
    """Return the stable SHA-256 digest of a configuration."""
    canonical = json.dumps(
        cfg.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()