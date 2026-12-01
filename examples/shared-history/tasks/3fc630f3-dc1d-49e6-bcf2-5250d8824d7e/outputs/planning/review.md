# Final Interface Consistency Review

## Overall assessment

The specifications are **not implementation-ready as written**. The main blockers are:

1. The canonical CNN layer count is contradictory.
2. Several imported functions and classes do not exist in their target modules.
3. Evaluation data shape assumptions conflict with ten-patch extraction.
4. Experiment operation types differ between `main.py` and the reproduction manifest.
5. The ensemble manifest does not define the five independently trained checkpoints it requires.
6. Configuration inheritance and configuration key names are inconsistent across modules.
7. Figure/table dispatcher signatures do not match the figure/table module interfaces.
8. There are circular or invalid dependency edges between orchestration, training, data, and evaluation.

The following resolutions should be treated as binding interface decisions.

---

## 1. Critical model architecture conflicts

### 1.1 The canonical model has both eight and nine weighted layers

**Conflict**

`configs/paper.yaml` defines:

- 5 convolutional layers
- 2 hidden fully connected layers of 4096 units
- 1 output projection to 1000 classes
- 8 total weight-bearing layers

However, `model/cnn.py` requires:

- `fc1`: 4096
- `fc2`: 4096
- `fc3`: 4096
- `classifier`: 1000

That is 5 + 4 = **9 weighted layers**. The module also repeatedly calls FC3 a required hidden layer even though the configuration explicitly rejects an additional 4096-unit layer.

**Impact**

- `model.weighted_layers == 8` validation conflicts with `AlexNetCNN`.
- Checkpoints and metadata cannot have one stable layer count.
- Pretraining transfer logic expects FC1–FC3, while the canonical config only permits two hidden FC layers.
- Figure 2’s validation of five convolutions plus three FC layers conflicts with the model’s nine weighted layers.

**Resolution**

Use this canonical representation:

- Conv1–Conv5
- FC1: `Linear(9216, 4096)`
- FC2: `Linear(4096, 4096)`
- Output/classifier: `Linear(4096, num_classes)`
- Softmax: non-weighted

Total weighted layers:

\[
5 + 3 = 8
\]

The final 4096-dimensional retrieval feature is the **FC2/ReLU output**.

Required changes:

- Remove the separate 4096-unit `fc3` from `AlexNetCNN`.
- Rename `classifier` to a documented output projection, or retain `classifier` while removing `fc3`.
- Update `extract_features()`, metadata, checkpoint transfer, and all references to “FC3”.
- Update initialization metadata to use:
  - FC1 bias: 1
  - FC2 bias: 1
  - output projection bias: 0
- Remove the extra `fc3: 0.0` entry or label it as an alias of the output projection.

---

### 1.2 Figure 2 expects a separate softmax after FC3

**Conflict**

`figures/figure2.py` requires this sequence:

> Conv1–Conv5 → FC1 → FC2 → FC3 → softmax

But the canonical model uses the output projection as the third weighted fully connected layer. A separate non-weighted softmax is valid, but there is no additional FC3 hidden layer.

**Resolution**

Render:

> Conv1–Conv5 → FC1 → FC2 → Output projection → Softmax

Alternatively, display “FC3/output projection” as one box if reproducing the paper’s terminology. Do not display both a 4096-unit FC3 and a separate output projection.

---

### 1.3 Weighted-layer counting is not consistently defined

**Conflict**

`model/factory.describe_model()` says the principal model has:

> five convolutional plus three fully connected layers, followed by the output projection

That wording implies four FC-related weighted modules when the output projection is also one of the three.

**Resolution**

Define a single counting rule:

- Principal model: 5 convolutional + 2 hidden FC + 1 output projection = 8 weighted layers.
- Sixth-convolution model: 6 convolutional + 2 hidden FC + 1 output projection = 9 weighted layers.

Implement this rule once in `model/factory.describe_model()` and reuse it in configuration validation, checkpoint metadata, and figure consistency checks.

---

## 2. Missing public interfaces and import mismatches

### 2.1 `main.py` imports configuration functions that are not specified

**Conflict**

`main.py` imports:

```python
from utils.config import load_config, resolve_config
```

`utils/config.py` specifies `load_config`, but not `resolve_config`.

It also requires experiment resolution by experiment ID, while `ConfigLoader` only specifies generic inheritance and override handling.

**Resolution**

Add and standardize:

```python
def resolve_config(
    path: str | Path,
    experiment_name: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
```

It should:

1. Load the YAML.
2. Resolve `base`/`extends` inheritance.
3. Resolve the selected experiment from `experiment_catalog` or `experiments`.
4. Apply experiment-specific overrides.
5. Apply CLI overrides.
6. Validate the resulting configuration.

Update `main.load_experiment()` to call this function.

---

### 2.2 `model/factory.py` imports a missing function

**Conflict**

`model/factory.py` imports:

```python
from utils.config import resolve_model_config
```

No such function exists in the `utils.config` specification.

**Resolution**

Either:

- add `resolve_model_config(config) -> dict` to `utils.config`, or
- replace the import with `extract_model_config()` defined in `model.factory`.

The cleaner option is to keep model extraction in `model/factory.py` and remove the unused config-layer dependency.

---

### 2.3 `main.py` uses `build_dataloaders`, but only singular functions exist

**Conflict**

`main.py` calls:

```python
build_dataloaders(config, split="train")
build_dataloaders(config, split="validation")
```

`data/factory.py` specifies:

```python
build_dataloader(...)
```

No plural function is defined.

`training/pretrain_finetune.py` also imports `build_dataloaders`.

**Resolution**

Use the singular interface consistently:

```python
train_loader = build_dataloader(config, split="train")
validation_loader = build_dataloader(config, split="validation")
```

Replace all `build_dataloaders` imports and calls.

---

### 2.4 `training/trainer.py` imports missing logging functions

**Conflict**

`training/trainer.py` imports:

```python
from utils.logging import get_logger, log_metrics
```

`utils/logging.py` defines:

- `get_logger`
- `RunLogger.metric(...)`
- module-level `write_json`/`write_csv`

It does not define `log_metrics`.

**Resolution**

Either add:

```python
def log_metrics(
    logger: logging.Logger | RunLogger,
    records: Iterable[Mapping[str, Any]],
) -> None:
```

or replace it with `RunLogger.metric()` calls. Prefer adding a small adapter so trainers can support both standard and structured loggers.

---

### 2.5 `main.py` imports missing metadata functions

**Conflict**

`main.py` imports:

```python
from utils.logging import setup_logging, log_run_metadata
```

`utils/logging.py` specifies:

- `setup_logger`
- `capture_run_metadata`
- `RunLogger`

It does not specify `setup_logging` or `log_run_metadata`.

**Resolution**

Use the existing names:

```python
from utils.logging import setup_logger, capture_run_metadata
```

or add compatibility wrappers with one canonical implementation.

---

### 2.6 `utils.paths` lacks imported module-level functions

**Conflict**

Several modules import:

```python
from utils.paths import raw_data_root, processed_data_root, dataset_root
```

or:

```python
from utils.paths import resolve_output_path
```

The `utils.paths` specification only defines `ProjectPaths` and `get_project_paths()`.

**Resolution**

Add these functions:

```python
def raw_data_root(root=None) -> Path: ...
def processed_data_root(root=None) -> Path: ...
def dataset_root(dataset: str, root=None) -> Path: ...
def resolve_output_path(path, output_root=None, root=None) -> Path: ...
```

Alternatively, update all callers to use `get_project_paths()`. The latter is more consistent, but the table and download interfaces currently expect module-level helpers.

---

### 2.7 `data/factory.py` imports `load_config` unnecessarily and incorrectly

**Conflict**

`data/factory.py` imports `load_config` from `utils.config`, but its APIs receive an already resolved configuration.

**Resolution**

Remove the import. The factory must never reload or re-resolve configuration internally, because that can erase experiment-level overrides and provenance.

---

### 2.8 `data.download` imports missing path helpers

**Conflict**

`data/download.py` imports:

```python
from utils.paths import raw_data_root, processed_data_root, dataset_root
```

These are absent from the current `utils.paths` contract.

**Resolution**

Use the same path-helper resolution from §2.6 and add a repository-root-aware test for each import.

---

### 2.9 Preprocessing function names do not match imports

**Conflict**

`data/imagenet.py` and `data/augmentation.py` import:

```python
center_crop_256
resize_shorter_side
```

But `data/preprocess.py` defines:

```python
center_crop
resize_shorter_side
```

There is no `center_crop_256`.

**Resolution**

Remove the `_256` suffix consistently:

```python
from data.preprocess import center_crop, resize_shorter_side
```

Alternatively, add `center_crop_256` as a compatibility alias, but one canonical name is preferable.

---

### 2.10 Evaluation imports a nonexistent patch function

**Conflict**

`evaluation/prediction.py` imports:

```python
from data.preprocess import extract_five_test_patches
```

`data/preprocess.py` defines:

```python
extract_five_patches
extract_ten_patches
```

**Resolution**

Change the import to:

```python
from data.preprocess import extract_five_patches
```

---

### 2.11 `ImageNetPretrainingView` is imported from the wrong module

**Conflict**

`data/fall2011.py` imports:

```python
from data.base import ImageDataset, ImageNetPretrainingView
```

`ImageNetPretrainingView` is defined in `data.imagenet.py`, not `data/base.py`.

**Resolution**

Change the import to:

```python
from data.imagenet import ImageNetPretrainingView
```

---

### 2.12 Table modules call baseline functions that do not exist

**Conflict**

Table 1 expects:

```python
run_sparse_coding_evaluation(...)
run_sift_fisher_vectors_evaluation(...)
```

but the baseline specifications define:

```python
run_baseline(config_path, output_dir)
```

Table 2 similarly expects a dedicated `run_sift_fisher_vectors_ilsvrc2012_evaluation`, while the module defines `run_baseline`.

**Resolution**

Choose one canonical baseline entry-point pattern. Recommended:

```python
run_sparse_coding_evaluation(config, output_dir) -> dict
run_sift_fisher_vectors_evaluation(config, output_dir) -> dict
run_sift_fisher_vectors_ilsvrc2012_evaluation(config, output_dir) -> dict
run_prior_fall2009_evaluation(config, output_dir) -> dict
```

Keep `run_baseline` only as a backward-compatible wrapper.

---

## 3. Model output and evaluator compatibility conflicts

### 3.1 Models return dictionaries, but predictors expect logits tensors

**Conflict**

The model contract is:

```python
forward(x) -> {
    "logits": Tensor,
    "features": Tensor,
}
```

But `PatchPredictor` states that the model may expose:

```python
forward(input) -> logits
```

and directly treats the model output as a logits tensor.

**Impact**

`torch.cat`, softmax, shape checks, and metric calculations will fail when passed the model dictionary.

**Resolution**

Add one model-output adapter in the evaluation layer:

```python
def extract_logits(output: Tensor | Mapping[str, Tensor]) -> Tensor:
    if isinstance(output, Tensor):
        return output
    return output["logits"]
```

Use it in:

- `PatchPredictor.predict_logits`
- `Evaluator`
- `EnsembleEvaluator`
- feature extraction adapters

Do not scatter ad hoc `isinstance` checks across modules.

---

### 3.2 Feature extractor expects `forward_features`, but the model exposes `extract_features`

**Conflict**

`evaluation/features.py` requires:

```python
model.forward_features(...)
```

`AlexNetCNN` exposes:

```python
model.extract_features(...)
```

**Resolution**

Either:

- rename the model method to `forward_features`, or
- make `FeatureExtractor` support both methods.

Recommended canonical API:

```python
model.forward_features(x) -> Tensor
```

with `extract_features` retained as an alias if desired.

---

### 3.3 CIFAR baseline models return logits tensors while all other models return dictionaries

**Conflict**

`StandardTanhCNN.forward()` and `LogisticSigmoidCNN.forward()` return a tensor, while `AlexNetCNN.forward()` returns a dictionary.

The trainer and evaluator assume the dictionary form.

**Resolution**

Standardize all model outputs on:

```python
{"logits": ..., "features": ...}
```

For CIFAR models, `features` may be the final hidden activation, or the value may be `None` if the architecture does not expose one. The trainer and evaluator should use the output adapter regardless.

---

## 4. Evaluation preprocessing and ten-patch shape conflict

### 4.1 Evaluation loaders and patch predictors require incompatible image shapes

**Conflict**

The evaluation data contract says:

> A processed sample image has tensor shape `[3, 224, 224]`.

But ten-patch extraction requires the centered `256×256` image so it can produce:

- four corner crops,
- one center crop,
- and their reflections.

`PatchPredictor._patch_views()` accepts `[B,3,224,224]` and then tries to crop a 256×256 source from a 224×224 tensor. The required `32`-pixel crop offsets are impossible.

This conflicts with `data.factory.critical ordering for evaluation`, which explicitly requires extraction from the centered 256×256 image.

**Resolution**

Choose one canonical evaluation pipeline:

1. Resize shorter side to 256.
2. Center crop to 256×256.
3. Subtract channel mean.
4. Return `[3,256,256]` from the evaluation dataset.
5. `PatchPredictor` extracts the five 224×224 crops and five reflections.
6. Return `[B,10,3,224,224]`.

Accordingly:

- `DatasetFactory.eval_transform()` must return a 256×256 tensor.
- `DatasetFactory.test_patch_transform()` is redundant if `PatchPredictor` performs extraction.
- `PatchPredictor` should accept `[B,3,256,256]`.

Alternative: move all ten-patch extraction into the dataset and let the predictor accept `[B,10,3,224,224]`. This is less suitable because the predictor supports multiple patch modes. The centered-256 loader is therefore the preferred design.

---

### 4.2 Patch extraction functions use inconsistent tensor and array representations

**Conflict**

- `FivePatchExtractor.extract()` returns a tensor `[10,3,224,224]`.
- `extract_five_patches()` returns a list of NumPy arrays.
- `extract_ten_patches()` returns a tensor.
- `PatchPredictor` operates on batched tensors.

**Resolution**

Use separate clearly named layers:

- NumPy preprocessing helpers: `extract_five_patches(...) -> list[np.ndarray]`
- tensor inference helper: `extract_ten_patch_views(images: Tensor) -> Tensor`

Do not attempt to make the NumPy and tensor helpers interchangeable.

---

## 5. Metric computation conflict

### 5.1 Evaluator passes averaged probabilities into a logits-oriented accumulator

**Conflict**

`Evaluator.evaluate()` says to update `StreamingClassificationMetrics` using final averaged probabilities.

But `StreamingClassificationMetrics.update()` accepts “logits” and computes softmax internally. Feeding averaged probabilities into it would apply a second softmax and produce incorrect NLL.

**Resolution**

Extend the accumulator with an explicit probability mode:

```python
update(
    logits=None,
    labels=...,
    probabilities=None,
    loss=None,
)
```

Reject simultaneous `logits` and `probabilities`.

Alternatively, add:

```python
update_probabilities(probabilities, labels, loss=None)
```

This is the safer API.

---

### 5.2 Evaluation loss semantics differ between prediction and evaluator

**Conflict**

`PatchPredictor.predict_batch()` defines NLL from the final averaged probability vector.

That is correct for the paper protocol, but the model-level mean cross-entropy loss is a different quantity and must not be mixed with it.

**Resolution**

Name metrics explicitly:

- `mean_probability_nll`: \(-\log \bar p_y\)
- `mean_model_cross_entropy`: average over views of per-view cross-entropy, if retained

The canonical `multinomial_nll` metric should be `mean_probability_nll` for evaluation.

---

## 6. Configuration schema and key-name conflicts

### 6.1 The loader supports `base`/`extends`, but YAML uses `base_config`

**Conflict**

`ConfigLoader.resolve_inheritance()` supports:

```yaml
base: ...
extends: ...
```

The reproduction and ablation configurations use:

```yaml
base_config: "configs/paper.yaml"
```

**Resolution**

Either:

- support `base_config` as an alias for `base`, or
- change the YAML files to use `base`.

Recommended: support both, while documenting `base_config` as the repository-wide manifest alias.

---

### 6.2 Experiment lookup format is not defined

**Conflict**

`main.py` expects `--exp` to select an experiment. The YAML files use two different structures:

- `experiment_catalog`
- `experiments`
- top-level `experiment`

`utils/config.py` does not define how these are selected.

**Resolution**

Define one canonical resolver:

1. If `experiment_catalog[name]` exists, use it.
2. Else if `experiments[name]` exists, use it.
3. Else if top-level `experiment.name == name`, use the top-level experiment.
4. Otherwise raise `ConfigError`.

Merge the selected experiment over the base configuration and materialize variant overrides.

---

### 6.3 Configuration key names vary across modules

**Conflict**

Examples:

| Concept | YAML names used |
|---|---|
| LRN | `local_response_normalization`, `response_normalization` |
| Dropout probability | `dropout.probability`, `dropout.p` |
| Pooling size | `pooling.window`, `pooling.window_size` |
| Horizontal reflection | `augmentation.train.horizontal_reflection`, `augmentation.horizontal_flip` |
| Crop | `augmentation.train.random_crop`, `augmentation.random_crop` |
| PCA | `augmentation.train.pca_color`, `augmentation.pca` |
| Classes | `experiment.num_classes`, `data.num_classes`, `model.num_classes` |
| Batch size | `optimizer.batch_size`, `data.batch_size` |

The factories and wrappers directly access different variants of these keys.

**Resolution**

Choose one canonical schema and use it everywhere:

```yaml
model:
  num_classes: 1000
  activation:
    name: relu
  local_response_normalization:
    enabled: true
  pooling:
    window: 3
    stride: 2
  dropout:
    probability: 0.5

augmentation:
  train:
    random_crop:
      enabled: true
    horizontal_reflection:
      enabled: true
      probability: 0.5
    pca_color:
      enabled: true
```

Then implement one normalization function that converts legacy aliases to this schema, if backward compatibility is needed. Do not let individual modules invent aliases.

---

### 6.4 Batch size has multiple possible homes

**Conflict**

The paper config places `batch_size` under `optimizer`, while the data factory expects loader `batch_size` from the data/runtime section.

**Resolution**

Treat optimizer batch size as canonical for training and map it into the loader during config resolution:

```yaml
data_loader:
  batch_size: 128
```

or define a documented rule that `optimizer.batch_size` is copied into the runtime loader configuration during resolution.

Do not let the data factory independently default a batch size.

---

### 6.5 Principal model variant conflicts with distributed configuration

**Conflict**

`configs/paper.yaml` has:

```yaml
experiment:
  model_variant: standard

distributed:
  enabled: true
  num_processes: 2
```

But `model.factory` defines:

- `standard` → ordinary full-width `AlexNetCNN`
- `two_gpu` → restricted two-GPU partition

A standard model wrapped in DDP is not the restricted cross-GPU architecture described in the paper.

**Resolution**

Set the principal paper experiment to:

```yaml
model_variant: two_gpu
```

and reserve `standard` for the single-process logical/reference implementation used in tests and non-distributed reproduction.

If the intent is for `standard` to imply the restricted partition, rename it explicitly, such as `paper_two_gpu`, and remove that ambiguity.

---

### 6.6 The loader cannot use the canonical `paper.yaml` without an experiment selection mechanism

**Conflict**

`paper.yaml` has a top-level `experiment`, but `main.py` requires `--exp`. Running:

```bash
python main.py --config configs/paper.yaml --exp paper
```

has no defined lookup path.

**Resolution**

Support the top-level experiment as a named experiment:

```yaml
experiment:
  name: paper
```

The resolver should recognize `name` from the top-level `experiment` section.

---

## 7. Experiment operation type conflicts

### 7.1 `main.py` and the manifest use disjoint operation enums

**Conflict**

`main.py` supports:

- `train`
- `evaluate`
- `ensemble`
- `ablation`
- `figure`
- `table`

The manifest uses:

- `train_and_evaluate`
- `train_compare`
- `evaluate`
- `ablation`
- `pretrain`
- `fine_tune`
- `ensemble_evaluation`
- `baseline`
- `figure`
- `table`
- `aggregate_audit`

**Resolution**

Define a canonical operation enum and explicit adapters. For example:

```text
train
train_and_evaluate
train_compare
evaluate
ensemble
ablation
pretrain
fine_tune
baseline
figure
table
aggregate_audit
```

`run_experiment()` must either support all of these or the manifest must map them to the six existing operations.

Recommended mapping:

- `train_and_evaluate` → train, then evaluate
- `train_compare` → special multi-variant training
- `ensemble_evaluation` → ensemble
- `pretrain` / `fine_tune` → delegated to `training.pretrain_finetune`
- `baseline` → delegated to baseline entry point
- `aggregate_audit` → delegated to `training.run_experiments`

---

### 7.2 `main.py` imports figure functions that are not specified

**Conflict**

`main.py` imports:

```python
generate_figure1
generate_figure2
generate_figure3
generate_figure4
```

The figure modules specify `run_figure1`, `run_figure2`, etc., but not `generate_figure*`.

**Resolution**

Choose a shared signature and use it consistently:

```python
def generate_figure1(
    config: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
```

The CLI wrappers can remain:

```python
def run_figure1(args: argparse.Namespace) -> dict[str, Any]:
```

`main.run_figure()` should call the `generate_figure*` functions.

---

### 7.3 Table dispatcher signatures do not match table APIs

**Conflict**

`main.py` expects:

```python
generate_table1(config, output_dir)
```

The table module defines:

```python
generate_table1(config_path, args)
```

**Resolution**

Standardize table generation on:

```python
def generate_table1(
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    force: bool = False,
    skip_evaluation: bool = False,
) -> dict[str, Any]:
```

The CLI `main()` can construct an `argparse.Namespace` and call this function, or the table module can expose both a programmatic API and a CLI adapter with distinct names.

---

## 8. Reproduction manifest inconsistencies

### 8.1 The five-model ensemble references nonexistent experiment IDs

**Conflict**

`ilsvrc2012_ensemble5` declares members:

```yaml
member_experiments:
  - ilsvrc2012_seed_0
  - ilsvrc2012_seed_1
  - ilsvrc2012_seed_2
  - ilsvrc2012_seed_3
  - ilsvrc2012_seed_4
```

None of these IDs exists in `experiment_catalog`.

**Impact**

The ensemble cannot resolve member checkpoints, seeds, or dependency artifacts.

**Resolution**

Add five explicit catalog entries:

```yaml
ilsvrc2012_seed_0:
  type: train_and_evaluate
  seed: 0
  output_dir: results/ilsvrc2012/seed_0
  ...
```

Repeat for seeds 1–4, then set:

```yaml
ilsvrc2012_ensemble5:
  dependencies:
    - ilsvrc2012_seed_0
    - ilsvrc2012_seed_1
    - ilsvrc2012_seed_2
    - ilsvrc2012_seed_3
    - ilsvrc2012_seed_4
```

The existing `ilsvrc2012_single` may remain a separate one-model diagnostic, but it must not be silently counted as one of the five unless its seed and checkpoint provenance match seed 0.

---

### 8.2 The seven-model ensemble does not explicitly identify all members

**Conflict**

`ilsvrc2012_ensemble7` only specifies counts:

```yaml
standard_members: 5
pretrained_members: 2
```

It does not list member experiment IDs or checkpoint paths.

**Resolution**

Use explicit member IDs:

```yaml
member_experiments:
  - ilsvrc2012_seed_0
  - ilsvrc2012_seed_1
  - ilsvrc2012_seed_2
  - ilsvrc2012_seed_3
  - ilsvrc2012_seed_4
  - ilsvrc2012_pretrained_seed_0
  - ilsvrc2012_pretrained_seed_1
```

Validate the count as five standard and two pretrained members.

---

### 8.3 Dependency ordering is inconsistent with the “earlier experiment ID” rule

**Conflict**

The manifest requires every dependency to refer to an earlier experiment ID, but several entries depend on later definitions or on dataset IDs handled differently from experiment IDs.

Blocked downstream entries also depend on experiments that are themselves marked blocked.

**Resolution**

Split the catalog into:

1. `dataset_catalog`
2. `experiment_catalog`

Then validate dependencies only against earlier `experiment_catalog` entries. Blocked experiments may be selected in dry-run mode but must prevent execution of downstream required artifacts.

---

### 8.4 The manifest’s failure policy conflicts with `reproduce.sh`

**Conflict**

`configs/reproduce.yaml` says:

```yaml
stop_on_first_failure: false
```

`reproduce.sh` requires strict `set -euo pipefail` and says to stop on a required stage failure.

**Resolution**

Choose one policy. Recommended:

- `stop_on_first_failure: true` for the shell reproduction path.
- A separate runner mode may continue only for explicitly optional experiments.

If `false` is retained, `reproduce.sh` must not use unconditional `set -e` for experiment stages and must still fail the final audit. This is more complex and less safe.

---

### 8.5 Dataset preparation is hard-coded instead of manifest-driven

**Conflict**

`reproduce.sh.prepare_data()` hard-codes ILSVRC-2010 statistics, while the manifest contains separate mean/PCA requirements for ILSVRC-2012, Fall 2011, and Fall 2009.

**Resolution**

Add a Python preparation entry point, for example:

```bash
python training/run_experiments.py \
  --config configs/reproduce.yaml \
  --stage data_preparation
```

The Python runner can read YAML and execute the correct preparation commands. The shell script should not parse YAML manually or hard-code dataset-specific commands.

---

### 8.6 The manifest uses two different Fall 2009 statistic paths

**Conflict**

The Fall 2009 dataset entry declares:

```yaml
mean: results/data_stats/fall2009_mean_pca.npz
pca: results/data_stats/fall2009_mean_pca.npz
```

while the paper configuration points mean/PCA files to dataset-specific metadata locations.

**Resolution**

Use separate artifacts:

```yaml
mean: data/imagenet_fall2009/meta/train_rgb_mean.npz
pca: data/imagenet_fall2009/meta/rgb_pca.npz
```

or explicitly document a combined artifact and ensure the loader supports it. Separate files are safer and consistent with the other datasets.

---

### 8.7 Checkpoint paths conflict with `utils.paths`

**Conflict**

YAML uses flat paths such as:

```text
results/ilsvrc2010/main/checkpoint_best.pt
```

`utils.paths.checkpoint_path()` uses:

```text
<output_root>/<run_name>/checkpoints/checkpoint_latest.pt
```

**Resolution**

Choose one source of truth. Recommended:

- Manifest paths are authoritative for named artifacts.
- `utils.paths` provides generic defaults only.
- The checkpoint manager accepts the explicit destination path and does not impose a second layout.

Alternatively, update all manifest paths to the `checkpoints/` subdirectory convention.

---

## 9. Training and checkpoint conflicts

### 9.1 `Trainer` construction is underspecified and likely mismatched

**Conflict**

`main.run_training()` says to construct a `Trainer` “using the resolved model, loaders, optimizer, scheduler, checkpoint, and logging settings.”

But the specified `Trainer.__init__()` accepts no checkpoint manager or logging configuration, only an optional logger.

**Resolution**

Choose one ownership model:

- `Trainer` owns checkpointing and constructs optimizer/scheduler internally from config, or
- `main` constructs optimizer/scheduler and passes them, while `Trainer` creates a `CheckpointManager` from `config` and `output_dir`.

The second option fits the current signature better. Add explicit construction code in `main.run_training()`:

```python
optimizer = build_optimizer(model, config)
scheduler = ValidationPlateauScheduler(optimizer, config)
trainer = Trainer(..., optimizer=optimizer, scheduler=scheduler, ...)
```

---

### 9.2 Checkpoint manager creates a private checkpoint directory that may conflict with manifest paths

**Conflict**

`CheckpointManager.__init__()` “resolves and creates the checkpoint directory,” but does not accept an explicit checkpoint directory. Its paths may therefore differ from the manifest’s flat checkpoint paths.

**Resolution**

Add an explicit optional directory:

```python
CheckpointManager(
    output_dir,
    config=None,
    save_optimizer=True,
    checkpoint_dir=None,
)
```

When the resolved config contains explicit checkpoint paths, use those paths for `best` and `final`. Otherwise use `ProjectPaths.checkpoint_dir()`.

---

### 9.3 Resume CLI semantics conflict

**Conflict**

- `main.py` defines `--resume` as a boolean.
- `utils.config.parse_cli()` defines `--resume PATH` as a checkpoint override.

**Resolution**

Use:

```text
--resume [PATH]
```

with `nargs="?"`, `const=True`, or separate flags:

- `--resume` resumes the configured latest checkpoint.
- `--checkpoint PATH` explicitly evaluates or loads a checkpoint.

Do not use `--resume` simultaneously for two different meanings.

---

### 9.4 Checkpoint loading may fail on NumPy RNG state with newer PyTorch defaults

**Conflict**

Checkpoints contain Python and NumPy RNG state, but `torch.load()` may default to restricted loading in newer PyTorch versions.

**Resolution**

Use an explicit safe policy:

```python
torch.load(path, map_location=map_location, weights_only=False)
```

Only after verifying that checkpoint files are trusted local artifacts. Record the checkpoint format version.

---

## 10. Dropout contract conflict

### 10.1 Validation permits probability 1, while configuration rejects it

**Conflict**

`PaperDropout` permits:

```python
0.0 <= p <= 1.0
```

`utils.config.validate()` requires dropout probability to be in `[0,1)`.

**Resolution**

Align the contracts. Recommended:

- Permit `0 <= p <= 1`.
- At `p == 1`, training output is zero and inference remains scaled by 0.5 under the fixed paper convention.
- Or reject `p == 1` in both places.

Because the paper-specific inference scaling is fixed at 0.5, retaining `p <= 1` in the model and changing config validation to `<= 1` is the minimal resolution.

---

## 11. Dependency and circularity conflicts

### 11.1 `training/run_experiments.py` importing `main.py` creates an undesirable cycle

**Conflict**

`training/run_experiments.py` is instructed to import `main.py`, while `main.py` imports `training.trainer`. This creates a semantic cycle through the training package and makes runner behavior dependent on import order.

**Resolution**

`training/run_experiments.py` should not import `main.py`. It should invoke it as a subprocess:

```python
[sys.executable, "main.py", "--config", ..., "--exp", ...]
```

This is explicitly allowed by the runner specification and avoids import cycles.

---

### 11.2 Data-to-evaluation dependency is inverted

**Conflict**

`data/ilsvrc.py` is instructed to write official-format predictions through `evaluation/competition_submission.py`. Meanwhile `evaluation/competition_submission.py` imports `evaluation.metrics`, and evaluation modules import `data.factory`.

**Resolution**

Move the actual formatting logic into `evaluation/competition_submission.py`, but have `data.ilsvrc` depend only on a lower-level submission writer with no evaluation/data dependency.

Alternatively, remove `write_competition_predictions()` from the data layer and expose it only from the evaluation module. Data should construct ordered metadata, not write competition results.

---

### 11.3 `evaluation.competition_submission` imports metrics unnecessarily

**Conflict**

`evaluation/competition_submission.py` imports `evaluation.metrics`, although it does not need metric computation.

**Resolution**

Remove that dependency. Submission formatting should not import the classifier metric layer.

---

### 11.4 `training.run_experiments` is described as importing YAML and Python config modules directly

**Conflict**

The architecture describes `configs/reproduce.yaml` as a dependency of `training/run_experiments.py`, which is appropriate as a data file. But the module specification also implies importing configuration definitions from YAML as Python modules.

**Resolution**

Load YAML only through `utils.config`. Do not import YAML files as Python modules.

---

## 12. Figure and table path inconsistencies

### 12.1 Figure output directories conflict with canonical paths

**Conflict**

`utils.paths.figure_dir()` returns:

```text
<output_root>/figures
```

The manifest expects:

```text
results/fig1.png
results/fig2.png
...
```

**Resolution**

Decide whether figures live directly under `results/` or under `results/figures/`. The manifest and `utils.paths` must match.

Recommended: use `results/figures/fig1.png` and update the manifest, or retain flat paths and change `figure_dir()` to return the output root.

---

### 12.2 `main.run_figure()` passes a directory, while generators expect an image path

**Conflict**

`main.run_figure()` calls:

```python
generate_figure1(config, output_dir)
```

`Figure1Generator` expects a specific `output_path`.

**Resolution**

Either:

- `generate_figure*` accepts `output_dir` and resolves artifact names from config, or
- `main.run_figure()` resolves the exact image path before calling the generator.

The first option is simpler for a multi-artifact figure such as Figure 4.

---

### 12.3 Figure 1’s PDF behavior is inconsistent

**Conflict**

`Figure1Generator.run()` says to save PNG and PDF “when the output path has a suffix,” while the CLI can request only one output path. Other figures explicitly create both formats.

**Resolution**

Always derive both paths from the configured PNG output path:

```text
foo.png -> foo.pdf
```

Unless the manifest explicitly marks one format optional.

---

## 13. Dataset and class-mapping conflicts

### 13.1 Class mapping direction is inconsistent

**Conflict**

- `data.base` and `data.imagenet` treat class mapping as `class_name -> contiguous_index`.
- `evaluation.competition_submission.load_class_mapping()` returns `index -> class_name`.

**Resolution**

Keep separate canonical types:

- Dataset class index: `class_name/WNID -> index`
- Submission class index: `index -> class_name/WNID`

Provide explicit conversion functions rather than passing one mapping under both meanings.

---

### 13.2 ILSVRC split naming is inconsistent

**Conflict**

- `paper.yaml` uses `validation`.
- Dataset classes use `val`.
- Factory normalizes both.
- Manifests and tables use `test`.
- Competition submission code is elsewhere named `competition_submission`.

**Resolution**

Define canonical internal split names:

```text
train
validation
test
```

Allow `val` only as an input alias. Dataset implementations may expose `val` directories, but resolved configs and result metadata should consistently use `validation`.

---

### 13.3 The ILSVRC-2010 labeled/unlabeled test contract is ambiguous

**Conflict**

`paper.yaml` says ILSVRC-2010 test labels are available, while `data.ilsvrc.py` says the test split may use unlabeled behavior when labels are unavailable.

**Resolution**

Make label availability an explicit resolved field:

```yaml
labels_available:
  test: true
```

The loader must choose labeled or unlabeled behavior from that field, not infer it from directory layout.

---

## 14. Baseline configuration incompleteness

### 14.1 Baseline entry points require many settings absent from the manifests

**Conflict**

The sparse-coding, Fisher-vector, and prior Fall 2009 baselines require explicit feature, dictionary, GMM, classifier, and calibration settings. The reproduction manifest does not define them.

**Resolution**

Add dedicated baseline configuration sections and mark them:

```yaml
status: historical_approximation
provenance: reconstructed
```

If the required settings are unavailable, mark the experiment blocked rather than allowing the baseline to invent defaults.

---

### 14.2 Baseline validation use conflicts with “training split only”

**Conflict**

Sparse-coding and Fisher-vector members fit on the training split but select checkpoints using validation data. The shared baseline rule says fitting must use only the applicable training split.

**Resolution**

Clarify that:

- Model fitting uses training data only.
- Validation may be used solely for checkpoint/hyperparameter selection when explicitly configured.
- Test labels are never accessed during fitting or selection.

If validation selection is disallowed, use a configured training-subset holdout and record it.

---

## 15. Missing interface details that must be standardized

Before implementation, add the following canonical contracts:

### Model output

```python
ModelOutput = {
    "logits": Tensor,    # [B, C]
    "features": Tensor,  # [B, D], optional for small baselines
}
```

### Metrics dictionary

Use one schema everywhere:

```python
{
    "dataset": str,
    "split": str,
    "num_examples": int,
    "num_classes": int,
    "top1_accuracy": float | None,
    "top1_error": float | None,
    "top5_accuracy": float | None,
    "top5_error": float | None,
    "mean_loss": float | None,
    "prediction_protocol": str,
    "class_mapping_hash": str,
    "checkpoint": str | None,
}
```

### Ensemble member

```python
EnsembleMember(
    checkpoint_path,
    name,
    variant,
    seed,
    pretrained,
    class_mapping_hash,
)
```

### Experiment descriptor

```python
{
    "name": str,
    "operation": str,
    "dependencies": list[str],
    "config_path": str,
    "overrides": dict,
    "output_dir": Path,
    "seeds": list[int],
    "member_experiments": list[str],
}
```

### Checkpoint metadata

Require:

```python
{
    "format_version": int,
    "dataset": str,
    "split": str,
    "class_count": int,
    "class_mapping_hash": str,
    "model_variant": str,
    "architecture": dict,
    "seed": int,
}
```

---

# Recommended implementation order

1. **Freeze the canonical model API**
   - Resolve the eight-versus-nine-layer conflict.
   - Standardize model output dictionaries.
2. **Freeze the configuration schema**
   - Support `base_config`.
   - Define experiment resolution.
   - Normalize model/data/augmentation key names.
3. **Implement missing public utilities**
   - `resolve_config`
   - `build_dataloader`
   - missing logging/path helpers
   - explicit output adapter
4. **Resolve the evaluation tensor shape**
   - Evaluation loader returns centered 256×256 images.
   - Predictor extracts ten 224×224 views.
5. **Fix experiment IDs and operation types**
   - Add five standard ensemble member experiments.
   - Add two pretrained member experiments.
   - Add canonical operation adapters.
6. **Fix orchestration APIs**
   - Use `generate_figure*` with one shared signature.
   - Use programmatic `generate_table*` APIs.
   - Invoke `main.py` from the experiment runner as a subprocess.
7. **Unify checkpoint and artifact paths**
   - Choose manifest paths or `utils.paths` as the source of truth.
8. **Add contract tests**
   - model output shape and layer count
   - evaluator input shape
   - manifest dependency validation
   - ensemble member resolution
   - checkpoint compatibility
   - config deep-merge and alias normalization

After these resolutions, the module interfaces are sufficiently consistent for implementation.