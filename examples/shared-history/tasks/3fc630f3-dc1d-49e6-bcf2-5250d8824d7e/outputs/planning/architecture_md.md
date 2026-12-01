# Architecture

**Entry point:** `main.py`

**Modules:** model, training, data, evaluation, figures, tables, baselines, utils, configs

## Files

### `main.py` (orchestrator)
**Purpose:** Command-line entry point that loads YAML configuration, prepares datasets and models, and runs selected training, evaluation, ablation, figure, and table stages.
**Dependencies:** `utils/config.py`, `utils/seed.py`, `utils/logging.py`, `data/factory.py`, `model/factory.py`, `training/trainer.py`, `evaluation/evaluator.py`, `evaluation/ensembles.py`, `figures/figure1.py`, `figures/figure2.py`, `figures/figure3.py`, `figures/figure4.py`, `tables/table1.py`, `tables/table2.py`, `tables/fall2009_table.py`

### `reproduce.sh` (orchestrator)
**Purpose:** Runs the complete configurable reproduction pipeline, including dataset preparation, training, evaluation, all ablations, figures, and tables, while writing all stdout and stderr to reproduce.log.
**Dependencies:** `main.py`, `configs/paper.yaml`, `configs/reproduce.yaml`

### `configs/paper.yaml`
**Purpose:** Canonical paper configuration containing the AlexNet architecture, optimizer, augmentation, preprocessing, dataset, and training defaults.
**Dependencies:** `utils/config.py`

### `configs/reproduce.yaml`
**Purpose:** End-to-end reproduction manifest listing all datasets, standard experiments, ensembles, pretraining/fine-tuning experiments, ablations, evaluation runs, figures, and tables.
**Dependencies:** `utils/config.py`

### `configs/ablation.yaml`
**Purpose:** Configuration matrix for every architecture, augmentation, normalization, pooling, dropout, depth, activation, GPU-placement, and ensemble ablation.
**Dependencies:** `utils/config.py`

### `configs/cifar10.yaml`
**Purpose:** Configuration for Figure 1 and the local-response-normalization CIFAR-10 experiment.
**Dependencies:** `utils/config.py`

### `utils/config.py`
**Purpose:** Loads YAML and command-line configuration, validates model and experiment options, supports inheritance, and materializes ablation overrides.
**Dependencies:** `utils/paths.py`

### `utils/seed.py`
**Purpose:** Seeds Python, NumPy, and PyTorch workers and controls deterministic behavior where supported.

### `utils/logging.py`
**Purpose:** Provides console and file logging, metric CSV/JSON emission, run metadata capture, and reproducible log formatting.
**Dependencies:** `utils/config.py`

### `utils/paths.py`
**Purpose:** Defines canonical locations for raw data, processed data, checkpoints, metrics, predictions, features, figures, and tables.

### `utils/checkpoint.py`
**Purpose:** Saves and restores model weights, optimizer momentum state, learning-rate state, epoch state, and best validation checkpoints.
**Dependencies:** `utils/config.py`

### `utils/distributed.py`
**Purpose:** Initializes the two-process distributed environment and exposes rank, local device, and synchronization helpers.

### `data/base.py`
**Purpose:** Defines common dataset interfaces, sample structures, deterministic split handling, and train/validation/test behavior.

### `data/download.py`
**Purpose:** Provides explicit download and extraction support for CIFAR-10 and the documented ImageNet/ILSVRC release artifacts without silently inventing unavailable credentials or URLs.
**Dependencies:** `utils/paths.py`

### `data/imagenet.py`
**Purpose:** Loads ILSVRC-2010, ILSVRC-2012, ImageNet Fall 2011, and ImageNet Fall 2009 directory-structured datasets with class-index mappings and 50/50 split support.
**Dependencies:** `data/base.py`, `data/preprocess.py`, `data/augmentation.py`, `data/pca.py`
**Implements:** Algorithm A: image preprocessing and center cropping, Algorithm D: random-crop and reflection augmentation, Algorithm E: PCA color/intensity augmentation

### `data/ilsvrc.py`
**Purpose:** Provides ILSVRC-2010 and ILSVRC-2012 split-specific loaders, label handling, and optional competition prediction-file generation.
**Dependencies:** `data/imagenet.py`

### `data/fall2009.py`
**Purpose:** Implements deterministic half-training/half-testing splits for the 10,184-class ImageNet Fall 2009 dataset.
**Dependencies:** `data/imagenet.py`

### `data/fall2011.py`
**Purpose:** Provides the full 22,000-class ImageNet Fall 2011 pretraining loader and checkpoint-compatible fine-tuning dataset views.
**Dependencies:** `data/imagenet.py`

### `data/cifar10.py`
**Purpose:** Downloads and loads CIFAR-10 using the standard 50,000/10,000 split for the ReLU-versus-tanh and response-normalization experiments.
**Dependencies:** `data/base.py`, `data/download.py`, `data/augmentation.py`

### `data/preprocess.py`
**Purpose:** Implements shorter-side-256 resizing, central 256-by-256 cropping, RGB mean subtraction, and deterministic five-patch test extraction.
**Dependencies:** `numpy`, `Pillow`
**Implements:** Algorithm A: image preprocessing and center cropping, Algorithm G step 1: five-patch test extraction, RGB pixel-vector definition

### `data/augmentation.py`
**Purpose:** Implements online random crop, optional horizontal reflection, and per-image PCA RGB perturbation with worker-level randomness.
**Dependencies:** `numpy`, `Pillow`, `torch`
**Implements:** Algorithm D: random-crop and reflection augmentation, Algorithm E: PCA color/intensity augmentation, PCA-based color/intensity augmentation equation

### `data/pca.py`
**Purpose:** Computes and caches the training-set RGB covariance matrix, eigenvectors, eigenvalues, and per-channel means.
**Dependencies:** `numpy`
**Implements:** PCA-based color/intensity augmentation equation

### `data/mean.py`
**Purpose:** Computes and caches per-channel training-set pixel means from the configured training split.
**Dependencies:** `numpy`, `Pillow`

### `data/factory.py`
**Purpose:** Maps dataset, split, augmentation, class-count, and pretraining configurations to concrete dataset and dataloader instances.
**Dependencies:** `data/ilsvrc.py`, `data/fall2009.py`, `data/fall2011.py`, `data/cifar10.py`, `utils/config.py`

### `model/activations.py`
**Purpose:** Defines ReLU, tanh, and logistic-sigmoid neuron nonlinearities as selectable model options.
**Dependencies:** `torch`
**Implements:** ReLU equation f(x)=max(0,x), tanh equation f(x)=tanh(x), logistic-sigmoid equation f(x)=1/(1+e^-x)

### `model/lrn.py`
**Purpose:** Implements fixed-channel-order local response normalization after Conv1 and Conv2 ReLUs.
**Dependencies:** `torch`
**Implements:** Local response normalization equation, Algorithm B step 2: response-normalization placement

### `model/pooling.py`
**Purpose:** Implements configurable overlapping and non-overlapping square max pooling with independent window size and stride.
**Dependencies:** `torch`
**Implements:** Overlapping-pooling geometry equations, Pooling ablation

### `model/dropout.py`
**Purpose:** Implements Bernoulli dropout masks during training and deterministic 0.5 scaling during inference.
**Dependencies:** `torch`
**Implements:** Dropout training and inference equations, Algorithm F: dropout procedure

### `model/cnn.py`
**Purpose:** Implements the five-convolution, three-fully-connected AlexNet-style network, optional sixth convolution, configurable padding/stride compatibility, and exposed last-hidden 4096-dimensional features.
**Dependencies:** `model/activations.py`, `model/lrn.py`, `model/pooling.py`, `model/dropout.py`, `utils/config.py`
**Implements:** Algorithm B: CNN training procedure, model construction, Algorithm C: ReLU initialization procedure, Eight-layer architecture, Dropout placement, Convolution-depth ablation

### `model/two_gpu.py`
**Purpose:** Implements the restricted two-GPU partition: Conv1 halves, same-GPU Conv2, cross-GPU Conv3, same-GPU Conv4 and Conv5, and globally connected fully connected layers.
**Dependencies:** `model/cnn.py`, `utils/distributed.py`
**Implements:** Two-GPU split with restricted cross-GPU connectivity, Algorithm B step 2: model partitioning

### `model/single_gpu.py`
**Purpose:** Implements the comparison CNN with approximately half the convolutional kernels and no two-GPU cross-device partition.
**Dependencies:** `model/cnn.py`
**Implements:** Single-GPU CNN ablation

### `model/factory.py`
**Purpose:** Builds standard, single-GPU, two-GPU, depth-ablated, activation-ablated, and sixth-convolution models from configuration.
**Dependencies:** `model/cnn.py`, `model/two_gpu.py`, `model/single_gpu.py`, `utils/config.py`

### `training/objective.py`
**Purpose:** Computes the mean multinomial logistic-regression negative log-likelihood objective and reports mean classification loss.
**Dependencies:** `torch`
**Implements:** Multinomial logistic-regression objective equation, Algorithm B step 7: average-gradient loss

### `training/optimizer.py`
**Purpose:** Implements SGD with momentum and explicit L2 weight decay in the paper's update convention and optionally maintains per-parameter velocity buffers.
**Dependencies:** `torch`
**Implements:** Momentum SGD with weight decay equations

### `training/scheduler.py`
**Purpose:** Tracks validation error and divides the common learning rate by ten when improvement stops, with patience and epoch-based control.
**Dependencies:** `utils/config.py`
**Implements:** Algorithm B step 10: divide learning rate by ten, Learning-rate schedule

### `training/trainer.py`
**Purpose:** Implements training and validation loops, batch-128 SGD updates, distributed synchronization, checkpointing, metric logging, and learning-rate adjustments.
**Dependencies:** `model/factory.py`, `training/objective.py`, `training/optimizer.py`, `training/scheduler.py`, `utils/checkpoint.py`, `utils/logging.py`
**Implements:** Algorithm B: CNN training procedure, Algorithm D: random-crop and reflection augmentation, Algorithm E: PCA color/intensity augmentation, Algorithm F: dropout procedure

### `training/pretrain_finetune.py`
**Purpose:** Runs 22,000-class ImageNet Fall 2011 pretraining with a sixth convolution and then fine-tunes a compatible model on ILSVRC-2012.
**Dependencies:** `training/trainer.py`, `model/factory.py`, `data/factory.py`, `utils/checkpoint.py`
**Implements:** Algorithm H: ImageNet pretraining and fine-tuning

### `training/run_experiments.py` (orchestrator)
**Purpose:** Experiment runner that materializes and executes all standard-model, ensemble, pretraining, fine-tuning, and ablation jobs described by the reproduction manifest.
**Dependencies:** `main.py`, `configs/reproduce.yaml`, `configs/ablation.yaml`

### `evaluation/metrics.py`
**Purpose:** Computes top-1 and top-5 correctness/error, softmax predictions, and per-class diagnostics.
**Dependencies:** `numpy`, `torch`
**Implements:** Classification and error definitions, Top-1 and top-5 error equations

### `evaluation/evaluator.py`
**Purpose:** Runs deterministic validation/test evaluation, caches softmax predictions, and reports top-1/top-5 metrics.
**Dependencies:** `data/factory.py`, `model/factory.py`, `evaluation/metrics.py`, `evaluation/prediction.py`

### `evaluation/prediction.py`
**Purpose:** Implements ten-patch spatial/reflection inference and averages the ten softmax vectors.
**Dependencies:** `torch`, `data/preprocess.py`
**Implements:** Algorithm G: single-network test-time patch prediction

### `evaluation/ensembles.py`
**Purpose:** Runs independently trained CNNs, averages their per-image softmax vectors, and evaluates one-, five-, pretrained-one-, and seven-model ensembles.
**Dependencies:** `evaluation/prediction.py`, `evaluation/metrics.py`
**Implements:** Algorithm G: prediction averaging across models, CNN ensemble ablation

### `evaluation/features.py`
**Purpose:** Extracts final 4096-dimensional hidden-layer activations and searches Euclidean nearest neighbors.
**Dependencies:** `torch`, `numpy`, `faiss-cpu`
**Implements:** Algorithm I: nearest-neighbor feature retrieval, Euclidean nearest-neighbor distance

### `evaluation/competition_submission.py`
**Purpose:** Formats ILSVRC prediction files for the 1,000-class competition evaluation protocol.
**Dependencies:** `evaluation/metrics.py`

### `figures/figure1.py` (orchestrator)
**Purpose:** Runs independently tuned ReLU and tanh CIFAR-10 training curves and renders training error versus iterations with the 25-percent reference line.
**Dependencies:** `data/cifar10.py`, `model/factory.py`, `training/trainer.py`, `utils/logging.py`

### `figures/figure2.py` (orchestrator)
**Purpose:** Generates the eight-layer CNN schematic with two-GPU assignments, cross-GPU boundaries, normalization, pooling, and neuron counts.
**Dependencies:** `model/cnn.py`, `model/two_gpu.py`

### `figures/figure3.py` (orchestrator)
**Purpose:** Renders the 96 learned Conv1 kernels in their fixed GPU order as 11-by-11 RGB images.
**Dependencies:** `utils/checkpoint.py`, `model/factory.py`

### `figures/figure4.py` (orchestrator)
**Purpose:** Generates qualitative top-5 classification panels and a five-query by six-nearest-neighbor retrieval panel.
**Dependencies:** `evaluation/prediction.py`, `evaluation/features.py`, `data/imagenet.py`

### `tables/table1.py` (orchestrator)
**Purpose:** Evaluates the CNN, sparse-coding baseline, and two-feature SIFT/Fisher-Vector baseline on ILSVRC-2010 and renders the comparison table.
**Dependencies:** `evaluation/evaluator.py`, `baselines/sparse_coding.py`, `baselines/sift_fisher_vectors.py`

### `tables/table2.py` (orchestrator)
**Purpose:** Evaluates one-CNN, five-CNN, pretrained one-CNN, and seven-model ensembles on ILSVRC-2012 validation and labeled test data and renders the table.
**Dependencies:** `evaluation/ensembles.py`, `baselines/sift_fisher_vectors_ilsvrc2012.py`

### `tables/fall2009_table.py` (orchestrator)
**Purpose:** Evaluates the sixth-convolution CNN and prior large-vocabulary baseline on the deterministic Fall 2009 split and renders the table.
**Dependencies:** `evaluation/evaluator.py`, `baselines/prior_fall2009.py`

### `baselines/sparse_coding.py`
**Purpose:** Implements a six-member sparse-coding ensemble with configurable feature backends, dictionary learning, sparse reconstruction, and averaged classifier scores.
**Dependencies:** `numpy`, `scipy`, `scikit-learn`
**Implements:** Sparse-coding baseline, Six-model sparse-coding prediction averaging

### `baselines/sift_fisher_vectors.py`
**Purpose:** Implements the ILSVRC-2010 two-feature SIFT plus Fisher-Vector baseline and averaging of its two classifier probability scores.
**Dependencies:** `numpy`, `scipy`, `scikit-learn`, `opencv-python`
**Implements:** SIFT plus Fisher Vectors two-feature baseline, Two-classifier prediction averaging

### `baselines/sift_fisher_vectors_ilsvrc2012.py`
**Purpose:** Implements the ILSVRC-2012 competition-style SIFT/Fisher-Vector baseline with several dense feature and classifier variants whose probabilities are averaged.
**Dependencies:** `numpy`, `scipy`, `scikit-learn`, `opencv-python`
**Implements:** SIFT plus Fisher Vectors ILSVRC-2012 competition baseline, Several-classifier prediction averaging

### `baselines/prior_fall2009.py`
**Purpose:** Implements the cited prior Fall 2009 method as a scalable supervised metric-learning classifier with configuration-file support for external reference implementations and a deterministic feature fallback.
**Dependencies:** `numpy`, `scikit-learn`
**Implements:** Prior ImageNet Fall 2009 method baseline

### `baselines/standard_tanh.py`
**Purpose:** Defines the four-layer CIFAR-10 CNN with tanh saturating activations and an independently configurable learning-rate search space.
**Dependencies:** `model/activations.py`
**Implements:** Standard tanh neural-network baseline, Tanh activation equation

### `baselines/logistic_sigmoid.py`
**Purpose:** Defines the logistic-sigmoid activation variant of the four-layer CIFAR-10 CNN for the conceptual saturating-neuron comparison.
**Dependencies:** `model/activations.py`
**Implements:** Logistic-sigmoid neural-network baseline, Logistic-sigmoid activation equation

### `baselines/single_gpu_cnn.py`
**Purpose:** Configuration wrapper for the half-width single-GPU CNN comparison used in the two-GPU connectivity ablation.
**Dependencies:** `model/single_gpu.py`
**Implements:** Single-GPU CNN baseline

### `baselines/no_response_normalization.py`
**Purpose:** Configuration wrapper that disables local response normalization while preserving the corresponding CNN architecture.
**Dependencies:** `model/cnn.py`
**Implements:** CNN without response normalization ablation

### `baselines/no_overlapping_pooling.py`
**Purpose:** Configuration wrapper that changes pooling from window 3/stride 2 to non-overlapping window 2/stride 2.
**Dependencies:** `model/pooling.py`
**Implements:** CNN without overlapping pooling ablation

### `baselines/no_crop_reflection.py`
**Purpose:** Configuration wrapper that disables random crop and horizontal-reflection augmentation and uses a fixed 224-by-224 center crop.
**Dependencies:** `data/augmentation.py`
**Implements:** Crop/reflection augmentation ablation

### `baselines/no_pca_augmentation.py`
**Purpose:** Configuration wrapper that disables PCA-based RGB intensity perturbation while retaining crop and reflection augmentation.
**Dependencies:** `data/augmentation.py`
**Implements:** PCA intensity/color augmentation ablation

### `baselines/no_dropout.py`
**Purpose:** Configuration wrapper that removes dropout from the first two fully connected layers.
**Dependencies:** `model/dropout.py`
**Implements:** Dropout ablation

### `baselines/remove_conv_layer.py`
**Purpose:** Configuration wrapper that removes any selected one of Conv1 through Conv5 and rebuilds the following layer dimensions consistently.
**Dependencies:** `model/cnn.py`
**Implements:** CNN with one convolutional layer removed, Convolution-depth ablation

### `baselines/cnn_ensemble.py`
**Purpose:** Defines the checkpoint collection and averaging wrapper for five standard CNNs and seven CNNs including two pretrained models.
**Dependencies:** `evaluation/ensembles.py`
**Implements:** Single CNN versus CNN-ensemble ablation, Algorithm G: prediction averaging across models

### `baselines/sixth_convolution.py`
**Purpose:** Defines the architecture variant adding a sixth convolution above the final pooling layer for Fall 2009 and Fall 2011 pretraining.
**Dependencies:** `model/cnn.py`
**Implements:** Architecture scaling for large-vocabulary ImageNet, Algorithm H: sixth convolutional layer
