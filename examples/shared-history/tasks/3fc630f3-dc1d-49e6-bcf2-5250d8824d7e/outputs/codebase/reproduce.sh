#!/bin/bash
set -e
exec > >(tee -a reproduce.log) 2>&1
python -m pip install -r requirements.txt

set -euo pipefail

mkdir -p results/images results/metrics results/audit

echo '=== Preparing all datasets ==='
python setup_data.py

echo '=== Computing dataset statistics and deterministic splits ==='
python data/mean.py --dataset ilsvrc2010
python data/pca.py --dataset ilsvrc2010
python data/mean.py --dataset ilsvrc2012
python data/pca.py --dataset ilsvrc2012
python data/mean.py --dataset fall2011
python data/pca.py --dataset fall2011
python data/mean.py --dataset fall2009
python data/pca.py --dataset fall2009
python data/fall2009.py --split 0.5

echo '=== Running experiment cifar10_relu ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp cifar10_relu

echo '=== Running experiment cifar10_tanh ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp cifar10_tanh

echo '=== Running experiment ilsvrc2010_main ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2010_main

echo '=== Running experiment ilsvrc2010_sparse_coding ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2010_sparse_coding

echo '=== Running experiment ilsvrc2010_sift_fisher_vectors ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2010_sift_fisher_vectors

echo '=== Running experiment ilsvrc2010_table1 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2010_table1

echo '=== Running experiment ablation_two_gpu ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_two_gpu

echo '=== Running experiment ablation_single_gpu ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_single_gpu

echo '=== Running experiment ablation_response_normalization ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_response_normalization

echo '=== Running experiment ablation_overlapping_pooling ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_overlapping_pooling

echo '=== Running experiment ablation_crop_reflection ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_crop_reflection

echo '=== Running experiment ablation_pca_augmentation ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_pca_augmentation

echo '=== Running experiment ablation_dropout ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_dropout

echo '=== Running experiment ablation_remove_conv1 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_remove_conv1

echo '=== Running experiment ablation_remove_conv2 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_remove_conv2

echo '=== Running experiment ablation_remove_conv3 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_remove_conv3

echo '=== Running experiment ablation_remove_conv4 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_remove_conv4

echo '=== Running experiment ablation_remove_conv5 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ablation_remove_conv5

echo '=== Running experiment ilsvrc2012_seed_0 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_seed_0

echo '=== Running experiment ilsvrc2012_seed_1 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_seed_1

echo '=== Running experiment ilsvrc2012_seed_2 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_seed_2

echo '=== Running experiment ilsvrc2012_seed_3 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_seed_3

echo '=== Running experiment ilsvrc2012_seed_4 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_seed_4

echo '=== Running experiment ilsvrc2012_single ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_single

echo '=== Running experiment ilsvrc2012_ensemble5 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_ensemble5

echo '=== Running experiment fall2011_pretrain_seed_0 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp fall2011_pretrain_seed_0

echo '=== Running experiment fall2011_pretrain_seed_1 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp fall2011_pretrain_seed_1

echo '=== Running experiment ilsvrc2012_pretrained_seed_0 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_pretrained_seed_0

echo '=== Running experiment ilsvrc2012_pretrained_seed_1 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_pretrained_seed_1

echo '=== Running experiment ilsvrc2012_pretrained_single ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_pretrained_single

echo '=== Running experiment ilsvrc2012_ensemble7 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp ilsvrc2012_ensemble7

echo '=== Running experiment fall2009_train ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp fall2009_train

echo '=== Running experiment fall2009_evaluate ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp fall2009_evaluate

echo '=== Running experiment fall2009_table ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp fall2009_table

echo '=== Running experiment figure1 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp figure1

echo '=== Running experiment figure2 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp figure2

echo '=== Running experiment figure3 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp figure3

echo '=== Running experiment figure4 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp figure4

echo '=== Running experiment table1 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp table1

echo '=== Running experiment table2 ==='
python training/run_experiments.py --config configs/reproduce.yaml --exp table2

echo '=== Running final audit and output-manifest generation ==='
python -c 'import json; from pathlib import Path; from utils.config import resolve_config; from utils.logging import write_json; from training.run_experiments import verify_required_outputs; config = resolve_config("configs/reproduce.yaml"); report = verify_required_outputs(config); catalog = config.get("experiment_catalog", config.get("experiments", {})); manifest = [{"experiment": name, "config_path": entry.get("config_path") if isinstance(entry, dict) else None, "output_dir": entry.get("output_dir") if isinstance(entry, dict) else None, "dependencies": entry.get("dependencies", []) if isinstance(entry, dict) else [], "outputs": entry.get("outputs", {}) if isinstance(entry, dict) else {}} for name, entry in catalog.items()]; write_json(manifest, Path("results/audit/output_manifest.json")); resolved = {name: {"config_path": entry.get("config_path") if isinstance(entry, dict) else None, "output_dir": entry.get("output_dir") if isinstance(entry, dict) else None, "type": entry.get("type") if isinstance(entry, dict) else None} for name, entry in catalog.items()}; write_json(resolved, Path("results/audit/resolved_configurations.json")); print(json.dumps(report, indent=2, sort_keys=True))'

echo '=== Reproduction completed successfully ==='
```