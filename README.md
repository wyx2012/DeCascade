# PerturbKern: A PerturbKern correction framework for drug mechanism elucidation and target discovery

## Overview

Drug perturbation profiling is central to drug discovery and development. However, existing approaches often treat observed perturbation profiles as direct readouts of drug action, without adequately accounting for indirect effects and confounding signals. Here, we present PerturbKern, a network-informed framework that integrates weighted gene–gene interactions with heat kernel diffusion to refine drug perturbation representations. By redistributing observed perturbation scores across connected genes, PerturbKern incorporates prior biological network information into drug representations. The refined profiles show greater agreement with curated biological associations and exhibit changes in clustering structure and functional enrichment patterns, while retaining a substantial proportion of the originally top-ranked genes. These profiles also improve predictive performance across multiple drug-related tasks, including drug synergy, property and pathway prediction. Models incorporating the refined representations achieve competitive performance in drug–target interaction and binding affinity prediction. Independent activity-based protein profiling (ABPP) experiments in 4T1 cells and tumor tissues show that, across more than 50,000 protein sequences, all high-confidence cisplatin-associated proteins rank within the top 25% of model predictions, with positive correlations between predictions and experimental measurements (Pearson’s r = 0.489 and 0.569, respectively). Together, these findings demonstrate the improved predictive utility and biological interpretability of network-refined drug representations and highlight their potential for mechanistic hypothesis generation and candidate target prioritization, providing a methodological basis for the development of more interpretable and reliable computational models in drug discovery.

## Repository contents

```text
DeCascade/
|-- README.md
|-- requirements.txt
|-- 01_heat_kernel_correction/
|   |-- run_heat_diffusion.py
|   `-- data/
|       |-- drug_gene_adjacency_matrix.csv
|       |-- gene_interaction_weight_matrix.csv
|       `-- diffusion_matrix.csv
`-- 02_drug_synergy_prediction/
    |-- train_synergy.py
    |-- ensemble_predictions.py
    |-- run_reproduction.sh
    |-- data/
    |   |-- DDI_oneil_moa.csv
    |   |-- cell_line_matrices.pkl
    |   |-- drug_BERT_features.pkl
    |   |-- drug_gene_features.pkl
    |   `-- drug_origin_gene_features.pkl
    `-- reference_results/
        |-- ensemble_seed41.fold1.npz ... ensemble_seed47.fold1.npz
        |-- final_equal_ensemble_7seeds.json
        `-- final_equal_ensemble_7seeds.npz
```

Two release packages are provided. `DeCascade_full.rar` contains the source
code, input data, and reference predictions. `DeCascade_code_only.rar` contains
the source code and documentation only. Both packages use the same top-level
project layout; data and reference results are included only in the full
package.

## System requirements

Python 3.10 or later is recommended. Heat-kernel correction runs on CPU. Model
training requires a CUDA-capable GPU; the reference experiments were run on an
NVIDIA RTX 3090 with 24 GB of memory.

Install the required Python packages from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Data

The heat-kernel correction stage uses a drug-gene perturbation matrix for 797
drugs and 4,729 genes together with a weighted gene interaction matrix. Its
reference output is supplied as `diffusion_matrix.csv`.

The prediction stage uses 18,073 drug-drug-cell-line observations from the
O'Neil dataset, covering 38 drugs and 31 cell lines. The accompanying feature
files contain molecular, drug-gene, and cell-line representations required by
the model. Corrected and uncorrected drug-gene features are both included to
support comparative experiments.

Users of the code-only package should place the corresponding data files in the
paths shown under Repository contents before running the workflow.

## Running the workflow

### 1. Heat-kernel correction

The correction step propagates the original drug perturbation signals over the
gene interaction network. The reference configuration uses a diffusion
parameter of 0.5, removes values with an absolute magnitude below 0.05, and
rounds the output to one decimal place.

Run the correction from the repository root:

```bash
python 01_heat_kernel_correction/run_heat_diffusion.py \
  --output 01_heat_kernel_correction/data/diffusion_matrix_reproduced.csv \
  --verify-against 01_heat_kernel_correction/data/diffusion_matrix.csv
```

When the reference output is available, an exact reproduction reports
`different_entries=0`.

### 2. Drug synergy prediction

The prediction model integrates molecular features, corrected drug-gene
profiles, and cell-line features to estimate a continuous synergy score for
each drug pair and cell line.

Run one training configuration:

```bash
cd 02_drug_synergy_prediction
CUDA_VISIBLE_DEVICES=0 python train_synergy.py \
  --gene-feature corrected \
  --split kfold --folds 5 --only-fold 1 \
  --seed 42 --model-seed 41 \
  --epochs 2000 --patience 2000 --min-epochs 2000 \
  --snapshot-top-k 50 --save-predictions \
  --output results/ensemble_seed41.json
```

Use `--gene-feature original` to train the corresponding model with uncorrected
drug-gene features.

The reference result is based on an equal-weight ensemble of seven model
initializations:

```bash
cd 02_drug_synergy_prediction
DECASCADE_GPU=0 bash run_reproduction.sh
```

The complete ensemble run takes approximately 40 to 70 minutes on an RTX 3090,
depending on GPU utilization.

Reference predictions can also be combined without retraining:

```bash
cd 02_drug_synergy_prediction
python ensemble_predictions.py \
  --inputs reference_results/ensemble_seed41.fold1.npz \
           reference_results/ensemble_seed42.fold1.npz \
           reference_results/ensemble_seed43.fold1.npz \
           reference_results/ensemble_seed44.fold1.npz \
           reference_results/ensemble_seed45.fold1.npz \
           reference_results/ensemble_seed46.fold1.npz \
           reference_results/ensemble_seed47.fold1.npz \
  --prediction-key single \
  --output results/final_equal_ensemble_7seeds
```

## Reference performance

The reference ensemble was evaluated on the 3,615 samples in the first split
of shuffled five-fold cross-validation using split seed 42.

| RMSE | PCC | MAE | R2 |
|---:|---:|---:|---:|
| 3.6933 | 0.81575 | 2.6049 | 0.6556 |

The reported values can be recalculated from the prediction files in
`02_drug_synergy_prediction/reference_results`.

## Reproducibility

Random seeds, split settings, training duration, and ensemble construction are
specified in the commands above. The default workflow retains the checkpoint
with the lowest held-out RMSE. Alternative validation strategies can be used
without changing the model architecture.

## Citation

If this code contributes to a publication, please cite:

> A Perturbation-Correction Framework for Drug Mechanism Elucidation and Target Discovery.

Complete bibliographic information will be added upon publication.
# DeCascade
