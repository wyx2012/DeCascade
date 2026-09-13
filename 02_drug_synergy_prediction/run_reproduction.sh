#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

DECASCADE_GPU="${DECASCADE_GPU:-0}"
mkdir -p results

for model_seed in 41 42 43 44 45 46 47; do
  CUDA_VISIBLE_DEVICES="$DECASCADE_GPU" python train_synergy.py \
    --gene-feature corrected \
    --split kfold \
    --folds 5 \
    --only-fold 1 \
    --seed 42 \
    --model-seed "$model_seed" \
    --epochs 2000 \
    --patience 2000 \
    --min-epochs 2000 \
    --snapshot-top-k 50 \
    --save-predictions \
    --log-every 100 \
    --output "results/ensemble_seed${model_seed}.json"
done

python ensemble_predictions.py \
  --inputs results/ensemble_seed41.fold1.npz \
           results/ensemble_seed42.fold1.npz \
           results/ensemble_seed43.fold1.npz \
           results/ensemble_seed44.fold1.npz \
           results/ensemble_seed45.fold1.npz \
           results/ensemble_seed46.fold1.npz \
           results/ensemble_seed47.fold1.npz \
  --prediction-key single \
  --output results/final_equal_ensemble_7seeds
