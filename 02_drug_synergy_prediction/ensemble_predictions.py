"""Average compatible TKD prediction files and report regression metrics.

Example:
    python ensemble_predictions.py \
        --inputs results/ensemble_seed4{1,2,3,4,5,6,7}.fold1.npz \
        --prediction-key single \
        --output results/final_equal_ensemble_7seeds
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--prediction-key", choices=("single", "snapshot"), default="single"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path without an extension",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    targets: list[np.ndarray] = []
    predictions: list[np.ndarray] = []

    for path in args.inputs:
        with np.load(path) as data:
            targets.append(data["target"].astype(np.float64))
            predictions.append(data[args.prediction_key].astype(np.float64))

    reference_target = targets[0]
    for path, target, prediction in zip(args.inputs, targets, predictions):
        if target.shape != reference_target.shape or not np.array_equal(
            target, reference_target
        ):
            raise ValueError(f"{path}: target order differs from the first input")
        if prediction.shape != reference_target.shape:
            raise ValueError(f"{path}: prediction and target shapes differ")

    ensemble = np.mean(predictions, axis=0)
    metrics = {
        "rmse": float(mean_squared_error(reference_target, ensemble) ** 0.5),
        "pcc": float(np.corrcoef(reference_target, ensemble)[0, 1]),
        "mae": float(mean_absolute_error(reference_target, ensemble)),
        "r2": float(r2_score(reference_target, ensemble)),
    }
    report = {
        "method": "equal_weight_mean",
        "prediction_key": args.prediction_key,
        "number_of_models": len(predictions),
        "inputs": [str(path) for path in args.inputs],
        "samples": int(reference_target.size),
        "metrics": metrics,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        target=reference_target.astype(np.float32),
        prediction=ensemble.astype(np.float32),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
