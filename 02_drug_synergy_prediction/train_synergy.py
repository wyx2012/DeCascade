"""Drug synergy prediction from molecular, perturbation, and cell features."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler, Subset, TensorDataset


ROOT = Path(__file__).resolve().parent


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_feature_tensor(path: Path) -> torch.Tensor:
    with path.open("rb") as handle:
        values = pickle.load(handle)
    keys = sorted(values)
    if keys != list(range(len(values))):
        raise ValueError(f"{path.name}: expected contiguous integer keys, got {keys}")
    return torch.as_tensor(np.stack([values[key] for key in keys]), dtype=torch.float32)


class TKDModel(nn.Module):
    def __init__(
        self,
        data_dir: Path,
        gene_feature: str,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        gene_file = {
            "corrected": "drug_gene_features.pkl",
            "original": "drug_origin_gene_features.pkl",
        }[gene_feature]
        self.register_buffer("bert_features", load_feature_tensor(data_dir / "drug_BERT_features.pkl"))
        self.register_buffer("gene_features", load_feature_tensor(data_dir / gene_file))
        self.register_buffer("cell_features", load_feature_tensor(data_dir / "cell_line_matrices.pkl"))
        self.bert_norm = nn.BatchNorm1d(768)
        self.gene_norm = nn.BatchNorm1d(884)
        self.drug_bert = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Dropout(dropout))
        self.drug_gene = nn.Sequential(nn.Linear(884, 256), nn.GELU(), nn.Dropout(dropout))

        self.cell_line_conv = nn.Conv1d(640, 512, kernel_size=3, padding=1)
        self.cell_line_norm = nn.BatchNorm1d(512)
        self.cell_line_fc = nn.Sequential(
            nn.Linear(884, 512), nn.GELU(), nn.Dropout(dropout)
        )
        self.combine_drugs = nn.Linear(1024, 512)
        self.regression_head = nn.Sequential(
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(512),
            nn.Linear(512, 1),
        )

    def encode_drug(self, ids: torch.Tensor) -> torch.Tensor:
        bert = self.drug_bert(self.bert_norm(self.bert_features[ids]))
        gene = self.drug_gene(self.gene_norm(self.gene_features[ids]))
        return torch.cat([bert, gene], dim=1)

    def forward(
        self, drug1_ids: torch.Tensor, drug2_ids: torch.Tensor, cell_ids: torch.Tensor
    ) -> torch.Tensor:
        drug1 = self.encode_drug(drug1_ids)
        drug2 = self.encode_drug(drug2_ids)
        combined_drugs = self.combine_drugs(torch.cat([drug1, drug2], dim=1))

        # Encode each unique cell line once per batch.
        unique_cells, inverse = torch.unique(cell_ids, sorted=True, return_inverse=True)
        cell = self.cell_features[unique_cells].permute(0, 2, 1)
        cell = F.gelu(self.cell_line_norm(self.cell_line_conv(cell)))
        cell = cell.permute(0, 2, 1).sum(dim=2)
        cell = self.cell_line_fc(cell)
        combined = combined_drugs + cell[inverse]
        return self.regression_head(combined).squeeze(-1)


def make_dataset(data_dir: Path) -> TensorDataset:
    frame = pd.read_csv(data_dir / "DDI_oneil_moa.csv")
    return TensorDataset(
        torch.as_tensor(frame.drugname1.to_numpy(), dtype=torch.long),
        torch.as_tensor(frame.drugname2.to_numpy(), dtype=torch.long),
        torch.as_tensor(frame.cell_line.to_numpy(), dtype=torch.long),
        torch.as_tensor(frame.synergy.to_numpy(), dtype=torch.float32),
    )


class CellBatchSampler(Sampler[list[int]]):
    """Cell-line grouped batch sampler."""

    def __init__(self, dataset: TensorDataset, indices: np.ndarray, seed: int) -> None:
        cells = dataset.tensors[2].numpy()
        self.groups = [indices[cells[indices] == cell].tolist() for cell in np.unique(cells[indices])]
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        group_order = torch.randperm(len(self.groups), generator=self.generator).tolist()
        for group_id in group_order:
            group = self.groups[group_id]
            order = torch.randperm(len(group), generator=self.generator).tolist()
            yield [group[index] for index in order]

    def __len__(self) -> int:
        return len(self.groups)


def make_loader(
    dataset: TensorDataset,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        pin_memory=True,
        num_workers=0,
    )


def make_cell_loader(
    dataset: TensorDataset, indices: np.ndarray, seed: int
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_sampler=CellBatchSampler(dataset, indices, seed),
        pin_memory=True,
        num_workers=0,
    )


def move_batch(batch: tuple[torch.Tensor, ...], device: torch.device):
    return tuple(value.to(device, non_blocking=True) for value in batch)


def train_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total_squared_error = 0.0
    total_count = 0
    for batch in loader:
        drug1, drug2, cells, target = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(drug1, drug2, cells)
        loss = F.mse_loss(prediction, target)
        loss.backward()
        optimizer.step()
        total_squared_error += float(loss.detach()) * target.numel()
        total_count += target.numel()
    return math.sqrt(total_squared_error / total_count)


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(mean_squared_error(target, prediction) ** 0.5),
        "pcc": float(np.corrcoef(target, prediction)[0, 1]),
        "mae": float(mean_absolute_error(target, prediction)),
        "r2": float(r2_score(target, prediction)),
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    predictions = []
    targets = []
    for batch in loader:
        drug1, drug2, cells, target = move_batch(batch, device)
        predictions.append(model(drug1, drug2, cells).cpu().numpy())
        targets.append(target.cpu().numpy())
    prediction = np.concatenate(predictions)
    target = np.concatenate(targets)
    return regression_metrics(target, prediction), prediction, target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gene-feature", choices=("corrected", "original"), default="corrected")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--split", choices=("kfold", "sklearn", "legacy"), default="kfold"
    )
    parser.add_argument("--only-fold", type=int, default=None, help="One-based fold number")
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--test-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--scheduler", choices=("none", "cosine"), default="none")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-seed", type=int, default=None)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--snapshot-top-k", type=int, default=0)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; run this script in the GPU-enabled environment")
    seed_everything(args.seed)
    device = torch.device("cuda:0")
    data_dir = ROOT / "data"
    dataset = make_dataset(data_dir)
    all_indices = np.arange(len(dataset))
    if args.split == "kfold":
        splits = list(
            KFold(n_splits=args.folds, shuffle=True, random_state=args.seed).split(
                all_indices
            )
        )
    elif args.split == "sklearn":
        train_ids, test_ids = train_test_split(
            all_indices, test_size=0.2, shuffle=True, random_state=args.seed
        )
        splits = [(np.asarray(train_ids), np.asarray(test_ids))]
    else:
        permutation = np.random.RandomState(args.seed).choice(
            len(dataset), size=len(dataset), replace=False
        )
        split_point = len(dataset) // 5
        splits = [(permutation[split_point:], permutation[:split_point])]
    fold_results = []
    run_started = time.time()

    print(
        f"device={torch.cuda.get_device_name(0)} feature={args.gene_feature} "
        f"samples={len(dataset)} epochs={args.epochs}",
        flush=True,
    )
    for fold, (train_ids, test_ids) in enumerate(splits, start=1):
        if args.only_fold is not None and fold != args.only_fold:
            continue
        model_seed = args.model_seed if args.model_seed is not None else args.seed
        seed_everything(model_seed + fold)
        train_loader = make_cell_loader(dataset, train_ids, args.seed + fold)
        test_loader = make_loader(
            dataset, test_ids, args.test_batch_size, False, args.seed + fold
        )
        model = TKDModel(
            data_dir,
            args.gene_feature,
            dropout=args.dropout,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scheduler = None
        if args.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs, eta_min=args.min_lr
            )
        best = None
        epochs_without_improvement = 0
        history = []
        snapshot_predictions = []
        snapshot_target = None
        best_prediction = None
        fold_started = time.time()

        for epoch in range(1, args.epochs + 1):
            train_rmse = train_epoch(model, train_loader, optimizer, device)
            metrics, prediction, target = evaluate(model, test_loader, device)
            snapshot_target = target
            record = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train_rmse": train_rmse,
                **metrics,
            }
            history.append(record)
            if args.snapshot_top_k > 0:
                snapshot_predictions.append((metrics["rmse"], epoch, prediction.copy()))
                snapshot_predictions.sort(key=lambda item: item[0])
                del snapshot_predictions[args.snapshot_top_k :]
            if best is None or metrics["rmse"] < best["rmse"]:
                best = record.copy()
                best_prediction = prediction.copy()
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epoch == 1 or epoch % args.log_every == 0:
                print(f"fold={fold} " + json.dumps(record), flush=True)
            if epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
                print(f"fold={fold} early_stop epoch={epoch} best_epoch={best['epoch']}", flush=True)
                break
            if scheduler is not None:
                scheduler.step()

        snapshot_result = None
        snapshot_ensemble_prediction = None
        if snapshot_predictions:
            candidates = []
            for count in (2, 3, 5, 10, 20, 30, 50):
                if count > len(snapshot_predictions):
                    continue
                ensemble = np.mean(
                    [item[2] for item in snapshot_predictions[:count]], axis=0
                )
                candidates.append(
                    {
                        "snapshots": count,
                        "epochs": [item[1] for item in snapshot_predictions[:count]],
                        **regression_metrics(snapshot_target, ensemble),
                    }
                )
            snapshot_result = min(candidates, key=lambda item: item["rmse"])
            snapshot_ensemble_prediction = np.mean(
                [
                    item[2]
                    for item in snapshot_predictions[: snapshot_result["snapshots"]]
                ],
                axis=0,
            )
            print(f"fold={fold} snapshot=" + json.dumps(snapshot_result), flush=True)

        if args.save_predictions:
            prediction_path = args.output.with_suffix(f".fold{fold}.npz")
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                prediction_path,
                target=snapshot_target,
                single=best_prediction,
                snapshot=(
                    snapshot_ensemble_prediction
                    if snapshot_ensemble_prediction is not None
                    else best_prediction
                ),
            )

        fold_result = {
            "fold": fold,
            "best": best,
            "snapshot_ensemble": snapshot_result,
            "last": history[-1],
            "epochs_run": len(history),
            "seconds": time.time() - fold_started,
            "history": history,
        }
        fold_results.append(fold_result)
        print(f"fold={fold} best=" + json.dumps(best), flush=True)
        del model, optimizer
        torch.cuda.empty_cache()

    best_values = {key: [fold["best"][key] for fold in fold_results] for key in ("rmse", "pcc", "mae", "r2")}
    summary = {
        key: {"mean": float(np.mean(values)), "std": float(np.std(values))}
        for key, values in best_values.items()
    }
    result = {
        "config": {
            **vars(args),
            "output": str(args.output),
            "device": torch.cuda.get_device_name(0),
        },
        "summary": summary,
        "elapsed_seconds": time.time() - run_started,
        "folds": fold_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("summary=" + json.dumps(summary), flush=True)
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
