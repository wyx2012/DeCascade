"""Heat-kernel correction of drug-gene perturbation profiles."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import expm_multiply


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--drug-gene",
        type=Path,
        default=ROOT / "data" / "drug_gene_adjacency_matrix.csv",
    )
    parser.add_argument(
        "--gene-network",
        type=Path,
        default=ROOT / "data" / "gene_interaction_weight_matrix.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "diffusion_matrix_reproduced.csv",
    )
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--decimals", type=int, default=1)
    parser.add_argument(
        "--verify-against",
        type=Path,
        default=None,
        help="Optional reference CSV for an exact numerical comparison.",
    )
    return parser.parse_args()


def load_aligned_matrices(
    drug_gene_path: Path, gene_network_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    drug_gene = pd.read_csv(drug_gene_path, index_col=0)
    gene_network = pd.read_csv(gene_network_path, index_col=0)

    if not drug_gene.columns.equals(gene_network.columns) or not drug_gene.columns.equals(
        gene_network.index
    ):
        gene_network = gene_network.reindex(
            index=drug_gene.columns, columns=drug_gene.columns
        ).fillna(0.0)
    return drug_gene, gene_network


def diffuse(
    drug_gene: pd.DataFrame,
    gene_network: pd.DataFrame,
    gamma: float,
    threshold: float,
    decimals: int,
) -> pd.DataFrame:
    observed = sparse.csr_matrix(drug_gene.to_numpy(dtype=np.float64))
    network = sparse.csr_matrix(gene_network.to_numpy(dtype=np.float64))

    row_sums = np.asarray(network.sum(axis=1)).ravel()
    row_sums[row_sums == 0.0] = 1.0
    normalized_network = network.multiply((1.0 / row_sums)[:, None])
    laplacian = sparse.eye(network.shape[0], format="csr") - normalized_network

    # Each drug profile is treated as a column vector. If the input table is
    # denoted O (drugs x genes), this computes
    #     D.T = exp(-gamma L) O.T,
    # equivalently D = O exp(-gamma L.T).
    corrected_t = expm_multiply(-gamma * laplacian, observed.T)
    if sparse.issparse(corrected_t):
        corrected_t = corrected_t.toarray()
    corrected = np.asarray(corrected_t).T
    corrected[np.abs(corrected) < threshold] = 0.0
    corrected = np.round(corrected, decimals=decimals)

    return pd.DataFrame(corrected, index=drug_gene.index, columns=drug_gene.columns)


def main() -> None:
    args = parse_args()
    drug_gene, gene_network = load_aligned_matrices(
        args.drug_gene, args.gene_network
    )
    print(
        f"drug_gene={drug_gene.shape} gene_network={gene_network.shape} "
        f"gamma={args.gamma}"
    )
    corrected = diffuse(
        drug_gene,
        gene_network,
        gamma=args.gamma,
        threshold=args.threshold,
        decimals=args.decimals,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    corrected.to_csv(args.output)
    print(f"saved={args.output} nonzero={np.count_nonzero(corrected.to_numpy())}")

    if args.verify_against is not None:
        reference = pd.read_csv(args.verify_against, index_col=0)
        if not corrected.index.equals(reference.index) or not corrected.columns.equals(
            reference.columns
        ):
            raise ValueError("Reference matrix labels do not match the reproduced matrix")
        difference = corrected.to_numpy() - reference.to_numpy()
        print(
            "verification "
            f"different_entries={np.count_nonzero(difference)} "
            f"max_abs_error={np.max(np.abs(difference)):.12g}"
        )


if __name__ == "__main__":
    main()
