"""
compare_runs.py  —  Cross-run 2D MDS comparison
=================================================
Loads all 6 MPNN output files, computes a single pairwise BLOSUM62
distance matrix across all sequences, projects to 2D with MDS, and
plots each run as a labelled scatter.

Usage:
    python compare_runs.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio.Align import substitution_matrices
from sklearn.manifold import MDS

from utils import load_sequences


# ── Input files ───────────────────────────────────────────────────────

RUNS = [
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_ligandmpnn_t005/seqs/1qys.cif.fa"),
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_ligandmpnn_t025/seqs/1qys.cif.fa"),
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_proteinmpnn_t005/seqs/1qys.cif.fa"),
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_proteinmpnn_t025/seqs/1qys.cif.fa"),
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_solublempnn_t005/seqs/1qys.cif.fa"),
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_solublempnn_t025/seqs/1qys.cif.fa"),
]

OUTPUT_FILE = Path("seqsieve_results/cross_run_mds.png")

BLOSUM62 = substitution_matrices.load("BLOSUM62")



def build_distance_matrix(sequences: list[str]) -> np.ndarray:
    N = len(sequences)
    self_scores = np.array([
        sum(BLOSUM62[a, a] for a in s if a in BLOSUM62.alphabet)
        for s in sequences
    ])
    S = np.zeros((N, N))
    for i in range(N):
        for j in range(i, N):
            s = sum(
                BLOSUM62[a, b]
                for a, b in zip(sequences[i], sequences[j])
                if a in BLOSUM62.alphabet and b in BLOSUM62.alphabet
            )
            S[i, j] = S[j, i] = s
    norm = np.sqrt(np.outer(self_scores, self_scores))
    D = 1.0 - (S / norm)
    np.fill_diagonal(D, 0.0)
    return D


def project_to_2d(D: np.ndarray) -> np.ndarray:
    mds = MDS(n_components=2, metric_mds=True, metric="precomputed",
              n_init=1, init="classical_mds", random_state=42)
    return mds.fit_transform(D)


# ── Plot ──────────────────────────────────────────────────────────────────────

# Colourblind-friendly palette (Wong 2011)
# PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#CC79A7"]
# Arvid's palette for theming models
PALETTE = ["#ef5bdf", "#d0006c", "#dfef5b", "#6cd000", "#5bdfef", "#006cd0"]


def plot_mds(df: pd.DataFrame, outfile: Path):
    """
    df columns: x, y, run  (one row per sequence)
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    for (run, group), colour in zip(df.groupby("run", sort=False), PALETTE):
        ax.scatter(
            group["x"], group["y"],
            label=run,
            color=colour,
            s=40, alpha=0.75, linewidths=0.3, edgecolors="white",
        )

    ax.set_xlabel("MDS dimension 1", fontsize=10)
    ax.set_ylabel("MDS dimension 2", fontsize=10)
    ax.set_title("Cross-run sequence comparison\n(BLOSUM62 distance, 2D MDS)",
                 fontsize=12, fontweight="bold")
    ax.legend(title="Run", bbox_to_anchor=(1.02, 1), loc="upper left",
              fontsize=8, title_fontsize=9, framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outfile}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    missing = [p for p in RUNS if not p.exists()]
    if missing:
        print("ERROR — files not found:")
        for p in missing:
            print(f"  {p}")
        return

    # Load all runs, tagging each sequence with its run label
    all_sequences, all_labels = [], []
    for fasta_path in RUNS:
        label = fasta_path.parents[1].name
        records = load_sequences(fasta_path, verbose=True)
        sequences = [r.seq for r in records]
        all_sequences.extend(sequences)
        all_labels.extend([label] * len(sequences))
        print(f"  {label}: {len(sequences)} sequences")

    print(f"\nTotal sequences: {len(all_sequences)}")

    print("Building distance matrix …")
    D = build_distance_matrix(all_sequences)

    print("Running 2D MDS …")
    coords = project_to_2d(D)

    # Build a labelled DataFrame — easy to inspect or export
    df = pd.DataFrame({
        "x":   coords[:, 0],
        "y":   coords[:, 1],
        "run": pd.Categorical(all_labels, categories=[p.parents[1].name for p in RUNS]),
    })

    print(df.groupby("run", observed=True)[["x", "y"]].describe().round(4))

    plot_mds(df, OUTPUT_FILE)


if __name__ == "__main__":
    main()
