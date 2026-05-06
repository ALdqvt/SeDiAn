"""
violin_mwe.py  —  Sequence Variability Violin
=======================================================
Pipeline:
  1. Parse FASTA
  2. Pairwise BLOSUM62 similarity  →  distance matrix (Biopython matrix)
  3. 1D projection with MDS                           (sklearn)
  4. Horizontal violin plot                           (matplotlib)

Run:
    python seqsieve_violin_mwe.py my_mpnn_output.fa
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from Bio.Align import substitution_matrices
from sklearn.manifold import MDS

from utils import load_sequences

# ── BLOSUM62 (loaded once at import time) ─────────────────────────────

BLOSUM62 = substitution_matrices.load("BLOSUM62")


# ── 2. DISTANCE MATRIX ────────────────────────────────────────────────

def blosum62_score(seq_a, seq_b):
    """Raw BLOSUM62 alignment score for two equal-length sequences."""
    return sum(
        BLOSUM62[a, b]
        for a, b in zip(seq_a, seq_b)
        if a in BLOSUM62.alphabet and b in BLOSUM62.alphabet
    )


def build_distance_matrix(sequences):
    """
    Build a normalised BLOSUM62 distance matrix.

    Normalisation: divide each pairwise score by sqrt(self_i * self_j),
    giving a cosine-similarity-like value in ~[0, 1].
    Distance = 1 - normalised_similarity.
    """
    N = len(sequences)
    self_scores = np.array([blosum62_score(s, s) for s in sequences])

    S = np.zeros((N, N))
    for i in range(N):
        for j in range(i, N):
            s = blosum62_score(sequences[i], sequences[j])
            S[i, j] = S[j, i] = s

    norm = np.sqrt(np.outer(self_scores, self_scores))
    D = 1.0 - (S / norm)
    np.fill_diagonal(D, 0.0)
    return D


def project_to_1d(D):
    """
    Classical metric MDS on a precomputed distance matrix.
    Returns 1D coordinates, shape (N,).
    """
    mds = MDS(n_components=1,
              metric_mds=True,
              metric='precomputed',
              n_init=1,
              init='classical_mds',
              random_state=42)
    coords = mds.fit_transform(D)
    return coords[:, 0]



def plot_violin(coords_1d, label="backbone", outfile="violin.png"):
    fig, ax = plt.subplots(figsize=(8, 3))

    vp = ax.violinplot(coords_1d,
                       vert=False, showmedians=True, showextrema=True)
    for body in vp["bodies"]:
        body.set_facecolor("#4c8fc4")
        body.set_alpha(0.55)
    vp["cmedians"].set(color="#e05c2d", linewidth=2.5)
    for part in ("cmins", "cmaxes", "cbars"):
        vp[part].set(color="#333333", linewidth=1.2)

    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.06, 0.06, size=len(coords_1d))
    ax.scatter(coords_1d, np.ones(len(coords_1d)) + jitter,
               s=14, color="#1a3a5c", alpha=0.5, zorder=3)

    ax.set_xlabel("MDS coordinate (BLOSUM62 distance space)",
                  fontsize=9)
    ax.set_yticks([1])
    ax.set_yticklabels([label], fontsize=10)
    ax.set_title(f"Sequence variability — {label}"
                 f"  (n={len(coords_1d)})",
                 fontsize=11,
                 fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Violin saved → {outfile}")



# MAIN
def main():
    if len(sys.argv) > 1:
        fasta_path = Path(sys.argv[1])
        if not fasta_path.exists():
            sys.exit(f"File not found: {fasta_path}")
        records = load_sequences(fasta_path)
        label = fasta_path.stem
    else:
        sys.exit("Usage: python violin_mwe.py my_mpnn_output.fa")

    sequences = [r.seq for r in records]
    print(f"Sequences : {len(sequences)},  "
          f"length : {len(sequences[0])}\n")

    print("Building distance matrix …")
    D = build_distance_matrix(sequences)
    print(f"Distance range: "
          f"[{D.min():.4f}, {D.max():.4f}],  mean: {D.mean():.4f}\n")

    print("Running MDS …")
    coords_1d = project_to_1d(D)

    plot_violin(coords_1d, label=label, outfile=f"{label}_violin.png")


if __name__ == "__main__":
    main()