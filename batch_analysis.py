"""
batch_analysis.py  —  SeqSieve batch runner
============================================
Generates a frequency logo, consensus logo, and violin plot for each
of the 6 MPNN output files. Results are saved to ./seqsieve_results/.

Usage:
    python batch_analysis.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logomaker
from Bio.Align import substitution_matrices
from sklearn.manifold import MDS

from utils import load_sequences


# ── Input files and output root ───────────────────────────────────────────────

RUNS = [
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_ligandmpnn_t005/seqs/1qys.cif.fa"),
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_ligandmpnn_t025/seqs/1qys.cif.fa"),
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_proteinmpnn_t005/seqs/1qys.cif.fa"),
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_proteinmpnn_t025/seqs/1qys.cif.fa"),
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_solublempnn_t005/seqs/1qys.cif.fa"),
    Path("/home/arvid/Software/LigandMPNN/outputs/top7_solublempnn_t025/seqs/1qys.cif.fa"),
]

OUTPUT_ROOT = Path("seqsieve_results")

BLOSUM62 = substitution_matrices.load("BLOSUM62")


# ── Sequence logo ─────────────────────────────────────────────────────────────

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AA20)}


def build_frequency_matrix(sequences: list[str]) -> pd.DataFrame:
    L = len(sequences[0])
    counts = np.zeros((L, 20), dtype=float)
    for seq in sequences:
        for pos, aa in enumerate(seq):
            idx = AA_INDEX.get(aa)
            if idx is not None:
                counts[pos, idx] += 1
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return pd.DataFrame(counts / row_sums, columns=list(AA20))


def frequency_to_information(freq_df: pd.DataFrame) -> pd.DataFrame:
    with np.errstate(divide="ignore", invalid="ignore"):
        log_freqs = np.log2(freq_df.replace(0, np.nan))
    entropy = -(freq_df * log_freqs).sum(axis=1).fillna(0)
    return freq_df.mul(np.log2(20) - entropy, axis=0)


def plot_logo(matrix: pd.DataFrame, title: str, ylabel: str, outfile: Path):
    fig, ax = plt.subplots(figsize=(max(8, len(matrix) * 0.4), 3))
    logo = logomaker.Logo(matrix, ax=ax, font_name="DejaVu Sans Mono",
                          color_scheme="chemistry", alpha=0.9)
    logo.style_spines(visible=False)
    logo.style_spines(spines=["left", "bottom"], visible=True)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Position", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {outfile.name}")


# ── Violin plot ───────────────────────────────────────────────────────────────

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


def project_to_1d(D: np.ndarray) -> np.ndarray:
    mds = MDS(n_components=1, metric_mds=True, metric="precomputed",
              n_init=1, init="classical_mds", random_state=42)
    return mds.fit_transform(D)[:, 0]


def plot_violin(coords: np.ndarray, title: str, outfile: Path):
    fig, ax = plt.subplots(figsize=(8, 3))
    vp = ax.violinplot(coords, vert=False, showmedians=True, showextrema=True)
    for body in vp["bodies"]:
        body.set_facecolor("#4c8fc4")
        body.set_alpha(0.55)
    vp["cmedians"].set(color="#e05c2d", linewidth=2.5)
    for part in ("cmins", "cmaxes", "cbars"):
        vp[part].set(color="#333333", linewidth=1.2)
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.06, 0.06, size=len(coords))
    ax.scatter(coords, np.ones(len(coords)) + jitter,
               s=14, color="#1a3a5c", alpha=0.5, zorder=3)
    ax.set_xlabel("MDS coordinate (BLOSUM62 distance space)", fontsize=9)
    ax.set_yticks([])
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {outfile.name}")


# ── Per-run pipeline ──────────────────────────────────────────────────────────

def process_run(fasta_path: Path):
    label = fasta_path.parents[1].name      # e.g. "top7_ligandmpnn_t005"
    outdir = OUTPUT_ROOT / label
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"\n  {label}")

    records = load_sequences(fasta_path, label=fasta_path.parents[1].name, verbose=True)
    if not records:
        print("  No sequences after filtering — skipping.")
        return

    sequences = [r.seq for r in records]
    n = len(sequences)
    print(f"  Sequences: {n},  length: {len(sequences[0])}")

    freq_df = build_frequency_matrix(sequences)
    info_df = frequency_to_information(freq_df)

    plot_logo(freq_df, f"{label} — Frequency Logo (n={n})",
              "Frequency",          outdir / f"{label}_frequency_logo.png")
    plot_logo(info_df, f"{label} — Consensus Logo (n={n})",
              "Information (bits)", outdir / f"{label}_consensus_logo.png")

    print(f"  Building distance matrix …")
    D = build_distance_matrix(sequences)
    coords = project_to_1d(D)
    plot_violin(coords, f"{label} — Sequence Variability (n={n})",
                outdir / f"{label}_violin.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_ROOT.mkdir(exist_ok=True)
    print(f"SeqSieve batch run — {len(RUNS)} files")
    print(f"Output root: {OUTPUT_ROOT.resolve()}")

    missing = [p for p in RUNS if not p.exists()]
    if missing:
        print("\nERROR — the following files were not found:")
        for p in missing:
            print(f"  {p}")
        return

    for fasta_path in RUNS:
        process_run(fasta_path)

    print(f"\nDone. Results in: {OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()
