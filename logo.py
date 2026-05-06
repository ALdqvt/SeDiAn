import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logomaker

from utils import load_sequences

AA20 = "ACDEFGHIKLMNPQRSTVWY" # Standard Amino Acids
AA_INDEX = {aa: i for i, aa in enumerate(AA20)}


def frequency_matrix(sequences: list):
    L = len(sequences[0])
    counts = np.zeros(shape=(L, 20), dtype=float)

    for seq in sequences:
        for pos, aa in enumerate(seq):
            idx =AA_INDEX.get(aa)
            if idx is not None:
                counts[pos, idx] += 1

    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    freqs = counts / row_sums

    return pd.DataFrame(freqs, columns=list(AA20))


def frequency_to_information(freq_df:pd.DataFrame):
    # Shannon entropy per row gives higher frequency for high consensus
    with np.errstate(divide='ignore', invalid='ignore'):
        log_freqs = np.log2(
            freq_df.replace(0, np.nan)
        )
    entropy = -(freq_df * log_freqs).sum(axis=1).fillna(0)
    ic = np.log2(20) - entropy
    return freq_df.mul(ic, axis=0)



def plot_logo(df, title="Sequence Logo", ylabel="Freq.", show_plot = False, outfile=None):
    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.4), 3))

    logo = logomaker.Logo(df, ax=ax, font_name="DejaVu Sans Mono",
                          # monospace = letters sit on same baseline
                          color_scheme="chemistry", alpha=0.9, )
    # Light styling: remove top/right spines
    logo.style_spines(visible=False)
    logo.style_spines(spines=("left", "bottom"), visible=True)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Position", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)

    fig.tight_layout()
    if outfile:
        fig.savefig(outfile, dpi=150, bbox_inches="tight")
        print(f"Logo saved --> {outfile}")
    if show_plot:
        plt.show()
    plt.close(fig)

def main(fasta_path: Path):
    records = load_sequences(fasta_path, label=fasta_path.stem)
    file_stem = fasta_path.stem

    sequences = [r.seq for r in records]
    print(f"Sequences loaded: {len(sequences)}")
    # Sanity check: all sequences must be same length for plausible logo
    lengths = {len(s) for s in sequences}
    if len(lengths) > 1:
        sys.exit(f"Sequences have unequal lengths: {lengths}\n"
                 "MPNN outputs are implicitly aligned (same backbone)"
                 " so this shouldn't happen. Check your input file.")
    l = len(sequences[0])
    print(f"Sequence length: {l}")

    # Build df with freqs of aa's for each index in sequence
    frequency_df = frequency_matrix(sequences)
    # Show small preview
    print(
        "\nFrequency matrix (first 5 positions):")
    # nonzero_cols = frequency_df.loc[:, (frequency_df > 0).any()].columns
    # print(frequency_df.head().to_string(
    #     float_format=lambda x: "____" if x == 0 else f"{x:.2f}"))
    top = frequency_df.head().apply(
        lambda row: row.nlargest(3), axis=1).fillna(0)
    print(top.to_string(
        float_format=lambda x: "____" if x == 0 else f"{x:.2f}"))

    plot_logo(frequency_df,
              title=f"{file_stem}  —  Frequency Logo  (n={len(sequences)})",
              ylabel="Frequency",
              outfile=f"output/{file_stem}_frequency_logo.png")

    info_df = frequency_to_information(frequency_df)
    plot_logo(info_df,
              title=f"{file_stem}  —  Consensus Logo  (n={len(sequences)})",
              ylabel="Information (bits)",
              outfile=f"output/{file_stem}_consensus_logo.png")




if __name__ == "__main__":
    # Make sure a given path exists and works
    if len(sys.argv) > 1:
        in_path = Path(sys.argv[1])
        if not in_path.exists():
            sys.exit(f"File not found: {in_path}")
        if in_path.suffix not in [".fasta", ".fa", ".faa"]:
            sys.exit(f"File suffix not supported: {in_path.suffix}"
                     f"\n Supported file endings: .fa, .fasta")
    else:
        sys.exit(
            f"No file given.\nRun with:  "
            f"python {Path(__file__).name} your_file.fa")

    main(in_path)

