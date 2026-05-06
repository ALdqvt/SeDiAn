"""
Shared functions used by all Sequence Diversity Analyser scripts.

  - parse_fasta()           read a FASTA file into SequenceRecord objects
  - is_reference_sequence() detect the MPNN reference/template entry
  - load_sequences()        parse + filter in one call
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from pathlib import Path



@dataclass
class SequenceRecord:
    header: str
    seq: str
    metadata: dict = field(default_factory=dict)
    source: Path | None = None
    index: int | None = None
    label: str = "" # User-defined label, set by load_sequences



def parse_fasta(filepath: str | Path) -> list[SequenceRecord]:
    """
    Parse a FASTA file into a list of SequenceRecord objects.
    Handles multi-line sequences and blank lines.
    """
    filepath = Path(filepath)
    records = []
    header, seq_parts = None, []

    def flush():
        if header is not None:
            records.append(SequenceRecord(
                header=header,
                seq="".join(seq_parts).upper(),
                metadata=_parse_mpnn_header(header),
                source=filepath,
                index=len(records),
            ))

    with open(filepath) as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                header = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line)
    flush() # Save last and exit loop
    return records


# ── MPNN header parsing ───────────────────────────────────────────────
# LigandMPNN / ProteinMPNN (new) headers:
#   1ubq.cif, T=0.2, seed=111, num_res=76, ...       (no id= → reference)
#   1ubq.cif, id=1, T=0.2, seed=111, ..., seq_rec=0.5789 (id= → designed)
#
# Older ProteinMPNN headers:
#   T=0.1, sample=1, score=-1.2341, seq_recovery=0.8200

_ID_RE         = re.compile(r"\bid=(\d+)",              re.IGNORECASE)
_SAMPLE_RE     = re.compile(r"\bsample=(\d+)",          re.IGNORECASE)
_SEQ_REC_RE    = re.compile(r"seq_rec(?:overy)?=([\d.]+)", re.IGNORECASE)
_TEMP_RE       = re.compile(r"\bT=([\d.]+)",            re.IGNORECASE)
_CONFIDENCE_RE = re.compile(r"overall_confidence=([\d.]+)", re.IGNORECASE)

def _parse_mpnn_header(header: str) -> dict:
    meta = {}
    for key, pattern in [
        ("id",                 _ID_RE),
        ("sample",             _SAMPLE_RE),
        ("seq_recovery",       _SEQ_REC_RE),
        ("temp",               _TEMP_RE),
        ("overall_confidence", _CONFIDENCE_RE),
    ]:
        m = pattern.search(header)
        if m:
            meta[key] = float(m.group(1))
    return meta



def is_reference_sequence(record: SequenceRecord) -> bool:
    """
    Return True if this record is the MPNN reference/template entry.

    Identified purely from header structure — no sequence content heuristics:
      - New LigandMPNN style: designed sequences carry id=N (N >= 1).
        The reference has no id= field.
      - Older ProteinMPNN style: designed sequences carry sample=N (N >= 1).
        The reference has sample=0.
    """
    meta = record.metadata

    if "id" in meta:
        return False            # id= present → designed sequence

    if "sample" in meta:
        return meta["sample"] == 0.0

    return True                 # neither id= nor sample= → reference



def load_sequences(
    filepath: str | Path,
    label:str = "",
    exclude_reference: bool = True,
    verbose: bool = True,
) -> list[SequenceRecord]:
    """
    Parse a FASTA file and optionally remove the MPNN reference sequence.
    :param label:
    """
    all_records = parse_fasta(filepath)

    if not exclude_reference:
        return all_records

    kept, removed = [], []
    for rec in all_records:
        if is_reference_sequence(rec):
            removed.append(rec)
        else:
            kept.append(rec)

    if verbose and removed:
        print(f"  Removed {len(removed)} reference sequence(s):")
        for r in removed:
            print(f"    > {r.header[:80]}")

    # Set label to all records
    for rec in kept:
        rec.label = label

    return kept