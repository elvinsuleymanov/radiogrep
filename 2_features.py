"""Reduce a CSV of FFT spectra (1024 cols) to a CSV of 5 features per row.

Usage:
    python 2_features.py --in data/baseline_fft.csv --out data/features_normal.csv
    python 2_features.py --in data/jamming_fft.csv  --out data/features_jamming.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from common import extract_features_batch


def main() -> int:
    p = argparse.ArgumentParser(description="FFT CSV -> feature CSV")
    p.add_argument("--in", dest="src", required=True)
    p.add_argument("--out", dest="out", required=True)
    p.add_argument("--chunksize", type=int, default=10_000,
                   help="rows per pandas read chunk for large files")
    args = p.parse_args()

    if not os.path.exists(args.src):
        print(f"Input not found: {args.src}", file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    written = 0
    write_header = True
    for chunk in pd.read_csv(args.src, chunksize=args.chunksize):
        feats = extract_features_batch(chunk.values)
        feats.to_csv(args.out, mode="w" if write_header else "a",
                     header=write_header, index=False)
        write_header = False
        written += len(feats)
        print(f"  processed {written} rows...")

    print(f"{written} feature rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
