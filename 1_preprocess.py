"""Convert raw .bin IQ captures into CSV files of FFT power spectra.

Usage:
    python 1_preprocess.py --in data/baseline --out data/baseline_fft.csv
    python 1_preprocess.py --in data/jamming  --out data/jamming_fft.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

from common import FFT_SIZE, fft_power


def bin_to_fft_rows(bin_file: str, fft_size: int = FFT_SIZE) -> np.ndarray:
    raw = np.fromfile(bin_file, dtype=np.complex64)
    if raw.size < fft_size:
        return np.empty((0, fft_size), dtype=np.float64)
    n_chunks = raw.size // fft_size
    raw = raw[: n_chunks * fft_size].reshape(n_chunks, fft_size)
    return np.abs(np.fft.fft(raw, axis=1)) ** 2


def main() -> int:
    p = argparse.ArgumentParser(description="Binary IQ -> FFT-power CSV")
    p.add_argument("--in", dest="src", required=True,
                   help="single .bin file or directory containing .bin files")
    p.add_argument("--out", dest="out", required=True, help="output CSV path")
    p.add_argument("--fft-size", type=int, default=FFT_SIZE)
    args = p.parse_args()

    if os.path.isdir(args.src):
        bin_files = sorted(glob.glob(os.path.join(args.src, "*.bin")))
    else:
        bin_files = [args.src]

    if not bin_files:
        print(f"No .bin files found under {args.src}", file=sys.stderr)
        return 1

    all_rows = []
    for bf in bin_files:
        rows = bin_to_fft_rows(bf, args.fft_size)
        print(f"  {bf}: {rows.shape[0]} samples")
        all_rows.append(rows)

    matrix = np.vstack(all_rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    pd.DataFrame(matrix).to_csv(args.out, index=False)
    print(f"{matrix.shape[0]} rows x {matrix.shape[1]} bins -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
