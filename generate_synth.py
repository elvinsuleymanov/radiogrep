"""Generate synthetic baseline & jamming .bin captures for end-to-end testing
when an ADALM-Pluto isn't available.

Usage:
    python generate_synth.py --seconds 1.5
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from common import FFT_SIZE, SAMPLE_RATE


def make_baseline(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    iq = (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)) * 0.1
    return iq.astype(np.complex64)


def make_jamming(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    iq = (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)) * 0.1
    t = np.arange(n_samples) / SAMPLE_RATE
    n_tones = rng.integers(1, 4)
    for _ in range(int(n_tones)):
        f = rng.uniform(-SAMPLE_RATE / 4, SAMPLE_RATE / 4)
        a = rng.uniform(1.5, 4.0)
        iq += a * np.exp(1j * 2 * np.pi * f * t)
    sweep = 0.6 * np.exp(1j * 2 * np.pi * (1e5 * t + 5e10 * t * t))
    iq += sweep
    return iq.astype(np.complex64)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=1.0,
                   help="seconds of IQ per .bin file")
    p.add_argument("--baseline-files", type=int, default=3)
    p.add_argument("--jamming-files", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    n = int(args.seconds * SAMPLE_RATE)
    n = (n // FFT_SIZE) * FFT_SIZE

    os.makedirs("data/baseline", exist_ok=True)
    os.makedirs("data/jamming", exist_ok=True)

    for i in range(args.baseline_files):
        path = f"data/baseline/sim_baseline_{i:02d}.bin"
        make_baseline(n, rng).tofile(path)
        print(f"wrote {path}  ({n} samples)")
    for i in range(args.jamming_files):
        path = f"data/jamming/sim_jamming_{i:02d}.bin"
        make_jamming(n, rng).tofile(path)
        print(f"wrote {path}  ({n} samples)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
