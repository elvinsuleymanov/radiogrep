"""Shared constants and feature extraction used by training and realtime."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

FFT_SIZE = 1024
SAMPLE_RATE = 2_000_000
CENTER_FREQ = 433_000_000
RX_GAIN = 30

FEATURE_NAMES = [
    "mean_energy",
    "spectral_flatness",
    "noise_floor",
    "fft_peak",
    "rssi",
]

EPS = 1e-10


def extract_features(fft_row: np.ndarray) -> dict:
    """Compute the 5 features from a single FFT power spectrum row."""
    fft_row = np.asarray(fft_row, dtype=np.float64)

    mean_energy = fft_row.mean()
    geometric_mean = np.exp(np.mean(np.log(fft_row + EPS)))
    spectral_flatness = geometric_mean / (mean_energy + EPS)
    noise_floor = np.percentile(fft_row, 10)
    fft_peak = fft_row.max()
    rssi = 10.0 * np.log10(mean_energy + EPS)

    return {
        "mean_energy": mean_energy,
        "spectral_flatness": spectral_flatness,
        "noise_floor": noise_floor,
        "fft_peak": fft_peak,
        "rssi": rssi,
    }


def extract_features_batch(fft_matrix: np.ndarray) -> pd.DataFrame:
    """Vectorised version: rows are FFT spectra, returns DataFrame with FEATURE_NAMES."""
    fft_matrix = np.asarray(fft_matrix, dtype=np.float64)
    if fft_matrix.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape {fft_matrix.shape}")

    mean_energy = fft_matrix.mean(axis=1)
    geometric_mean = np.exp(np.mean(np.log(fft_matrix + EPS), axis=1))
    spectral_flatness = geometric_mean / (mean_energy + EPS)
    noise_floor = np.percentile(fft_matrix, 10, axis=1)
    fft_peak = fft_matrix.max(axis=1)
    rssi = 10.0 * np.log10(mean_energy + EPS)

    return pd.DataFrame(
        {
            "mean_energy": mean_energy,
            "spectral_flatness": spectral_flatness,
            "noise_floor": noise_floor,
            "fft_peak": fft_peak,
            "rssi": rssi,
        }
    )


def fft_power(iq_chunk: np.ndarray) -> np.ndarray:
    """|FFT|^2 of a complex IQ chunk."""
    return np.abs(np.fft.fft(iq_chunk)) ** 2
