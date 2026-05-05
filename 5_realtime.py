"""Live RF jamming detection.

Connects to ADALM-Pluto, captures IQ samples, runs the trained RF model,
prints status and writes alarms to an Excel dashboard. Falls back to a
synthetic noise/jammer simulator with --simulate so the pipeline can be
tested without the SDR.

Usage:
    python 5_realtime.py                       # uses Pluto at 192.168.2.1
    python 5_realtime.py --simulate            # offline sanity check
    python 5_realtime.py --duration 60         # stop after 60 seconds
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from common import (
    CENTER_FREQ,
    FEATURE_NAMES,
    FFT_SIZE,
    RX_GAIN,
    SAMPLE_RATE,
    extract_features,
    fft_power,
)
from dashboard import append_alarm


def _open_pluto(uri: str):
    try:
        import adi
    except ImportError:
        print("pyadi-iio not installed. Run with --simulate or `pip install pyadi-iio`.",
              file=sys.stderr)
        raise SystemExit(2)

    sdr = adi.Pluto(uri)
    sdr.rx_lo = CENTER_FREQ
    sdr.sample_rate = SAMPLE_RATE
    sdr.rx_rf_bandwidth = SAMPLE_RATE
    sdr.gain_control_mode_chan0 = "manual"
    sdr.rx_hardwaregain_chan0 = RX_GAIN
    sdr.rx_buffer_size = FFT_SIZE
    return sdr


def _simulate_iq(jam_prob: float = 0.25, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    noise = (rng.standard_normal(FFT_SIZE) + 1j * rng.standard_normal(FFT_SIZE)) * 0.1
    if rng.random() < jam_prob:
        t = np.arange(FFT_SIZE) / SAMPLE_RATE
        f = rng.uniform(-SAMPLE_RATE / 4, SAMPLE_RATE / 4)
        amplitude = rng.uniform(2.0, 5.0)
        noise += amplitude * np.exp(1j * 2 * np.pi * f * t)
    return noise.astype(np.complex64)


def main() -> int:
    p = argparse.ArgumentParser(description="Realtime RF jamming detector")
    p.add_argument("--model", default="models/rf_model.pkl")
    p.add_argument("--threshold", type=float, default=0.50)
    p.add_argument("--uri", default="ip:192.168.2.1")
    p.add_argument("--simulate", action="store_true",
                   help="generate synthetic IQ instead of using Pluto")
    p.add_argument("--duration", type=float, default=0.0,
                   help="seconds to run; 0 = forever")
    p.add_argument("--interval", type=float, default=0.1,
                   help="seconds between samples")
    p.add_argument("--dashboard", default="logs/dashboard.xlsx")
    args = p.parse_args()

    if not os.path.exists(args.model):
        print(f"Model not found: {args.model}", file=sys.stderr)
        return 1
    bundle = joblib.load(args.model)
    model = bundle["model"]

    sdr = None if args.simulate else _open_pluto(args.uri)
    rng = np.random.default_rng()
    os.makedirs(os.path.dirname(os.path.abspath(args.dashboard)) or ".", exist_ok=True)

    mode = "SIMULATE" if args.simulate else f"PLUTO@{args.uri}"
    print(f"[{mode}] Sistem aktiv — Canlı monitorinq başladı...  (Ctrl+C to stop)")

    alarm_count = 0
    total = 0
    latencies: list[float] = []
    start = time.monotonic()

    try:
        while True:
            t0 = time.monotonic()

            iq = _simulate_iq(rng=rng) if args.simulate else np.asarray(sdr.rx())
            fft = fft_power(iq[:FFT_SIZE])
            feats = extract_features(fft)
            X = pd.DataFrame([[feats[k] for k in FEATURE_NAMES]], columns=FEATURE_NAMES)
            prob = float(model.predict_proba(X)[0][1])

            latency_ms = (time.monotonic() - t0) * 1000.0
            latencies.append(latency_ms)
            total += 1

            if prob >= args.threshold:
                alarm_count += 1
                status = "JAMMING ASKARLANDI"
                print(f"[ALARM]  p={prob:.3f}  rssi={feats['rssi']:6.2f} dB  "
                      f"lat={latency_ms:5.1f}ms")
                append_alarm(args.dashboard, prob, status,
                             feats["rssi"], latency_ms,
                             timestamp=datetime.now())
            else:
                status = "NORMAL"
                print(f"[OK]     p={prob:.3f}  rssi={feats['rssi']:6.2f} dB  "
                      f"lat={latency_ms:5.1f}ms")

            if args.duration and (time.monotonic() - start) >= args.duration:
                break

            sleep_left = args.interval - (time.monotonic() - t0)
            if sleep_left > 0:
                time.sleep(sleep_left)

    except KeyboardInterrupt:
        print("\nStopped by user.")

    if total:
        avg = float(np.mean(latencies))
        p95 = float(np.percentile(latencies, 95))
        print("-" * 50)
        print(f" Samples: {total}    Alarms: {alarm_count} ({alarm_count/total*100:.1f}%)")
        print(f" Latency: avg {avg:.1f} ms,  p95 {p95:.1f} ms   (target < 172 ms)")
        print("-" * 50)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
