# radiogrep

RF jamming detection on the 433 MHz ISM band using an **ADALM-Pluto** SDR and a
**Random Forest** classifier trained on five spectral features. Designed to
catch jamming events in under 172 ms and log them to an Excel dashboard.

## Pipeline

```
.bin IQ captures
   |  1_preprocess.py     (chunk into 1024-bin FFT power spectra -> CSV)
   v
FFT-power CSV
   |  2_features.py       (5 features per FFT row: vectorised, chunked)
   v
features_normal.csv  +  features_jamming.csv
   |  3_train_model.py    (Random Forest, 10-fold CV, stratified split)
   v
models/rf_model.pkl  +  models/test_split.npz
   |  4_evaluate.py       (DR / FAR / F1 / AUC, ROC plot, KPI panel)
   v
logs/roc_curve.png  +  logs/dashboard.xlsx
   |  5_realtime.py       (Pluto live capture -> classify -> alarm log)
   v
[OK] / [ALARM] stream + Excel alarm journal
```

## The 5 features (per 1024-bin FFT row)

| Feature             | Meaning                                                |
| ------------------- | ------------------------------------------------------ |
| `mean_energy`       | Average power across the spectrum                      |
| `spectral_flatness` | Wiener entropy: geometric mean / arithmetic mean       |
| `noise_floor`       | 10th percentile of the power spectrum                  |
| `fft_peak`          | Maximum power bin                                      |
| `rssi`              | `10 * log10(mean_energy)` in dB                        |

All defined in [common.py](common.py) — both the training pipeline and the
realtime loop import from there, so they can never drift apart.

## Layout

```
radiogrep/
├── common.py              shared FFT + 5-feature logic
├── 1_preprocess.py        .bin (file or directory) -> FFT-power CSV
├── 2_features.py          FFT CSV -> 5-feature CSV
├── 3_train_model.py       Random Forest + 10-fold CV
├── 4_evaluate.py          KPIs, ROC, feature importance, dashboard refresh
├── 5_realtime.py          Pluto live detection (--simulate for offline test)
├── dashboard.py           openpyxl helper for KPI / alarms / trend chart
├── generate_synth.py      synthetic IQ generator (no hardware needed)
├── requirements.txt
├── data/
│   ├── baseline/          drop your normal .bin captures here
│   └── jamming/           drop your jamming .bin captures here
├── models/                rf_model.pkl + test_split.npz
└── logs/                  roc_curve.png + dashboard.xlsx
```

## Install

```
pip install -r requirements.txt
# Only needed for live SDR capture in 5_realtime.py:
pip install pyadi-iio pylibiio
```

On Windows, also install the official Analog Devices Pluto USB drivers
(`PlutoSDR-M2k-USB-Drivers.exe`). Plug Pluto in via USB; it appears as
`192.168.2.1`. Verify:

```
python -c "import adi; sdr = adi.Pluto('ip:192.168.2.1'); print(sdr.sample_rate)"
```

## Quick start (no hardware)

```
python generate_synth.py --seconds 0.6
python 1_preprocess.py --in data/baseline --out data/baseline_fft.csv
python 1_preprocess.py --in data/jamming  --out data/jamming_fft.csv
python 2_features.py --in data/baseline_fft.csv --out data/features_normal.csv
python 2_features.py --in data/jamming_fft.csv  --out data/features_jamming.csv
python 3_train_model.py
python 4_evaluate.py
python 5_realtime.py --simulate --duration 10
```

## Real Pluto workflow

### 1. Capture training data

Save this as `capture.py`:

```python
import adi, numpy as np, sys, time
label, seconds = sys.argv[1], float(sys.argv[2])
sdr = adi.Pluto("ip:192.168.2.1")
sdr.rx_lo = 433_000_000
sdr.sample_rate = 2_000_000
sdr.rx_rf_bandwidth = 2_000_000
sdr.gain_control_mode_chan0 = "manual"
sdr.rx_hardwaregain_chan0 = 30
sdr.rx_buffer_size = 65536

samples, end = [], time.time() + seconds
while time.time() < end:
    samples.append(np.asarray(sdr.rx(), dtype=np.complex64))
np.concatenate(samples).tofile(f"data/{label}/cap_{int(time.time())}.bin")
```

```
python capture.py baseline 60     # antenna only, no jammer — repeat 5–10x
# turn the jammer on
python capture.py jamming  60     # repeat 5–10x
```

Aim for ~600 normal + ~600 jamming FFT rows after preprocessing.

### 2. Train + evaluate

```
python 1_preprocess.py --in data/baseline --out data/baseline_fft.csv
python 1_preprocess.py --in data/jamming  --out data/jamming_fft.csv
python 2_features.py --in data/baseline_fft.csv --out data/features_normal.csv
python 2_features.py --in data/jamming_fft.csv  --out data/features_jamming.csv
python 3_train_model.py
python 4_evaluate.py
```

### 3. Live detection

```
python 5_realtime.py                          # default: ip:192.168.2.1, 433 MHz
python 5_realtime.py --threshold 0.6
python 5_realtime.py --duration 300           # 5-minute run, then summary
```

Each iteration prints status + latency, alarms append to
`logs/dashboard.xlsx`, and a final summary reports avg / p95 latency vs
the 172 ms target.

## KPI targets

| KPI                | Target  |
| ------------------ | ------- |
| Detection Rate     | > 90 %  |
| False Alarm Rate   | < 5 %   |
| F1                 | > 0.90  |
| AUC                | > 0.95  |
| MTTD (latency p95) | < 172 ms |

## Tuning knobs (in [common.py](common.py))

- `CENTER_FREQ` — RF center frequency (default 433 MHz)
- `SAMPLE_RATE` — IQ sample rate (default 2 MSPS; Pluto: 0.52–61.44 MSPS)
- `RX_GAIN` — RX hardware gain in dB (default 30)
- `FFT_SIZE` — FFT length per sample (default 1024)

## Notes

- `--simulate` in `5_realtime.py` produces synthetic noise + occasional
  CW tones so you can validate the full pipeline without hardware.
- `3_train_model.py` saves the held-out test split next to the model so
  `4_evaluate.py` doesn't have to re-derive it.
- `4_evaluate.py` writes the KPI panel + appends a row to the trend chart
  in `logs/dashboard.xlsx` on every run.
