# Edge-AI Transformer Health Monitoring System

Real-time thermal health monitoring for power transformers using Gradient Boosting with quantile regression, deployed on Raspberry Pi 5.

## Overview

This system learns the normal thermal behavior of a transformer during a commissioning period, then continuously monitors oil temperature to detect anomalies — overheating, cooling loss, overload transients, and step faults. Instead of a fixed threshold, it uses an **adaptive normal band** (P5–P95 quantile regression) that adjusts to operating conditions.

## Key Features

- **Adaptive Anomaly Detection** — Quantile regression predicts a dynamic normal temperature band per operating condition
- **3 Gradient Boosting Models** — Median predictor + P5 (lower bound) + P95 (upper bound) for 90% coverage band
- **15-Minute Cadence** — Uses high-resolution data for faster fault detection
- **Fleet Architecture** — Train on a reference transformer, commission on a same-variant target unit
- **Edge Deployment** — Runs on Raspberry Pi 5 with no cloud dependency
- **Fault Detection** — Detects step faults, ramp faults, cooling loss, and overload transients

## Results

| Metric | Value |
|---|---|
| Forecast MAE (commissioned) | 0.27 °C |
| Normal-band coverage (healthy data) | 92.1% (nominal 90%) |
| Step fault detection | 100% |
| Ramp fault detection / time-to-detect | 100% / 12 h |
| Cooling-loss detection / time-to-detect | 100% / 12 h |
| Overload (transient) detection | 64% |
| False-alarm rate | ~1% |

## Architecture

```
Reference Transformer (ETTm1)     Target Transformer (ETTm2)
        |                                   |
   Training data (70%)              Commissioning data (1500 h)
        |                                   |
        +--- Combined training set ---------+
                      |
        +-------------+-------------+
        |             |             |
   Median Model   P5 Model     P95 Model
   (GBR)         (Quantile)   (Quantile)
                      |
              Adaptive Normal Band
                      |
              Anomaly Detector
         (band-score, 6h smoothing,
          per-unit self-calibration)
```

## Tech Stack

- **ML Framework:** scikit-learn (HistGradientBoostingRegressor)
- **Data Processing:** pandas, NumPy
- **Visualization:** Matplotlib
- **Model Serialization:** joblib
- **Hardware:** Raspberry Pi 5 (4/8 GB)
- **Dataset:** ETT (Electricity Transformer Temperature) — real transformer sensor data

## Project Structure

```
transformer_health/
├── src/
│   ├── data_v2.py          # Feature engineering (15-min cadence, load dynamics)
│   ├── train_v2.py         # Train median + quantile band models
│   ├── health_v2.py        # Band-score anomaly detector with self-calibration
│   ├── evaluate_v2.py      # Fault injection suite + demo figure generation
│   └── benchmark_edge.py   # Pi 5 inference latency benchmark
├── data/
│   ├── ETTm1.csv           # Reference unit (15-min readings)
│   └── ETTm2.csv           # Target unit (15-min readings)
├── models/
│   └── v2_meta.json        # Model metadata and feature list
├── results/
│   ├── health_demo_v2.png  # Visualization of anomaly detection
│   └── fault_suite_v2.csv  # Fault detection benchmark results
├── requirements.txt
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/Edge-AI-Transformer-Health-Monitoring.git
cd Edge-AI-Transformer-Health-Monitoring

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Train the models
```bash
cd src
python3 train_v2.py
```
Output:
```
v2 commissioned median MAE: 0.269 degC
v2 normal-band coverage (target healthy): 92.1% (nominal 90%)
models saved: v2_median.joblib, v2_lo.joblib, v2_hi.joblib
```

### Run evaluation with fault injection
```bash
python3 evaluate_v2.py
```
Generates `results/health_demo_v2.png` and `results/fault_suite_v2.csv`.

### Benchmark on Raspberry Pi 5
```bash
python3 benchmark_edge.py
```

## How It Works

1. **Feature Engineering** — From raw 15-min sensor data, derive: lagged OT values (1–4 steps, 24h), rolling means (1h, 6h), load factor rolling means and 1h deltas, seasonal encoders (hour, day-of-year)

2. **Training** — Three HistGradientBoosting models are trained on combined reference + commissioning data:
   - Median model (standard regression)
   - P5 model (quantile=0.05) — lower bound
   - P95 model (quantile=0.95) — upper bound

3. **Detection** — For each new reading, the detector computes how far the actual temperature is above the P95 band. This "band score" is smoothed over 6 hours and compared against a self-calibrated threshold (k=10 × commissioning std).

4. **Fault Types Detected:**
   - **Step fault** — Sudden temperature jump (e.g., internal short)
   - **Ramp fault** — Gradual temperature rise (e.g., insulation degradation)
   - **Cooling loss** — Sustained deviation from normal (e.g., fan/pump failure)
   - **Overload transient** — Brief temperature spike from load surge

## Limitations

- Faults are synthetically injected; real-world validation requires labeled fault datasets
- Oil temperature is used as a proxy for hot-spot winding temperature
- Single-variable monitoring; production systems would add DGA, load current, ambient temperature

## Hardware Requirements

- Raspberry Pi 5 (4 GB+ RAM recommended)
- Temperature sensor (for real deployment) or CSV data input
- Optional: Display for local dashboard

## License

MIT