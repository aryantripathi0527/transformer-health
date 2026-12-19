"""
Full fault-suite evaluation for the v2 (15-min, banded) model.
Writes results/fault_suite_v2.csv and results/health_demo_v2.png.
"""
import os
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_v2 import build_features, load_unit, xy, STEPS_PER_HOUR
from faults import FAULTS
import health_v2 as H

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")
TGT = "ETTm2.csv"
COMM = 1500 * STEPS_PER_HOUR
FAULT_START = 32000           # equivalent to hour 8000 in hourly units
SETTLE = 400 * STEPS_PER_HOUR


def main():
    os.makedirs(RESULTS, exist_ok=True)
    med = joblib.load(os.path.join(MODELS, "v2_median.joblib"))
    hi = joblib.load(os.path.join(MODELS, "v2_hi.joblib"))
    lo = joblib.load(os.path.join(MODELS, "v2_lo.joblib"))

    tgt = build_features(load_unit(os.path.join(DATA, TGT)))
    X, y = xy(tgt)
    upper = hi.predict(X); lower = lo.predict(X); pred = med.predict(X)

    # per-unit threshold from healthy commissioning window
    healthy_score = H.band_score(y[:COMM], upper[:COMM])
    thr = H.calibrate(healthy_score, k=10.0)   # matches v1 false-alarm rate (~1%)

    rows = []
    for name, fn in FAULTS.items():
        # fault magnitudes are in degC regardless of cadence, so reuse the same shapes
        y_f = fn(y.copy(), FAULT_START,
                 **({"width": 300 * STEPS_PER_HOUR} if name in {"ramp", "cooling_loss"} else {}),
                 **({"width": 500 * STEPS_PER_HOUR} if name == "overload" else {}))
        flag = H.detect(y_f, upper, thr)
        active = (slice(FAULT_START + SETTLE, FAULT_START + 500 * STEPS_PER_HOUR)
                  if name == "overload" else slice(FAULT_START + SETTLE, len(y_f)))
        det = 100 * np.nanmean(flag[active])
        fa = 100 * np.nanmean(flag[1000:FAULT_START])
        after = np.where(flag[FAULT_START:])[0]
        ttd_h = after[0] / STEPS_PER_HOUR if len(after) else -1
        rows.append(dict(fault=name, detection_pct=round(det, 1),
                         false_alarm_pct=round(fa, 2),
                         time_to_detect_h=round(ttd_h, 1)))

    df = pd.DataFrame(rows)[["fault", "detection_pct", "false_alarm_pct", "time_to_detect_h"]]
    df.to_csv(os.path.join(RESULTS, "fault_suite_v2.csv"), index=False)
    print(f"v2 threshold (per-unit): {thr:.3f} degC-h")
    print(df.to_string(index=False))

    # demo figure: band + actual with cooling-loss fault
    y_f = FAULTS["cooling_loss"](y.copy(), FAULT_START, width=300 * STEPS_PER_HOUR)
    t = np.arange(len(y)) / STEPS_PER_HOUR          # x-axis in hours
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    s = slice(max(0, FAULT_START - 2000 * STEPS_PER_HOUR), FAULT_START + 3000 * STEPS_PER_HOUR)
    ax[0].fill_between(t[s], lower[s], upper[s], color="tab:orange", alpha=0.25, label="normal band (P5-P95)")
    ax[0].plot(t[s], pred[s], color="tab:orange", lw=0.6, label="predicted median")
    ax[0].plot(t[s], y_f[s], color="tab:blue", lw=0.5, label="actual (faulted)")
    ax[0].axvline(FAULT_START / STEPS_PER_HOUR, color="k", ls="--", lw=0.8)
    ax[0].set_ylabel("Oil temp (degC)"); ax[0].legend(loc="upper left", fontsize=8)
    ax[0].set_title("v2: 15-min cadence + adaptive normal band — cooling-loss on same-variant unit")
    score = H.smoothed(H.band_score(y_f, upper))
    ax[1].plot(t, score, color="tab:red", lw=0.8, label="health score (above-band, 6h smoothed)")
    ax[1].axhline(thr, color="k", ls=":", lw=0.8, label="threshold")
    ax[1].axvline(FAULT_START / STEPS_PER_HOUR, color="k", ls="--", lw=0.8)
    ax[1].set_xlim(t[s.start], t[s.stop - 1])
    ax[1].set_ylabel("Health score (degC)"); ax[1].set_xlabel("hour")
    ax[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "health_demo_v2.png"), dpi=130)
    print("saved results/fault_suite_v2.csv and results/health_demo_v2.png")


if __name__ == "__main__":
    main()
