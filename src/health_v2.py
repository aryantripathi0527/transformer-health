"""
Band-based health detector.

Detector score = how far actual temperature sits ABOVE the predicted P95 upper
band, smoothed over 6 hours. Threshold is calibrated from the detector's own
output on the healthy commissioning window (per-unit). This self-calibration is
why forecast accuracy improvements translate directly to lower false alarms.
"""
import numpy as np, pandas as pd

STEPS_PER_HOUR = 4
SMOOTH_STEPS = 6 * STEPS_PER_HOUR          # 6 h


def band_score(actual, upper):
    return np.maximum(0.0, actual - upper)


def smoothed(score, w=SMOOTH_STEPS):
    return pd.Series(score).rolling(w, min_periods=w).mean().values


def calibrate(healthy_score, k=5.0):
    sm = smoothed(healthy_score)
    sm = sm[~np.isnan(sm)]
    return float(sm.mean() + k * sm.std())


def detect(actual, upper, thr):
    return smoothed(band_score(actual, upper)) > thr
