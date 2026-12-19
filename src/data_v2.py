"""
Upgraded feature engineering for 15-minute ETT data.

Cadence is 15 min, so lags are expressed in 15-min steps:
    1,2,3,4  -> last hour
    96       -> same time yesterday (24h)
Adds load dynamics (rolling mean + 1h delta) on top of thermal state and season.
"""
import numpy as np
import pandas as pd

LOAD = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
OT_LAGS = [1, 2, 3, 4, 96]
STEPS_PER_HOUR = 4
DAY = 96

FEATURES = (
    [f"OT_lag{L}" for L in OT_LAGS]
    + ["OT_roll_1h", "OT_roll_6h"]
    + LOAD
    + [f"{c}_roll_1h" for c in LOAD]
    + [f"{c}_delta_1h" for c in LOAD]
    + ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy().reset_index(drop=True)
    for L in OT_LAGS:
        d[f"OT_lag{L}"] = d["OT"].shift(L)
    d["OT_roll_1h"] = d["OT"].shift(1).rolling(4).mean()
    d["OT_roll_6h"] = d["OT"].shift(1).rolling(24).mean()
    for c in LOAD:
        d[f"{c}_roll_1h"] = d[c].shift(1).rolling(4).mean()
        d[f"{c}_delta_1h"] = d[c] - d[c].shift(4)
    h = d["date"].dt.hour + d["date"].dt.minute / 60.0
    doy = d["date"].dt.dayofyear
    d["hour_sin"] = np.sin(2 * np.pi * h / 24)
    d["hour_cos"] = np.cos(2 * np.pi * h / 24)
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365)
    return d.dropna().reset_index(drop=True)


def load_unit(path):
    return pd.read_csv(path, parse_dates=["date"])


def xy(df):
    return df[FEATURES].values, df["OT"].values
