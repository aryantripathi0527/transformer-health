"""
Upgraded training: 15-min cadence + commissioned median model + P5/P95 quantile
band models. Three joblib files end up in models/.
"""
import json, os
import joblib, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from data_v2 import FEATURES, build_features, load_unit, xy, STEPS_PER_HOUR

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")

REF = "ETTm1.csv"; TGT = "ETTm2.csv"
COMM = 1500 * STEPS_PER_HOUR          # ~2 months in 15-min steps
TRAIN_FRAC = 0.7


def _mk(q=None):
    kw = dict(max_iter=500, max_depth=7, learning_rate=0.05, random_state=0)
    if q is not None:
        kw.update(loss="quantile", quantile=q)
    return HistGradientBoostingRegressor(**kw)


def main():
    os.makedirs(MODELS, exist_ok=True)
    ref = build_features(load_unit(os.path.join(DATA, REF)))
    tgt = build_features(load_unit(os.path.join(DATA, TGT)))
    Xr, yr = xy(ref); Xt, yt = xy(tgt)
    cut = int(len(Xr) * TRAIN_FRAC)
    Xc = np.vstack([Xr[:cut], Xt[:COMM]])
    yc = np.concatenate([yr[:cut], yt[:COMM]])

    med = _mk().fit(Xc, yc)
    lo = _mk(0.05).fit(Xc, yc)
    hi = _mk(0.95).fit(Xc, yc)

    joblib.dump(med, os.path.join(MODELS, "v2_median.joblib"))
    joblib.dump(lo, os.path.join(MODELS, "v2_lo.joblib"))
    joblib.dump(hi, os.path.join(MODELS, "v2_hi.joblib"))

    mae = np.mean(np.abs(yt[COMM:] - med.predict(Xt[COMM:])))
    cov = np.mean((yt[COMM:] >= lo.predict(Xt[COMM:])) & (yt[COMM:] <= hi.predict(Xt[COMM:]))) * 100
    import sklearn
    with open(os.path.join(MODELS, "v2_meta.json"), "w") as f:
        json.dump(dict(features=FEATURES, cadence_min=15, commission_hours=COMM // STEPS_PER_HOUR,
                       sklearn_version=sklearn.__version__), f, indent=2)
    print(f"v2 commissioned median MAE: {mae:.3f} degC")
    print(f"v2 normal-band coverage (target healthy): {cov:.1f}% (nominal 90%)")
    print("models saved: v2_median.joblib, v2_lo.joblib, v2_hi.joblib")


if __name__ == "__main__":
    main()
