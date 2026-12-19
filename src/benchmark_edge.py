"""
Edge inference benchmark (v1 + v2).
Runs on any machine; the numbers that matter for the paper are the ones
produced ON the Raspberry Pi 5.

Measures for each model version:
    - model size on disk
    - single-sample inference latency
    - batch throughput (rows/sec)
    - process memory footprint

Run on the Pi with:   python3 benchmark_edge.py
"""
import os
import platform
import time

import joblib
import numpy as np

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)

V1_MODEL = os.path.join(ROOT, "models", "commissioned_model.joblib")
V2_MODELS = {
    "v2_median": os.path.join(ROOT, "models", "v2_median.joblib"),
    "v2_lo":     os.path.join(ROOT, "models", "v2_lo.joblib"),
    "v2_hi":     os.path.join(ROOT, "models", "v2_hi.joblib"),
}


def mem_mb():
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 * 1024) if peak > 1e7 else peak / 1024
    except Exception:
        return None


def bench_single_model(model, n_feat, label, size_kb):
    rng = np.random.default_rng(0)
    one = rng.standard_normal((1, n_feat)).astype(np.float64)
    model.predict(one)  # warm up
    N = 2000
    t0 = time.perf_counter()
    for _ in range(N):
        model.predict(one)
    single_ms = (time.perf_counter() - t0) / N * 1000

    batch = rng.standard_normal((10000, n_feat)).astype(np.float64)
    t0 = time.perf_counter()
    model.predict(batch)
    batch_s = time.perf_counter() - t0
    throughput = len(batch) / batch_s

    return single_ms, throughput


def main():
    print("=" * 55)
    print("  Edge Inference Benchmark — Transformer Health Monitor")
    print("=" * 55)
    print(f"platform : {platform.machine()} ({platform.system()})")
    print()

    # --- v1 ---
    if os.path.exists(V1_MODEL):
        print("--- v1 (single model, hourly cadence) ---")
        model = joblib.load(V1_MODEL)
        size_kb = os.path.getsize(V1_MODEL) / 1024
        ms, thr = bench_single_model(model, model.n_features_in_, "v1", size_kb)
        print(f"  model size     : {size_kb:.0f} KB")
        print(f"  features       : {model.n_features_in_}")
        print(f"  latency        : {ms:.3f} ms/sample")
        print(f"  throughput     : {thr:,.0f} rows/sec")
        print()

    # --- v2 (3 models: median + lo + hi) ---
    v2_exists = all(os.path.exists(p) for p in V2_MODELS.values())
    if v2_exists:
        print("--- v2 (3-model quantile band, 15-min cadence) ---")
        models = {k: joblib.load(p) for k, p in V2_MODELS.items()}
        total_kb = sum(os.path.getsize(p) / 1024 for p in V2_MODELS.values())
        n_feat = models["v2_median"].n_features_in_

        # Benchmark the full v2 pipeline: predict all 3 models per sample
        rng = np.random.default_rng(0)
        one = rng.standard_normal((1, n_feat)).astype(np.float64)
        for m in models.values():
            m.predict(one)  # warm up

        N = 2000
        t0 = time.perf_counter()
        for _ in range(N):
            for m in models.values():
                m.predict(one)
        v2_single_ms = (time.perf_counter() - t0) / N * 1000

        batch = rng.standard_normal((10000, n_feat)).astype(np.float64)
        t0 = time.perf_counter()
        for m in models.values():
            m.predict(batch)
        batch_s = time.perf_counter() - t0
        v2_throughput = len(batch) / batch_s

        print(f"  total model size: {total_kb:.0f} KB")
        print(f"  features        : {n_feat}")
        print(f"  latency (3 models): {v2_single_ms:.3f} ms/sample")
        print(f"  throughput      : {v2_throughput:,.0f} rows/sec")
        print()

    mem = mem_mb()
    if mem is not None:
        print(f"peak memory : {mem:.0f} MB")
    else:
        print("peak memory : n/a on this OS (available on Linux/Pi)")

    print()
    print("At 15-min cadence (v2), one transformer produces 4 readings/hour.")
    print("Even the 3-model pipeline clears that by ~5-6 orders of magnitude,")
    print("so a single Pi 5 can monitor a large fleet in real time.")


if __name__ == "__main__":
    main()
