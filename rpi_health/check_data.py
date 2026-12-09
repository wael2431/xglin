#!/usr/bin/env python3
"""
check_data.py - sanity check of a telemetry CSV before it is handed over (laptop).

  python3 check_data.py --data telemetry.csv

Checks: schema, sessions, sampling interval, gaps, firmware flag availability, and whether the
DYNAMICS the classes are built from (temperature / memory deltas) actually occur in the data.
"""
import argparse

import numpy as np

from features import INTERVAL_S, WINDOW, build_features, load_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    a = ap.parse_args()
    df = load_data(a.data)
    runs = df["run"].nunique()
    dt = df.groupby("session_id")["timestamp"].diff().dropna()
    print(f"rows: {len(df)} | sessions: {runs} | segments after gap cut: {df['session_id'].nunique()}")
    print(f"interval: median {dt.median():.2f}s (features.INTERVAL_S = {INTERVAL_S}s), max {dt.max():.2f}s")
    print("rows per session:\n" + df.groupby("run").size().to_string())
    print("phases:", df["phase"].value_counts().to_dict())
    thr = df["throttled"]
    print(f"throttled: {'NOT AVAILABLE (empty)' if thr.isna().all() else f'{int((thr == 1).sum())} rows = 1'}")

    f = build_features(df)
    print(f"\nwindows: {len(f)} (window = {WINDOW + 1} samples = {WINDOW * INTERVAL_S:.0f}s)")
    print("dynamics present in the data (share of windows):")
    for name, mask in [("temperature rising  dW_temp_c >= +3", f["dW_temp_c"] >= 3),
                       ("temperature falling dW_temp_c <= -3", f["dW_temp_c"] <= -3),
                       ("memory rising       dW_mem_pct >= +5", f["dW_mem_pct"] >= 5),
                       ("memory falling      dW_mem_pct <= -5", f["dW_mem_pct"] <= -5),
                       ("memory churning     dstd_mem_pct >= 1.5", f["dstd_mem_pct"] >= 1.5),
                       ("clock unstable      dstd_freq_mhz >= 50", f["dstd_freq_mhz"] >= 50)]:
        print(f"  {name:42s} {100 * mask.mean():5.1f} %")
    if runs < 5:
        print(f"\nWARNING: only {runs} sessions - at least 5 are needed for a session-wise split.")
    if abs(dt.median() - INTERVAL_S) > 0.25 * INTERVAL_S:
        print("WARNING: interval differs from features.INTERVAL_S - change one of them.")


if __name__ == "__main__":
    main()
