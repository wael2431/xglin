"""
features.py - SHARED by discover.py, train_xgb.py and infer.py.

The single source of truth for the schema, the window size and the delta features.
Never copy window_features() anywhere else: import it. That is what keeps training and
live inference identical (no train/serve skew).

No thresholds, no class names, no "is this abnormal" logic live here.
"""
import glob
import warnings
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ schema / constants
RAW_FEATURES = ["temp_c", "freq_mhz", "cpu_pct", "mem_pct", "load1", "procs_running"]
INTERVAL_S = 2.0          # sampling interval of telemetry.csv (collect.py --interval must match)
WINDOW = 15               # number of deltas per window -> WINDOW+1 samples (15 x 2 s = 30 s)
SEED = 42
GAP_FACTOR = 3            # a time gap > GAP_FACTOR * INTERVAL_S cuts a session into segments

FEATURE_NAMES = (
    list(RAW_FEATURES)                          # current value
    + [f"d1_{n}" for n in RAW_FEATURES]         # last first-difference
    + [f"dW_{n}" for n in RAW_FEATURES]         # change over the whole window
    + [f"dstd_{n}" for n in RAW_FEATURES]       # std of the first differences in the window
)                                               # 24 features


def window_features(w):
    """w: (..., WINDOW+1, n_raw) oldest -> newest.  Returns (..., 4 * n_raw).
    Same function for one live window (training-free Pi) and for a whole batch (laptop)."""
    w = np.asarray(w, dtype=float)
    return np.concatenate([
        w[..., -1, :],
        w[..., -1, :] - w[..., -2, :],
        w[..., -1, :] - w[..., 0, :],
        np.diff(w, axis=-2).std(axis=-2),
    ], axis=-1)


# ------------------------------------------------------------------ CSV loading (laptop)
def _flag(v):
    """throttled column: 0 / 1 / empty. A raw hex register (0x50005) is also accepted."""
    s = str(v).strip()
    if s in ("", "nan", "None"):
        return np.nan
    if s.lower().startswith("0x"):
        return float((int(s, 16) & 0xF) != 0)
    return float(float(s) != 0)


def load_data(paths):
    """Read one or more telemetry CSV files / globs, validate the schema, sort, and cut sessions
    at sampling gaps (a window must never span a gap)."""
    import pandas as pd
    files = []
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        hits = sorted(glob.glob(str(p)))
        files += hits if hits else ([str(p)] if Path(p).is_file() else [])
    if not files:
        raise FileNotFoundError(f"no CSV found for {paths}")
    df = pd.concat([pd.read_csv(f, dtype={"throttled": str, "session_id": str}) for f in files],
                   ignore_index=True)
    missing = [c for c in ["timestamp", "session_id", *RAW_FEATURES] if c not in df]
    if missing:
        raise ValueError(f"missing columns in CSV: {missing}")
    if "phase" not in df:
        df["phase"] = "natural"
    df["throttled"] = df["throttled"].map(_flag) if "throttled" in df else np.nan
    df = df.dropna(subset=RAW_FEATURES).sort_values(["session_id", "timestamp"], kind="stable")
    dt = df.groupby("session_id")["timestamp"].diff()
    med = float(dt.median())
    if abs(med - INTERVAL_S) > 0.25 * INTERVAL_S:
        warnings.warn(f"median sampling interval is {med:.2f}s but features.INTERVAL_S = {INTERVAL_S}s "
                      "-> windows do not cover the intended time span")
    df["run"] = df["session_id"]
    seg = (dt > GAP_FACTOR * INTERVAL_S).groupby(df["session_id"]).cumsum().astype(int)
    df["session_id"] = np.where(seg > 0, df["session_id"] + "#" + seg.astype(str), df["session_id"])
    return df.reset_index(drop=True)


def build_features(df):
    """Sliding windows (stride 1) per session -> one row per window:
    meta (session_id, run, timestamp, phase, throttled) + the 24 features.
    The first WINDOW samples of each session are the warm-up and produce no row."""
    import pandas as pd
    from numpy.lib.stride_tricks import sliding_window_view
    parts = []
    for _, g in df.groupby("session_id", sort=False):
        x = g[RAW_FEATURES].to_numpy(float)
        if len(x) < WINDOW + 1:
            continue
        w = sliding_window_view(x, WINDOW + 1, axis=0).transpose(0, 2, 1)   # (n-W, W+1, n_raw)
        feats = pd.DataFrame(window_features(w), columns=FEATURE_NAMES)
        meta = g.iloc[WINDOW:][["session_id", "run", "timestamp", "phase", "throttled"]].reset_index(drop=True)
        parts.append(pd.concat([meta, feats], axis=1))
    if not parts:
        raise ValueError(f"no session has at least {WINDOW + 1} samples")
    return pd.concat(parts, ignore_index=True)
