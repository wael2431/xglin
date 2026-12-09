"""
features.py - SHARED by discover.py, train_xgb.py and infer.py.

The single source of truth for the schema, the window size and the delta features.
Never copy window_features() anywhere else: import it. That is what keeps training and
live inference identical (no train/serve skew).

No thresholds, no class names, no "is this abnormal" logic live here.
"""
import glob
import io
import warnings
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ schema / constants
RAW_FEATURES = ["temp_c", "freq_mhz", "cpu_pct", "mem_pct", "load1", "procs_running"]
INTERVAL_S = 3.0          # sampling interval of the telemetry CSVs (collect.py --interval must match)
WINDOW = 10               # number of deltas per window -> WINDOW+1 samples (10 x 3 s = 30 s)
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
def parse_throttled(v):
    """throttled cell: 0 / 1 / empty. A raw hex register (0x50005) is also accepted (bits 0-3 = now).
    Returns 1.0, 0.0 or nan (unknown)."""
    s = str(v).strip()
    if s in ("", "nan", "None"):
        return np.nan
    if s.lower().startswith("0x"):
        return float((int(s, 16) & 0xF) != 0)
    return float(float(s) != 0)


_flag = parse_throttled


def read_text_any(path):
    """Text of a CSV whatever its encoding: UTF-16 (Windows PowerShell `>` redirection), UTF-8 with or
    without BOM, or a legacy 8-bit encoding."""
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw.decode("utf-8-sig")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _read_csv_any(path):
    import pandas as pd
    return pd.read_csv(io.StringIO(read_text_any(path)), dtype={"throttled": str, "session_id": str})


def _to_seconds(col):
    """timestamp -> float seconds. Accepts epoch seconds or date strings ('2026-12-08 22:39:34')."""
    import pandas as pd
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().all():
        return num.astype(float)
    dt = pd.to_datetime(col, errors="coerce")
    if dt.isna().any():
        raise ValueError("timestamp column is neither numeric nor a parsable date")
    return (dt - pd.Timestamp("1970-01-01")).dt.total_seconds()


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
    df = pd.concat([_read_csv_any(f) for f in files], ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in ["timestamp", "session_id", *RAW_FEATURES] if c not in df]
    if missing:
        raise ValueError(f"missing columns in CSV: {missing}")
    df["timestamp"] = _to_seconds(df["timestamp"])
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
