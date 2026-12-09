#!/usr/bin/env python3
"""
infer.py - STEP 4 (Pi): features.py + model_bundle/  ->  live detection.

  python3 infer.py --bundle model_bundle/                      # live on the Pi
  python3 infer.py --bundle model_bundle/ --log preds.csv      # + log every prediction
  python3 infer.py --bundle model_bundle/ --replay telemetry.csv   # run on a logged CSV
  python3 infer.py --bundle model_bundle/ --simulate --max-steps 300   # laptop, no Pi

Needs only numpy + xgboost + features.py + the bundle (xgb_model.json, meta.json). It never imports
discover.py / train_xgb.py and never reads labels.yaml at runtime: class names and the abnormal set
come from meta.json. (telemetry.py / simulate.py are imported only for --live / --simulate.)

Status per step
  WARMUP  buffer not full yet (first WINDOW+1 samples): no prediction (hard rules still apply)
  OK      nothing abnormal
  WATCH   abnormal this step (P(abnormal classes) >= alert_p) but fewer than `persist` in a row
  ALERT   abnormal for `persist` consecutive steps, OR a hard rule fired

Hard rules are a model-independent backstop (HARD_RULES below, tune them on your data): one genuine
safety limit (absolute temperature), the firmware flag itself, and three DELTA rules.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

from features import (FEATURE_NAMES, INTERVAL_S, RAW_FEATURES, WINDOW, parse_throttled, read_text_any,
                      window_features)

HARD_RULES = {
    "temp_abs_c": 80.0,           # genuine safety limit (soft thermal limit of the SoC)
    "heating_dW_c": 5.0,          # delta: +5 C over the window ...
    "heating_min_temp_c": 65.0,   #        ... while already above 65 C
    "mem_dW_pct": 25.0,           # delta: memory +25 points over the window (fast climb, d1 > 0) ...
    "mem_min_pct": 70.0,          #        ... and already above 70 %
    "freq_dstd_mhz": 100.0,       # delta: clock jumping around ...
    "freq_cpu_pct": 80.0,         #        ... while the CPU is busy ...
    "freq_min_temp_c": 70.0,      #        ... and the SoC is hot (normal governor steps are not an alarm)
}


def hard_rule_reasons(s, throttled, fd, r=HARD_RULES):
    out = []
    if s["temp_c"] >= r["temp_abs_c"]:
        out.append(f"temp {s['temp_c']:.1f}C >= {r['temp_abs_c']}C")
    if throttled == 1:
        out.append("firmware reports under-voltage / throttling now")
    if fd is not None:
        if fd["dW_temp_c"] >= r["heating_dW_c"] and s["temp_c"] >= r["heating_min_temp_c"]:
            out.append(f"heating fast: dW_temp {fd['dW_temp_c']:+.1f}C at {s['temp_c']:.0f}C")
        if fd["dW_mem_pct"] >= r["mem_dW_pct"] and fd["d1_mem_pct"] > 0 and s["mem_pct"] >= r["mem_min_pct"]:
            out.append(f"memory climbing fast: dW_mem {fd['dW_mem_pct']:+.1f} pts at {s['mem_pct']:.0f}%")
        if (fd["dstd_freq_mhz"] >= r["freq_dstd_mhz"] and s["cpu_pct"] >= r["freq_cpu_pct"]
                and s["temp_c"] >= r["freq_min_temp_c"]):
            out.append(f"clock unstable under load while hot: dstd_freq {fd['dstd_freq_mhz']:.0f} MHz")
    return out


class Detector:
    """Rolling buffer -> shared window features -> scaler -> XGBoost predict_proba."""

    def __init__(self, bundle):
        import xgboost as xgb
        self.xgb = xgb
        d = Path(bundle)
        self.meta = m = json.loads((d / "meta.json").read_text())
        if (m["window"], m["interval_s"], m["feature_names"]) != (WINDOW, INTERVAL_S, FEATURE_NAMES):
            sys.exit("ERROR: features.py (window / interval / feature list) differs from the one the model "
                     "was trained with. Copy the same features.py used for training, or retrain.")
        if m.get("xgboost_version", "")[:3] != xgb.__version__[:3]:
            print(f"WARNING: model trained with xgboost {m.get('xgboost_version')}, running {xgb.__version__} "
                  "- if loading fails, train with the same xgboost version as installed on the Pi.")
        self.booster = xgb.Booster()
        self.booster.load_model(str(d / "xgb_model.json"))
        self.classes, self.abnormal = m["classes"], set(m["abnormal_classes"])
        self.abn_idx = [i for i, c in enumerate(self.classes) if c in self.abnormal]
        self.mean, self.scale = np.array(m["scaler_mean"]), np.array(m["scaler_scale"])
        self.buf = deque(maxlen=WINDOW + 1)
        self.streak = 0

    def reset(self):
        self.buf.clear()
        self.streak = 0

    def update(self, s, throttled=None):
        t0 = time.perf_counter()
        self.buf.append([s[n] for n in RAW_FEATURES])
        out = {"status": "WARMUP", "top": None, "proba": None, "risk": 0.0, "reasons": [], "latency_ms": 0.0}
        fd = p = None
        if len(self.buf) == self.buf.maxlen:
            x = window_features(np.array(self.buf))
            fd = dict(zip(FEATURE_NAMES, x))
            xs = ((x - self.mean) / self.scale)[None, :].astype(np.float32)
            p = self.booster.predict(self.xgb.DMatrix(xs))
            p = (np.stack([1 - p, p], axis=1) if p.ndim == 1 else p)[0]
        reasons = hard_rule_reasons(s, throttled, fd)
        if p is not None:
            risk = float(p[self.abn_idx].sum())
            self.streak = self.streak + 1 if risk >= self.meta["alert_p"] else 0
            status = ("ALERT" if reasons or self.streak >= self.meta["persist"] else
                      "WATCH" if self.streak > 0 else "OK")
            out.update(top=self.classes[int(p.argmax())], proba=p, risk=risk)
        else:
            status = "ALERT" if reasons else "WARMUP"
        out.update(status=status, reasons=reasons, latency_ms=1000 * (time.perf_counter() - t0))
        return out


# ------------------------------------------------------------------ sources
def live_source(interval):
    from telemetry import Telemetry, read_throttled          # Pi only
    tele = Telemetry()
    nxt = time.monotonic() + interval
    while True:
        time.sleep(max(0.0, nxt - time.monotonic()))
        nxt += interval
        yield "live", tele.read(), read_throttled()


def replay_source(path, session=None):
    for row in csv.DictReader(io.StringIO(read_text_any(path))):
        if session and row["session_id"] != session:
            continue
        t = parse_throttled(row.get("throttled", ""))
        yield row["session_id"], {n: float(row[n]) for n in RAW_FEATURES}, (None if t != t else int(t))


def sim_source(seed=1):
    from simulate import sim_stream                           # laptop test helper
    for _, s, thr in sim_stream(seed):
        yield "simulated", s, thr


# ------------------------------------------------------------------ run
def fmt(i, s, r, classes):
    probs = " ".join(f"{c[:10]} {p:.2f}" for c, p in zip(classes, r["proba"])) if r["proba"] is not None else "-"
    why = "  <<< " + "; ".join(r["reasons"]) if r["reasons"] else ""
    return (f"[{i * INTERVAL_S:6.0f}s] {r['status']:6s} top={str(r['top']):18s} risk={r['risk']:.2f} | "
            f"T={s['temp_c']:.1f}C f={s['freq_mhz']:.0f}MHz cpu={s['cpu_pct']:.0f}% mem={s['mem_pct']:.1f}% | "
            f"{probs} ({r['latency_ms']:.1f} ms){why}")


def summary(session, first, lat):
    if session is None:
        return
    msg = f"[summary] {session}: " + (", ".join(f"first {k} at {v * INTERVAL_S:.0f}s" for k, v in first.items())
                                       or "no ALERT") + f" | mean latency {np.mean(lat):.2f} ms"
    if "ALERT" in first and "FIRMWARE" in first:
        msg += f" | lead over the firmware flag: {(first['FIRMWARE'] - first['ALERT']) * INTERVAL_S:.0f}s"
    print(msg)


def run(det, source, print_every, log, max_steps):
    logf = open(log, "a", newline="") if log else None
    lw = csv.writer(logf) if logf else None
    if lw and logf.tell() == 0:
        lw.writerow(["time", "status", "top", "risk", *[f"p_{c}" for c in det.classes], "reasons", "latency_ms"])
    cur, first, lat, last, i, total = None, {}, [], None, 0, 0
    try:
        for sid, s, thr in source:
            if max_steps and total >= max_steps:
                break
            if sid != cur:                                   # new session -> new buffer
                summary(cur, first, lat)
                det.reset()
                cur, first, lat, last, i = sid, {}, [], None, 0
            r = det.update(s, thr)
            if r["status"] == "ALERT":
                first.setdefault("ALERT", i)
            if thr == 1:
                first.setdefault("FIRMWARE", i)
            if r["proba"] is not None:
                lat.append(r["latency_ms"])
            if lw:
                lw.writerow([round(time.time(), 1), r["status"], r["top"], round(r["risk"], 3),
                             *(np.round(r["proba"], 3) if r["proba"] is not None else [""] * len(det.classes)),
                             "; ".join(r["reasons"]), round(r["latency_ms"], 2)])
                logf.flush()
            if r["status"] != last or i % print_every == 0:
                print(fmt(i, s, r, det.classes))
            last, i, total = r["status"], i + 1, total + 1
    except KeyboardInterrupt:
        print("\n[infer] stopped")
    finally:
        summary(cur, first, lat or [0.0])
        if logf:
            logf.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--bundle", default="model_bundle")
    ap.add_argument("--interval", type=float, default=INTERVAL_S, help="live sampling interval (= features.INTERVAL_S)")
    ap.add_argument("--print-every", type=int, default=10)
    ap.add_argument("--log", default=None)
    ap.add_argument("--replay", default=None, help="telemetry CSV instead of live sensors")
    ap.add_argument("--session", default=None, help="replay only this session_id")
    ap.add_argument("--simulate", action="store_true", help="synthetic stream (laptop, no Pi)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--labels", default="labels.yaml", help="verify its sha256 against meta.json if the file exists")
    ap.add_argument("--force", action="store_true", help="continue even if labels.yaml does not match the bundle")
    a = ap.parse_args()

    det = Detector(a.bundle)
    lp = Path(a.labels)
    if lp.is_file() and hashlib.sha256(lp.read_bytes()).hexdigest() != det.meta["labels_sha256"]:
        msg = f"{lp} does not match the labels.yaml the model was trained with (hash differs)."
        if not a.force:
            sys.exit(f"ERROR: {msg} Retrain, restore the file, or pass --force.")
        print(f"WARNING: {msg}")
    print(f"[infer] classes={det.classes} abnormal={sorted(det.abnormal)} window={WINDOW + 1} samples "
          f"({WINDOW * INTERVAL_S:.0f}s)")
    if a.replay:
        src = replay_source(a.replay, a.session)
    elif a.simulate:
        src = sim_source()
    else:
        try:
            from telemetry import Telemetry
            Telemetry().read()
        except (FileNotFoundError, ImportError) as e:
            sys.exit(f"Cannot read the Pi sensors ({e}). Not on a Raspberry Pi? Use --replay file.csv or --simulate.")
        src = live_source(a.interval)
    run(det, src, a.print_every, a.log, a.max_steps)


if __name__ == "__main__":
    main()
