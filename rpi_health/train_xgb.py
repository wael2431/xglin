#!/usr/bin/env python3
"""
train_xgb.py - STEP 3 (laptop): clusters/ + labels.yaml  ->  model_bundle/

  python3 train_xgb.py --data "telemetry/*.csv" --clusters clusters/ --labels labels.yaml --out model_bundle/

What it does
  1. loads clusters/assignments.* and labels.yaml and VALIDATES them first (see below)
  2. rebuilds the window features with features.py and joins the cluster id on (session_id, timestamp)
  3. cluster id -> class name (from labels.yaml; clusters sharing a name are merged into one class)
  4. splits by WHOLE sessions (>= 4 sessions; the split is chosen so every class is in train and,
     where possible, in test) or by a chronological block with a gap if there are fewer
  5. scaler on TRAIN only, XGBoost with balanced sample weights (shallow trees, early stopping on
     held-out train sessions keeps the model small)
  6. evaluation report: classification report, confusion matrix, feature importance, and the
     check "recall > 0 for every abnormal class"
  7. exports model_bundle/ (xgb_model.json, meta.json incl. labels.yaml sha256, labels_used.yaml)

What it does NOT do: clustering, naming, or deciding what is abnormal. Those come from labels.yaml.
It exits non-zero (and says why) if labels.yaml is missing, has a cluster id missing, has a TODO
name, has a non-boolean `abnormal`, or marks a class abnormal without notes.

--horizon-s N  (default 0) labels each window with the class N seconds AHEAD, so the model predicts
               instead of echoing the current window; adds a persistence baseline and the lead time
               before each abnormal onset to the report.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features import (FEATURE_NAMES, INTERVAL_S, RAW_FEATURES, SEED, WINDOW, build_features,
                      load_data)

XGB_ROUNDS = 200
XGB_DEPTH = 4
PERSIST = 3           # infer.py: consecutive abnormal steps before ALERT
ALERT_P = 0.5         # infer.py: P(abnormal classes) at which a step counts as abnormal
LEAD_LOOKBACK_S = 120
REPORT = []


def say(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    REPORT.append(text)


# ------------------------------------------------------------------ inputs and their validation
def load_assignments(cdir):
    p = Path(cdir)
    for name, reader in (("assignments.parquet", pd.read_parquet), ("assignments.csv", pd.read_csv)):
        if (p / name).is_file():
            return reader(p / name)
    sys.exit(f"ERROR: no assignments.parquet / assignments.csv in {p}/ - run discover.py first.")


def read_labels(path, cluster_ids):
    """Strict validation: nothing is guessed, nothing is auto-named."""
    import yaml
    p = Path(path)
    if not p.is_file():
        sys.exit(f"ERROR: {p} not found. Write it BY HAND after reading clusters/profiles.csv "
                 f"(start from clusters/labels_skeleton.yaml).")
    raw = yaml.safe_load(p.read_text()) or {}
    if not isinstance(raw, dict):
        sys.exit(f"ERROR: {p} must map cluster ids to {{name, abnormal, notes}}.")
    labels, errors = {}, []
    for key, v in raw.items():
        try:
            cid = int(key)
        except (TypeError, ValueError):
            errors.append(f"key {key!r} is not a cluster id")
            continue
        if not isinstance(v, dict):
            errors.append(f"cluster {cid}: entry must be a mapping")
            continue
        name, abn, notes = str(v.get("name", "")).strip(), v.get("abnormal"), str(v.get("notes", "") or "").strip()
        if not name or name.upper() == "TODO":
            errors.append(f"cluster {cid}: name is empty / TODO")
        if not isinstance(abn, bool):
            errors.append(f"cluster {cid}: `abnormal` must be true or false (got {abn!r})")
        if abn is True and not notes:
            errors.append(f"cluster {cid} ({name}): abnormal: true requires `notes` "
                          "(which delta column of profiles.csv justifies it)")
        labels[cid] = {"name": name, "abnormal": abn, "notes": notes}
    missing = sorted(set(int(c) for c in cluster_ids) - set(labels))
    if missing:
        errors.insert(0, f"no entry for cluster id(s) {missing}")
    by_name = {}
    for cid, v in labels.items():
        by_name.setdefault(v["name"], set()).add(v["abnormal"])
    for name, flags in by_name.items():
        if len(flags) > 1:
            errors.append(f"class '{name}' is abnormal for some clusters and not for others")
    if errors:
        sys.exit(f"ERROR in {p}:\n  - " + "\n  - ".join(errors))
    extra = sorted(set(labels) - set(int(c) for c in cluster_ids))
    if extra:
        print(f"WARNING: {p} has entries for cluster ids that do not exist in clusters/: {extra}")
    return labels, hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ split
def pick_run_split(d, col, frac, seed0=SEED, tries=300):
    """Choose test sessions so that every class is in train and as many as possible are in test."""
    runs = np.array(sorted(d["run"].unique()))
    classes = set(d[col])
    n_test = max(1, round(frac * len(runs)))
    best = None
    for s in range(seed0, seed0 + tries):
        test = set(np.random.default_rng(s).permutation(runs)[:n_test])
        m = d["run"].isin(test)
        score = (set(d.loc[~m, col]) == classes, len(set(d.loc[m, col])))
        if best is None or score > best[0]:
            best = (score, test)
        if score == (True, len(classes)):
            break
    return best[1]


def split(d, test_frac, gap):
    """Boolean masks (train, test)."""
    if d["run"].nunique() >= 4:
        test_runs = pick_run_split(d, "label", test_frac)
        te = d["run"].isin(test_runs).to_numpy()
        return ~te, te
    say(f"NOTE: only {d['run'].nunique()} sessions -> chronological block split with a {gap}-window gap")
    tr, te = np.zeros(len(d), bool), np.zeros(len(d), bool)
    for _, idx in d.groupby("session_id").indices.items():
        cut = int(len(idx) * (1 - test_frac))
        tr[idx[:cut]] = True
        te[idx[cut + gap:]] = True
    return tr, te


# ------------------------------------------------------------------ model
def fit_xgb(Xtr, ytr, Xva=None, yva=None, seed=SEED):
    import xgboost as xgb
    from sklearn.utils.class_weight import compute_sample_weight
    kw, fit_kw = {}, {}
    if Xva is not None and len(Xva) >= 50 and len(set(yva)) >= 2:
        kw["early_stopping_rounds"] = 20
        fit_kw["eval_set"] = [(Xva, yva)]
    clf = xgb.XGBClassifier(n_estimators=XGB_ROUNDS, max_depth=XGB_DEPTH, learning_rate=0.25,
                            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                            n_jobs=2, random_state=seed, **kw)
    clf.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr), verbose=False, **fit_kw)
    best = getattr(clf, "best_iteration", None) if kw else None
    say(f"XGBoost rounds kept: {best + 1 if best is not None else XGB_ROUNDS} "
        f"(max {XGB_ROUNDS}, depth {XGB_DEPTH}, tree_method=hist)")
    return clf, best


def lead_times(d, proba, ci, current, interval, thr=0.5, min_gap=15):
    """Seconds between the first (sustained) P(class) >= thr and the onset of `class` as seen in the
    CURRENT window class. None = not predicted before the onset."""
    out, lookback = [], int(LEAD_LOOKBACK_S / interval)
    for _, g in d.groupby("session_id"):
        is_c = (g["cur"].to_numpy() == current)
        alert = proba[g.index.to_numpy(), ci] >= thr
        for o in np.flatnonzero(is_c):
            if is_c[max(0, o - min_gap):o].any():
                continue
            lead = None
            for e in range(max(0, o - lookback), o + 1):
                if alert[e] and alert[e:o + 1].mean() >= 0.8:
                    lead = (o - e) * interval
                    break
            out.append(lead)
    return out


def evaluate(clf, classes, abnormal, X, d, horizon_s, strict):
    from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
    proba = clf.predict_proba(X)
    y = np.array([classes.index(c) for c in d["label"]])
    pred = proba.argmax(1)
    idx = list(range(len(classes)))
    say("\n### Classification report (held-out sessions)\n")
    say(classification_report(y, pred, labels=idx, target_names=classes, zero_division=0))
    cm = confusion_matrix(y, pred, labels=idx)
    say("### Confusion matrix (rows = true, cols = predicted)\n")
    say(pd.DataFrame(cm, index=classes, columns=classes).to_string())

    _, rec, _, sup = precision_recall_fscore_support(y, pred, labels=idx, zero_division=0)
    say("\n### Check: recall > 0 on every abnormal class\n")
    failed = False
    for c in abnormal:
        i = classes.index(c)
        ok = sup[i] > 0 and rec[i] > 0
        failed |= not ok
        say(f"  {'PASS' if ok else 'FAIL'}  {c}: recall={rec[i]:.2f} on {int(sup[i])} test windows"
            + ("  (class absent from the test sessions)" if sup[i] == 0 else ""))
    if failed and strict:
        sys.exit("FAIL: an abnormal class has no recall on held-out sessions (--strict).")

    if horizon_s > 0:
        cur = d["cur"].map(lambda c: classes.index(c) if c in classes else -1).to_numpy()
        ok = cur >= 0
        say(f"\n### Predictive value (label = class {horizon_s:.0f}s ahead)\n")
        say(f"macro-F1 model {f1_score(y, pred, average='macro', zero_division=0):.3f} | persistence baseline "
            f"(class now = class ahead) {f1_score(y[ok], cur[ok], average='macro', zero_division=0):.3f}")
        tr = ok & (cur != y)
        if tr.any():
            say(f"transition windows: {int(tr.sum())} | model accuracy on them {(pred[tr] == y[tr]).mean():.3f} "
                "| persistence 0.000 by definition")
        rows = []
        for c in abnormal:
            L = lead_times(d, proba, classes.index(c), c, INTERVAL_S)
            det = [x for x in L if x is not None]
            rows.append({"abnormal class": c, "onsets": len(L), "predicted before onset": len(det),
                         "median lead (s)": float(np.median(det)) if det else np.nan})
        say("\n### Lead time before each abnormal onset (alert = P(class) >= 0.5)\n")
        say(pd.DataFrame(rows).to_string(index=False))
    return proba, pred, cm


def importance(clf, top=15):
    gain = clf.get_booster().get_score(importance_type="gain")
    s = pd.Series({FEATURE_NAMES[int(k[1:])]: v for k, v in gain.items()}).sort_values(ascending=False)
    return (100 * s / s.sum()).round(2).head(top)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--clusters", default="clusters")
    ap.add_argument("--labels", default="labels.yaml")
    ap.add_argument("--out", default="model_bundle")
    ap.add_argument("--horizon-s", type=float, default=0.0)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--strict", action="store_true", help="exit non-zero if an abnormal class has no recall")
    a = ap.parse_args()

    # 1. validate the human decisions BEFORE doing any work
    assign = load_assignments(a.clusters)
    labels, sha = read_labels(a.labels, assign["cluster"].unique())

    # 2. features + cluster ids
    feat = build_features(load_data(a.data))
    d = feat.merge(assign[["session_id", "timestamp", "cluster"]], on=["session_id", "timestamp"], how="inner")
    if len(d) != len(feat):
        sys.exit(f"ERROR: {len(feat)} windows but only {len(d)} matched clusters/ - the data differs from "
                 "what discover.py saw (or features.WINDOW changed). Re-run discover.py.")
    d = d.sort_values(["session_id", "timestamp"], kind="stable").reset_index(drop=True)

    # 3. class per window, optional look-ahead
    d["cur"] = d["cluster"].map(lambda c: labels[int(c)]["name"])
    h = int(round(a.horizon_s / INTERVAL_S))
    d["label"] = d.groupby("session_id")["cur"].shift(-h) if h else d["cur"]
    d = d[d["label"].notna()].reset_index(drop=True)
    abnormal_all = sorted({v["name"] for v in labels.values() if v["abnormal"]})
    say(f"# train_xgb report\n\n{len(d)} windows from {d['run'].nunique()} sessions | labels.yaml sha256 {sha[:12]} "
        f"| horizon {a.horizon_s:.0f}s ({h} windows)")
    say("\n### Cluster -> class (from labels.yaml)\n")
    say(pd.DataFrame([{"cluster": c, "class": v["name"], "abnormal": v["abnormal"], "notes": v["notes"]}
                      for c, v in sorted(labels.items())]).to_string(index=False))

    # 4. split, scaler on train only
    tr, te = split(d, a.test_frac, WINDOW + h)
    dtr, dte = d[tr].reset_index(drop=True), d[te].reset_index(drop=True)
    classes = [c for c in sorted(set(d["label"])) if c in set(dtr["label"])]
    dropped = set(d["label"]) - set(classes)
    if dropped:
        say(f"WARNING: classes {sorted(dropped)} have no training windows and are dropped")
    dte = dte[dte["label"].isin(classes)].reset_index(drop=True)
    abnormal = [c for c in abnormal_all if c in classes]
    if len(classes) < 2:
        sys.exit(f"ERROR: only {classes} in the training sessions - need more diverse data.")
    say("\n### Windows per class\n")
    say(pd.DataFrame({"train": dtr["label"].value_counts(), "test": dte["label"].value_counts()})
        .reindex(classes).fillna(0).astype(int).to_string())
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(dtr[FEATURE_NAMES].to_numpy())
    Xtr = scaler.transform(dtr[FEATURE_NAMES].to_numpy()).astype(np.float32)
    Xte = scaler.transform(dte[FEATURE_NAMES].to_numpy()).astype(np.float32)
    ytr = np.array([classes.index(c) for c in dtr["label"]])

    # 5. XGBoost (early stopping on held-out TRAIN sessions)
    Xva = yva = None
    if dtr["run"].nunique() >= 5:
        vr = pick_run_split(dtr, "label", 0.2, SEED + 1)
        m = dtr["run"].isin(vr).to_numpy()
        if set(dtr.loc[m, "label"]) <= set(classes):
            Xva, yva = Xtr[m], ytr[m]
            Xtr, ytr = Xtr[~m], ytr[~m]
    clf, best = fit_xgb(Xtr, ytr, Xva, yva)

    # 6. evaluation
    proba, pred, cm = evaluate(clf, classes, abnormal, Xte, dte, a.horizon_s, a.strict)
    imp = importance(clf)
    say("\n### Feature importance (gain %)\n")
    say(imp.to_string())

    # 7. export
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    booster = clf.get_booster()
    if best is not None:
        booster = booster[: best + 1]                   # keep only the useful trees
    booster.save_model(str(out / "xgb_model.json"))
    import xgboost
    meta = {"classes": classes, "abnormal_classes": abnormal, "feature_names": FEATURE_NAMES,
            "raw_features": RAW_FEATURES, "window": WINDOW, "interval_s": INTERVAL_S,
            "horizon_s": a.horizon_s, "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
            "labels_sha256": sha, "cluster_to_class": {str(c): v["name"] for c, v in labels.items()},
            "xgboost_version": xgboost.__version__, "persist": PERSIST, "alert_p": ALERT_P}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "labels_used.yaml").write_bytes(Path(a.labels).read_bytes())
    kb = (out / "xgb_model.json").stat().st_size / 1024
    say(f"\n[export] {out}/xgb_model.json ({kb:.0f} KB), meta.json, labels_used.yaml")
    (out / "evaluation_report.md").write_text("\n".join(REPORT))
    if a.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        ax[0].imshow(cm, cmap="Blues")
        ax[0].set_xticks(range(len(classes)), classes, rotation=40, ha="right")
        ax[0].set_yticks(range(len(classes)), classes)
        for (i, j), v in np.ndenumerate(cm):
            ax[0].text(j, i, v, ha="center", va="center", fontsize=8)
        ax[0].set_title("Confusion matrix (held-out sessions)")
        imp[::-1].plot.barh(ax=ax[1], title="Feature importance (gain %)")
        plt.tight_layout()
        plt.savefig(out / "report.png", dpi=130)
    print(f"[report] {out}/evaluation_report.md")


if __name__ == "__main__":
    main()
