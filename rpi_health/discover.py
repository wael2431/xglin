#!/usr/bin/env python3
"""
discover.py - STEP 1 (laptop): cluster the delta features and show what the clusters look like.

  python3 discover.py --data "telemetry/*.csv" --out clusters/

This script does ONE job. It does not name anything, it does not decide what is abnormal and it
does not train XGBoost. A human reads clusters/profiles.csv + the crosstabs, then writes labels.yaml.

Writes (in --out):
  assignments.parquet   session_id, run, timestamp, phase, throttled, cluster + the 24 features
                        (assignments.csv if pyarrow is not installed)
  profiles.csv          mean of every feature per cluster (original units) + n, share_%, sessions,
                        throttled_%
  selection.txt         silhouette (K-Means) / BIC (GMM) table
  report.txt            everything that was printed
  labels_skeleton.yaml  one empty entry per cluster id - copy to labels.yaml and fill it BY HAND

Notes
  * The scaler and the clusterer are fitted on the whole dataset: discovery is unsupervised and
    nothing is evaluated here. Evaluation happens in train_xgb.py, split by whole sessions.
  * K is chosen automatically as the largest K whose K-Means silhouette is within 10 % of the best
    (plain silhouette favours merging rare states into big clusters); use --k to force it.
  * --columns restricts the clustering input, e.g. a second pass on the memory dynamics only:
        python3 discover.py --data ... --out clusters_mem/ --columns dW_mem_pct dstd_mem_pct
  * --weight SIGNAL=FACTOR rebalances the clustering input after standardisation. The CPU / load /
    procs / clock signals are strongly correlated (4 of the 6 signals), so with equal weights they
    can drown out slower, independent dynamics such as memory. Example:
        --weight mem_pct=2 load1=0.5 procs_running=0.5
    Weights only shape the clustering; XGBoost and the Pi always use the unweighted features.
  * --hint prints, per cluster, the features that deviate most from the global mean. It prints
    only; it never proposes names and never writes to any file.
"""
import argparse
import fnmatch
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURE_NAMES, INTERVAL_S, SEED, WINDOW, build_features, load_data

K_RANGE = range(3, 11)
MIN_CLUSTER_FRAC = 0.01
OUT = []


def say(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    OUT.append(text)


def select_k(Xs, method, k=None, seed=SEED):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture
    sub = np.random.default_rng(seed).choice(len(Xs), size=min(len(Xs), 5000), replace=False)
    rows = []
    for kk in K_RANGE:
        km = KMeans(kk, n_init=5, random_state=seed).fit(Xs)
        gm = GaussianMixture(kk, covariance_type="diag", n_init=1, random_state=seed).fit(Xs)
        rows.append({"K": kk,
                     "kmeans_silhouette": silhouette_score(Xs[sub], km.labels_[sub]),
                     "kmeans_min_cluster_%": 100 * np.bincount(km.labels_, minlength=kk).min() / len(Xs),
                     "gmm_bic": gm.bic(Xs),
                     "gmm_min_cluster_%": 100 * np.bincount(gm.predict(Xs), minlength=kk).min() / len(Xs)})
    table = pd.DataFrame(rows).round(3)
    if k is None:
        ok = table[table[f"{method}_min_cluster_%"] >= 100 * MIN_CLUSTER_FRAC]
        ok = ok if len(ok) else table
        if method == "kmeans":
            best = ok["kmeans_silhouette"].max()
            k = int(ok[ok["kmeans_silhouette"] >= 0.9 * best]["K"].max())
        else:                                   # GMM: stop when the BIC gain falls under 5 %
            bic = ok.set_index("K")["gmm_bic"]
            gain = (bic.shift(1) - bic) / bic.shift(1).abs()
            k = int(bic.index[0] if not (gain >= 0.05).any() else gain[gain >= 0.05].index.max())
    model = (KMeans(k, n_init=10, random_state=seed).fit(Xs) if method == "kmeans"
             else GaussianMixture(k, covariance_type="diag", n_init=2, random_state=seed).fit(Xs))
    return model, k, table


def column_weights(cols, specs):
    w = np.ones(len(cols))
    for spec in specs:
        sig, _, val = spec.partition("=")
        from features import RAW_FEATURES
        if sig not in RAW_FEATURES or not val:
            raise SystemExit(f"bad --weight '{spec}': use SIGNAL=FACTOR with SIGNAL in {RAW_FEATURES}")
        for j, n in enumerate(cols):
            if n == sig or n.endswith("_" + sig):
                w[j] = float(val)
    return w


def save_table(df, out_dir, stem):
    try:
        df.to_parquet(Path(out_dir) / f"{stem}.parquet", index=False)
        return f"{stem}.parquet"
    except ImportError:
        df.to_csv(Path(out_dir) / f"{stem}.csv", index=False)
        return f"{stem}.csv  (pyarrow missing -> CSV)"


def separation_report(d):
    """eta^2 = share of a delta feature's variance explained by the cluster id (0 = clusters ignore
    that signal, 1 = fully separated). Low values for a signal you care about mean its dynamics are
    drowned out -> raise its --weight, raise K, or cluster on --columns."""
    rows = {}
    for n in [c for c in FEATURE_NAMES if c.startswith(("dW_", "dstd_"))]:
        tot = ((d[n] - d[n].mean()) ** 2).sum()
        within = d.groupby("cluster")[n].apply(lambda x: ((x - x.mean()) ** 2).sum()).sum()
        rows[n] = 0.0 if tot == 0 else 1 - within / tot
    sep = pd.Series(rows).round(2)
    say("\n## separation (eta^2 of the delta features by cluster; low = that dynamic is not captured)")
    say(sep.to_frame("eta2").T.to_string())
    return sep


def print_hint(d, cols):
    """Descriptive only: the features that separate each cluster most from the global mean."""
    z = (d.groupby("cluster")[FEATURE_NAMES].mean() - d[FEATURE_NAMES].mean()) / d[FEATURE_NAMES].std().replace(0, 1)
    say("\n--hint: most distinctive features per cluster (z-score of the cluster mean; NOT a name)")
    for c, row in z.iterrows():
        top = row.reindex(row.abs().sort_values(ascending=False).index)[:4]
        say(f"  cluster {c}: " + ", ".join(f"{n} {v:+.1f}" for n, v in top.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="telemetry CSV files / globs")
    ap.add_argument("--out", default="clusters")
    ap.add_argument("--method", choices=["kmeans", "gmm"], default="kmeans")
    ap.add_argument("--k", type=int, default=None, help="force K (default: automatic)")
    ap.add_argument("--columns", nargs="*", default=None,
                    help="cluster only on these features (names or patterns, e.g. 'dW_mem*')")
    ap.add_argument("--weight", nargs="*", default=[], metavar="SIGNAL=FACTOR",
                    help="per-signal weight of the clustering input, e.g. mem_pct=2 load1=0.5")
    ap.add_argument("--hint", action="store_true", help="print distinctive features per cluster")
    a = ap.parse_args()

    from sklearn.preprocessing import StandardScaler
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_data(a.data)
    feat = build_features(df)
    cols = FEATURE_NAMES if not a.columns else [n for n in FEATURE_NAMES
                                                 if any(fnmatch.fnmatch(n, p) for p in a.columns)]
    if not cols:
        raise SystemExit(f"--columns {a.columns} matches no feature; available: {FEATURE_NAMES}")
    say(f"# discover: {len(df)} samples, {df['run'].nunique()} sessions -> {len(feat)} windows "
        f"({WINDOW + 1} samples = {WINDOW * INTERVAL_S:.0f}s each)")
    say(f"clustering on {len(cols)} features: {cols if len(cols) < len(FEATURE_NAMES) else 'all 24'}")

    X = StandardScaler().fit_transform(feat[cols].to_numpy())         # scaler on the whole dataset
    if a.weight:
        X = X * column_weights(cols, a.weight)
        say(f"clustering weights: {a.weight}")
    model, k, table = select_k(X, a.method, a.k)
    feat["cluster"] = model.predict(X)
    say(f"\n## K selection\n{table.to_string(index=False)}\nmethod={a.method}  K={k}")
    (out / "selection.txt").write_text(table.to_string(index=False) + f"\n\nmethod={a.method} K={k}\n")

    g = feat.groupby("cluster")
    prof = g[FEATURE_NAMES].mean()
    prof.insert(0, "throttled_%", (g["throttled"].mean() * 100))
    prof.insert(0, "sessions", g["run"].nunique())
    prof.insert(0, "share_%", 100 * g.size() / len(feat))
    prof.insert(0, "n", g.size())
    prof = prof.round(3)
    prof.to_csv(out / "profiles.csv")
    say("\n## profiles.csv (cluster means, original units)")
    key = ["n", "share_%", "sessions", "throttled_%", "temp_c", "freq_mhz", "cpu_pct", "mem_pct",
           "dW_temp_c", "dW_mem_pct", "dW_freq_mhz", "dstd_temp_c", "dstd_mem_pct", "dstd_freq_mhz", "dstd_cpu_pct"]
    say(prof[key].to_string())

    separation_report(feat)
    say("\n## phase x cluster (windows)")
    say(pd.crosstab(feat["phase"], feat["cluster"]).to_string())
    say("\n## throttled x cluster (windows; n/a = vcgencmd unavailable)")
    say(pd.crosstab(feat["throttled"].map({0.0: "0", 1.0: "1"}).fillna("n/a"), feat["cluster"]).to_string())
    if a.hint:
        print_hint(feat, cols)

    saved = save_table(feat, out, "assignments")
    skeleton = ["# Copy to labels.yaml and fill in BY HAND after reading profiles.csv + the crosstabs.",
                "# name: free text (clusters with the same name are merged into one class)",
                "# abnormal: true | false  (true = infer.py will ALERT on it - a deployment decision)",
                "# notes: which DELTA column of profiles.csv justifies the name (required if abnormal: true)"]
    skeleton += [f'{c}: {{ name: TODO, abnormal: null, notes: "" }}' for c in sorted(feat["cluster"].unique())]
    (out / "labels_skeleton.yaml").write_text("\n".join(skeleton) + "\n")
    (out / "report.txt").write_text("\n".join(OUT))
    say(f"\n[discover] wrote {out}/: {saved}, profiles.csv, selection.txt, report.txt, labels_skeleton.yaml")
    say("[discover] NEXT: read the profiles, write labels.yaml by hand, then run train_xgb.py")


if __name__ == "__main__":
    main()
