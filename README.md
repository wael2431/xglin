# Raspberry Pi Hardware-State Classifier

Detects what state a Raspberry Pi is in (idle, warming up, cooling down, under load...) from its own telemetry, and flags abnormal behaviour. It looks at how signals **change over a short window** (deltas), not just their current values.

> **Status: work in progress.** The pipeline works end to end, but it has only been validated on synthetic data and two idle sessions. Expect changes.

## How it works

```
Pi: collect telemetry  ->  laptop: cluster into states  ->  human: name the clusters
                                                                     |
Pi: live inference  <-  laptop: train XGBoost on the named clusters <-
```

1. **Collect**: sample temperature, CPU clock, CPU %, memory %, load, running processes and the firmware throttle flag every few seconds (`telemetry.csv`).
2. **Featurize**: for each sliding window compute the current value, last delta, window delta and std of deltas per signal (24 features, defined in `features.py`).
3. **Discover**: unsupervised clustering finds recurring states (`discover.py`). It does not name anything.
4. **Label (by hand)**: a person names each cluster and marks it `abnormal: true/false` in `labels.yaml`.
5. **Train**: XGBoost learns to reproduce those labelled states (`train_xgb.py`), producing a `model_bundle/`.
6. **Infer on the Pi**: live status of `WARMUP / OK / WATCH / ALERT`, plus hard-coded safety rules (80 C limit, throttle flag, fast heating, etc.) that can raise an alert independently of the model (`infer.py`).

## Repository layout

| Path | Purpose |
|---|---|
| `app.py` | Test workload that randomly switches between CPU / memory / disk I/O / idle, to generate varied behaviour on the board |
| `collect.py` | Standalone 3 s telemetry collector (uses `psutil`) |
| `rpi_health/` | The main pipeline: collection, feature code, discovery, training, inference, simulator. See its own `README.md` for the detailed workflow |
| `pi_deploy/` | Ready-to-copy bundle for the Pi: `infer.py`, `features.py`, `telemetry.py`, a trained `model_bundle/`, and a sample run. See `DEPLOY.md` |

## Quick start

**Train (laptop)**
```bash
pip install -r rpi_health/requirements-laptop.txt
cd rpi_health
python3 check_data.py --data telemetry.csv
python3 discover.py --data telemetry.csv --out clusters/ --hint
cp clusters/labels_skeleton.yaml labels.yaml      # edit by hand
python3 train_xgb.py --data telemetry.csv --clusters clusters/ --labels labels.yaml --out model_bundle/
```

**Run (Pi)**
```bash
sudo apt install python3-numpy python3-xgboost
cd pi_deploy
python3 infer.py --bundle model_bundle --replay sample_s2_run.csv --print-every 30   # smoke test
python3 infer.py --bundle model_bundle --log preds.csv                               # live
```

No Pi at hand? `rpi_health/simulate.py` generates synthetic telemetry in the same schema.

## Current state of the model

- Trained on 2 idle sessions: it knows 5 normal states (`IDLE_STEADY`, `IDLE_JITTER`, `WARMING_HIGH_CLOCK`, `LOAD_WARMING`, `COOLING_DOWN`).
- **No class is marked abnormal yet**, so only the hard rules can raise `ALERT`.
- Held-out accuracy is ~0.95, but on only 19 windows with some classes absent, so treat it as a smoke test, not a benchmark.
- Scores measure how well the model imitates the cluster labels, not ground truth.

## Known caveats

- Not yet tested on a real Pi (sensors, `vcgencmd`, inference latency).
- Window size and interval must match between training and inference (`infer.py` refuses mismatches). Note that `rpi_health/features.py` and `pi_deploy/features.py` currently differ (2.0 s interval vs 3.0 s, different window), so keep them in sync.
- Use the same XGBoost version for training and on the Pi (Bookworm apt ships 1.7.4).
