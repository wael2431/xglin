# Raspberry Pi Zero 2 W - delta-based hardware-state classifier

Windowed **variation** features (current value, last delta, window delta, std of deltas) of
temperature, clock, CPU, memory, load and running processes -> unsupervised discovery of states ->
**human-written labels** -> XGBoost trained off-device -> live inference on the Pi.

## Files

| file | owner | runs on | job |
|---|---|---|---|
| `telemetry.py`, `collect.py` | telemetry | Pi | read sensors, log `telemetry.csv` (stdlib only) |
| `check_data.py` | telemetry | laptop | sanity-check a CSV before handing it over |
| `features.py` | shared | both | schema, `WINDOW`, `window_features()`; the ONLY copy of the feature code |
| `discover.py` | discovery | laptop | cluster + profiles + crosstabs -> `clusters/`. **No names, no training** |
| `labels.yaml` | **a human** | - | cluster id -> name + `abnormal` + `notes`, reviewed like code |
| `train_xgb.py` | training | laptop | `clusters/` + `labels.yaml` -> `model_bundle/`. **No clustering, no naming** |
| `infer.py` | inference | Pi | `features.py` + bundle -> OK / WATCH / ALERT |
| `simulate.py` | test helper | laptop | synthetic telemetry in the same schema (no Pi needed) |
| `examples/labels_sim_example.yaml` | - | - | what a finished `labels.yaml` looks like (synthetic data only) |

## Data contract (`telemetry.csv`)

`timestamp, session_id, phase, temp_c, freq_mhz, cpu_pct, mem_pct, load1, procs_running, throttled`

Fixed interval = `INTERVAL_S` in `features.py` (2.0 s). One run of `collect.py` = one session (restart = new
session; windows never span a gap). `throttled` = 0/1 (`vcgencmd get_throttled`, bits 0-3, now) or empty. At least
5 sessions. Memory is **never induced**: the memory dynamics come from the real application on the board.
`phase` is `natural` unless you use `collect.py --scenario cycle` (scripted CPU/thermal phases only).

## Workflow

```bash
# Pi
python3 collect.py --out telemetry.csv --minutes 30                    # repeat: >= 5 sessions
# laptop
python3 check_data.py --data telemetry.csv                             # are the dynamics in the data?
python3 discover.py --data telemetry.csv --out clusters/ --hint        # read profiles.csv + crosstabs + separation
cp clusters/labels_skeleton.yaml labels.yaml                           # fill it BY HAND, commit, review
python3 train_xgb.py --data telemetry.csv --clusters clusters/ --labels labels.yaml --out model_bundle/ --plots
# Pi (copy model_bundle/ + features.py + telemetry.py + infer.py)
python3 infer.py --bundle model_bundle/ --log preds.csv
```

No Pi? `python3 simulate.py --out telemetry_sim && python3 discover.py --data "telemetry_sim/*.csv" --out clusters/
--weight mem_pct=2 load1=0.5 procs_running=0.5`, then `cp examples/labels_sim_example.yaml labels.yaml` and continue;
finish with `python3 infer.py --bundle model_bundle/ --simulate --max-steps 300`.

## Things worth knowing

* **Memory dynamics can be drowned out.** CPU, load, procs and clock are strongly correlated (4 of 6 signals), so with
  equal weights the clusters follow them. `discover.py` prints an eta^2 table (how much of each delta feature the
  clusters explain). If `dW_mem_pct` / `dstd_mem_pct` are low, use `--weight mem_pct=2 load1=0.5 procs_running=0.5`
  or a higher K. Weights only shape the clustering, never the model input.
* **Labels are a human decision.** `train_xgb.py` exits non-zero if `labels.yaml` is missing, lacks a cluster id,
  still says TODO, has a non-boolean `abnormal`, or marks a class abnormal without `notes`. `abnormal: true` is the
  deployed alert policy. `meta.json` stores the sha256 of `labels.yaml`; `infer.py` refuses a mismatching file.
* **Scores measure imitation, not truth.** XGBoost is trained on cluster labels, so its test scores say how well it
  reproduces the human-named clusters on unseen sessions. The firmware flag (`throttled_%` in `profiles.csv`) is the
  independent check - use it when naming thermal classes.
* **Look-ahead is optional:** `train_xgb.py --horizon-s 30` labels each window with the class 30 s ahead and adds a
  persistence baseline plus the lead time before each abnormal onset. Default 0 (classify the current window).
* **Discovery uses all sessions** (scaler + clusterer fitted on the whole dataset, as the plan says); the XGBoost
  evaluation split by whole sessions happens afterwards. Cluster structure from test sessions therefore informs the
  labels slightly - acceptable for discovery, but keep it in mind when reading the scores.
* **XGBoost version.** The Pi (Bookworm apt) ships 1.7.4; models saved by a much newer xgboost may not load. Train
  with the same version, or install a current xgboost on a 64-bit Pi OS. `infer.py` warns on a version mismatch.
* The scaler is stored for parity with the plan; tree models do not need it.
* `HARD_RULES` at the top of `infer.py` (absolute 80 C limit, firmware flag, three delta rules) are defaults to tune
  on your data; they are a backstop independent of the model.
* Changing `WINDOW` / `INTERVAL_S` in `features.py` requires re-running discover + train; `infer.py` refuses a
  bundle trained with different values.

## Not verified

Everything was run on **synthetic** data and a Linux sandbox. Not run on a real Pi Zero 2 W: the real `vcgencmd`,
real sysfs files, the apt xgboost 1.7.4, or inference latency on the Pi (0.2-0.3 ms per prediction on the sandbox).
