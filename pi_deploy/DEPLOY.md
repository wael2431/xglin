# Deploy on the Raspberry Pi

Contents: `model_bundle/` (the model: `xgb_model.json` + `meta.json`), `infer.py`, `features.py`, `telemetry.py`.

1. Copy this whole folder to the Pi (`scp -r pi_deploy pi@<ip>:~/`).
2. Install the two dependencies: `sudo apt install python3-numpy python3-xgboost`
   (or `pip install numpy xgboost` in a venv on a 64-bit Pi OS).
3. Smoke test on the Pi with a logged file (no sensors needed):
   `python3 infer.py --bundle model_bundle --replay sample_s2_run.csv --print-every 30`
4. Live detection, one prediction every 3 s, logged to a CSV:
   `python3 infer.py --bundle model_bundle --log preds.csv`

Statuses: WARMUP (first 30 s) / OK / WATCH / ALERT. Hard rules in `infer.py` (`HARD_RULES`) can raise ALERT
on their own (80 C, firmware throttle flag, fast heating / memory climb / unstable clock under load).

Know before relying on it
* This model was trained on two idle sessions (s1_run, s2_run): it recognises 5 normal idle states
  (IDLE_STEADY, IDLE_JITTER, WARMING_HIGH_CLOCK, LOAD_WARMING, COOLING_DOWN). **No class is abnormal**, so it never
  raises ALERT by itself - only the hard rules can. To detect real problems, collect sessions with load/heating and
  your app's memory behaviour, then retrain (notebooks 01 + 02) and replace `model_bundle/`.
* The data had `freq_mhz` up to 2400 MHz. Run this on the same kind of board the data came from.
* `features.py` (window 11 samples, interval 3.0 s) must be the one in this folder; `infer.py` refuses a mismatch.
* Not tested on a real Pi (sensors, `vcgencmd`, latency).
