147 windows from 2 sessions | labels sha256 197b94ef1974 | horizon 0s (0 windows)
NOTE: only 2 sessions -> chronological block split with a 10-window gap
XGBoost rounds kept: 55 (max 55 - capped: no validation sessions for early stopping, depth 4, tree_method=hist)

### Classification report (held-out sessions)

                    precision    recall  f1-score   support

      COOLING_DOWN       0.83      1.00      0.91         5
       IDLE_JITTER       0.00      0.00      0.00         0
       IDLE_STEADY       1.00      0.93      0.96        14
      LOAD_WARMING       0.00      0.00      0.00         0
WARMING_HIGH_CLOCK       0.00      0.00      0.00         0

          accuracy                           0.95        19
         macro avg       0.37      0.39      0.37        19
      weighted avg       0.96      0.95      0.95        19

### Confusion matrix (rows = true, cols = predicted)

                    COOLING_DOWN  IDLE_JITTER  IDLE_STEADY  LOAD_WARMING  WARMING_HIGH_CLOCK
COOLING_DOWN                   5            0            0             0                   0
IDLE_JITTER                    0            0            0             0                   0
IDLE_STEADY                    1            0           13             0                   0
LOAD_WARMING                   0            0            0             0                   0
WARMING_HIGH_CLOCK             0            0            0             0                   0

### Check: recall > 0 on every abnormal class


### Feature importance (gain %)

mem_pct          10.63
dstd_temp_c       9.23
procs_running     7.53
freq_mhz          7.52
d1_cpu_pct        7.47
dstd_load1        6.65
dW_freq_mhz       6.13
d1_temp_c         6.09
d1_freq_mhz       4.77
cpu_pct           4.58
temp_c            4.08
dW_load1          3.81
dW_cpu_pct        3.68
dstd_mem_pct      3.26
dstd_freq_mhz     3.06