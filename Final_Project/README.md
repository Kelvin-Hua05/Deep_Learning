# WiFi CSI Human Activity Recognition (derived from CSI-Bench)

Each sample is the WiFi Channel State Information (CSI) **amplitude** recorded by a commodity
IoT device while a person performs one activity, cut into a ~5-second window.

**Important:** this dataset was re-split, re-processed and renamed by the TAs.
Download it only from the course Kaggle page; other versions on the internet will not match.

## Files
- `train/*.npy` – 9425 training samples
- `test/*.npy` – 2619 test samples (labels hidden)
- `train.csv` – `filename,label` for the training set
- `user_group`, `env_group`: anonymised IDs of the person / room each training sample was recorded with. Useful for building a cross-user / cross-environment validation split. They are **not** provided for the test set.
- `sample_submission.csv` – submission template: `filename,label`
- `classes.csv` – label index → activity name

## Sample format
Every `.npy` is a `float16` array of shape **(480, 232) = (time steps, subcarriers)**.
- ~100 Hz sampling, so 480 steps ≈ 4.8 s.
- Each sample is already z-score normalised.
- Devices report different numbers of subcarriers; unused subcarrier columns
  (and missing time steps at the end) are **zero-padded**.

```python
import numpy as np, pandas as pd
x = np.load("train/00001.npy").astype("float32")   # (T, K)
```

## Classes
| label | activity |
|---|---|
| 0 | jumping |
| 1 | running |
| 2 | seated-breathing |
| 3 | walking |
| 4 | wavinghand |

## Split
The test set comes from **people / environments that never appear in the training set**
(cross-domain generalisation). A random validation split of `train.csv` will be much more
optimistic than the leaderboard.
