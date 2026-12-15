#!/usr/bin/env python3
"""
Step 2 - Data preparation, feature engineering and chronological splits.

Input : data/raw/lahore_daily_weather_raw.csv   (from source/collect_data.py)
Output: data/processed/lahore_daily_weather_clean.csv
        data/splits/windows.npz
        data/splits/split_metadata.json

Preparation steps
-----------------
1. Clean the raw daily table:
   - sort by date, drop duplicate dates
   - feature set kept: temp (target), tmin, tmax, rhum, wspd, pres
   - 'prcp' is EXCLUDED: 49% of its values are missing in the selected
     station feed, so imputation would fabricate half of the signal
     (documented data-quality decision)
   - short gaps (<= 7 days) are filled by time-based linear interpolation,
     remaining edges by forward/backward fill
2. Feature engineering:
   - seasonal encoding of day-of-year: sin/cos(2*pi*doy/365.25)
   -> 8 input features per day
3. Chronological split (NO shuffling, to avoid using future information):
   - first 70% of daily rows  -> TRAIN
   - next  15%                -> VALIDATION
   - last  15%                -> TEST
   The daily table is cut into three contiguous chunks FIRST, and the
   sliding windows are built INSIDE each chunk, so no window can ever
   see rows from a later period (zero leakage across split boundaries).
4. Windowing: seq_len = 30 consecutive days -> predict 'temp' of day 31
   (one-day-ahead forecasting).
5. Standardisation: z-score using mean/std computed on the TRAIN chunk
   only; the same parameters are applied to val/test.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

SEQ_LEN = 30                      # input window length (days)
HORIZON = 1                       # predict value HORIZON days ahead
TARGET = "temp"
FEATURES_RAW = ["temp", "tmin", "tmax", "rhum", "wspd", "pres"]
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning + seasonal features."""
    df = df.sort_values("time").drop_duplicates(subset="time").set_index("time")
    df = df[FEATURES_RAW].astype(float)

    # humidity sanity clip
    df["rhum"] = df["rhum"].clip(lower=1.0, upper=100.0)

    # time-based interpolation for short gaps, then edge fills
    df = df.interpolate(method="time", limit=7, limit_direction="both")
    df = df.ffill().bfill()
    assert df.isna().sum().sum() == 0, "NaNs remain after interpolation"

    doy = df.index.day_of_year.to_numpy()
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def make_windows(chunk: pd.DataFrame, feat_cols, mu, sd):
    """Build sliding windows inside one contiguous chunk.

    Returns X (N, SEQ_LEN, D) standardised, y_raw (N,), y_scaled (N,),
    last_temp_raw (N,) (previous-day temp -> persistence baseline) and
    target dates (N,).
    """
    F = chunk[feat_cols].to_numpy(dtype=np.float32)
    mu_v = np.asarray(mu.to_numpy(), dtype=np.float64)
    sd_v = np.asarray(sd.to_numpy(), dtype=np.float64)
    Fs = ((F - mu_v) / sd_v).astype(np.float32)
    y_raw = chunk[TARGET].to_numpy(dtype=np.float32)
    ti = feat_cols.index(TARGET)
    ys = ((y_raw - mu_v[ti]) / sd_v[ti]).astype(np.float32)

    X, yr, ys_, lt, dates = [], [], [], [], []
    temps_raw = chunk[TARGET].to_numpy(dtype=np.float32)
    for end in range(SEQ_LEN, len(chunk) - HORIZON + 1):
        start = end - SEQ_LEN
        X.append(Fs[start:end])
        yr.append(y_raw[end + HORIZON - 1])
        ys_.append(ys[end + HORIZON - 1])
        lt.append(temps_raw[end - 1])           # last observed day's temp
        dates.append(str(chunk.index[end + HORIZON - 1].date()))
    return (np.asarray(X, dtype=np.float32), np.asarray(yr, dtype=np.float32),
            np.asarray(ys_, dtype=np.float32), np.asarray(lt, dtype=np.float32),
            np.asarray(dates))


def main() -> int:
    raw_path = ROOT / "data" / "raw" / "lahore_daily_weather_raw.csv"
    df_raw = pd.read_csv(raw_path, parse_dates=["time"])
    station_id = str(df_raw["station_id"].iloc[0])

    daily = engineer(df_raw)
    print(f"[prepare] daily table: {len(daily)} days "
          f"({daily.index.min().date()} .. {daily.index.max().date()}), "
          f"{len(daily.columns)} columns")

    # ------------------------------------------------------------------
    # Chronological split of the DAILY table (contiguous chunks)
    # ------------------------------------------------------------------
    n = len(daily)
    n_train = int(n * SPLIT_FRACTIONS["train"])
    n_val = int(n * SPLIT_FRACTIONS["val"])
    chunks = {
        "train": daily.iloc[:n_train],
        "val": daily.iloc[n_train:n_train + n_val],
        "test": daily.iloc[n_train + n_val:],
    }
    print(f"[prepare] split rows: "
          f"train={len(chunks['train'])} ({chunks['train'].index.min().date()}..{chunks['train'].index.max().date()})  "
          f"val={len(chunks['val'])} ({chunks['val'].index.min().date()}..{chunks['val'].index.max().date()})  "
          f"test={len(chunks['test'])} ({chunks['test'].index.min().date()}..{chunks['test'].index.max().date()})")

    feat_cols = FEATURES_RAW + ["doy_sin", "doy_cos"]

    # ------------------------------------------------------------------
    # Standardisation parameters from the TRAIN chunk only
    # ------------------------------------------------------------------
    mu = chunks["train"][feat_cols].mean()          # pandas Series (used for vectorised ops)
    sd = chunks["train"][feat_cols].std(ddof=0)

    windows = {}
    for split, chunk in chunks.items():
        windows[split] = make_windows(chunk, feat_cols, mu, sd)
        print(f"[prepare] {split}: {len(windows[split][0])} windows of "
              f"length {SEQ_LEN} (first target {windows[split][4][0]}, "
              f"last target {windows[split][4][-1]})")

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    clean = daily.copy()
    clean["split"] = "train"
    clean.loc[chunks["val"].index, "split"] = "val"
    clean.loc[chunks["test"].index, "split"] = "test"
    clean_out = clean.reset_index()
    clean_path = ROOT / "data" / "processed" / "lahore_daily_weather_clean.csv"
    clean_out.to_csv(clean_path, index=False)

    (ROOT / "data" / "splits").mkdir(parents=True, exist_ok=True)
    npz_path = ROOT / "data" / "splits" / "windows.npz"
    arrays = {}
    for split, (X, yr, ys, lt, dates) in windows.items():
        arrays[f"X_{split}"] = X
        arrays[f"y_raw_{split}"] = yr
        arrays[f"y_scaled_{split}"] = ys
        arrays[f"last_temp_raw_{split}"] = lt
        arrays[f"dates_{split}"] = dates
    np.savez(npz_path, **arrays)

    meta = {
        "note": "Identical splits are reused by BOTH models (RNN and LSTM).",
        "station_id": station_id,
        "seq_len": SEQ_LEN,
        "horizon": HORIZON,
        "target": TARGET,
        "features": feat_cols,
        "excluded_features": {
            "prcp": "49% missing in selected station feed -> imputation would fabricate half the signal",
        },
        "split_strategy": ("chronological 70/15/15 on daily rows; windows built "
                           "inside each contiguous chunk (no leakage across boundaries); "
                           "no shuffling"),
        "split_ranges": {
            s: {"rows": int(len(c)),
                "first_date": str(c.index.min().date()),
                "last_date": str(c.index.max().date()),
                "n_windows": int(len(windows[s][0]))}
            for s, c in chunks.items()
        },
        "standardization": {
            "method": "z-score, parameters from TRAIN chunk only",
            "mean": {k: round(float(v), 6) for k, v in mu.to_dict().items()},
            "std": {k: round(float(v), 6) for k, v in sd.to_dict().items()},
        },
        "seed": SEED,
    }
    (ROOT / "data" / "splits" / "split_metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"[prepare] wrote {clean_path.relative_to(ROOT)}, "
          f"{npz_path.relative_to(ROOT)} and split_metadata.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
