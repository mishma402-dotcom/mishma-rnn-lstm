#!/usr/bin/env python3
"""
Step 1 - Dataset collection (self-collected dataset).

Daily weather observations for Lahore, Pakistan are downloaded from the
Meteostat open archive (https://meteostat.net) with its official Python
client (pip install meteostat). No API key is required. The download is
performed by THIS script - i.e. the dataset is collected programmatically,
not copied from a prepared table.

Stations considered (Meteostat station IDs):
    41641 - Lahore Airport  (primary candidate, METAR-based, dense coverage)
    41640 - Lahore City     (backup candidate)

The script keeps the station with fewer missing values over the required
features and writes:

    data/raw/lahore_daily_weather_raw.csv      - raw daily table
    data/raw/collection_metadata.json          - provenance / data dictionary

Run from the repository root:  python source/collect_data.py
"""

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

import meteostat as ms
from meteostat import Parameter

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

START_DATE = date(2015, 1, 1)          # fetch from 2015 to MEASURE coverage
END_DATE = date(2025, 12, 12)          # last fully observed day at collection time
MIN_YEAR_COVERAGE = 0.90               # a year must have >= 90% of calendar days present

CANDIDATE_STATIONS = {
    "41641": "Lahore Airport",
    "41640": "Lahore City",
}

# Features used by the models (target is 'temp' = daily mean temperature).
# 'prcp' is fetched for provenance but excluded later: it is missing in ~50-68%
# of rows at both stations, so no honest imputation is possible.
REQUIRED_COLS = ["temp", "tmin", "tmax", "rhum", "wspd", "pres"]

FETCHED_PARAMETERS = [
    Parameter.TEMP, Parameter.TMIN, Parameter.TMAX, Parameter.RHUM,
    Parameter.PRCP, Parameter.WSPD, Parameter.PRES,
]

DATA_LICENSE = "CC BY-NC-SA 4.0 (Meteostat data licence)"
SOURCE_URL = "https://meteostat.net / https://dev.meteostat.net/python/"


def fetch_station(station_id: str) -> pd.DataFrame:
    """Download the full daily series for one station and normalise it."""
    ts = ms.daily(station_id, START_DATE, END_DATE, parameters=FETCHED_PARAMETERS)
    df = ts.fetch()
    df = df.reset_index()                       # 'time' column back
    if df.empty:
        raise RuntimeError(f"No data returned for station {station_id}")
    df.insert(0, "station_id", station_id)
    df.insert(1, "station_name", CANDIDATE_STATIONS[station_id])
    return df


def missing_profile(df: pd.DataFrame) -> dict:
    """Fraction of missing values per required feature (ignoring absent columns)."""
    profile = {}
    n = len(df)
    for col in REQUIRED_COLS:
        if col in df.columns:
            profile[col] = round(float(df[col].isna().sum()) / n, 4)
        else:
            profile[col] = 1.0
    profile["mean_missing_pct"] = round(float(pd.Series(profile).mean()), 4)
    return profile


def yearly_coverage(df: pd.DataFrame) -> dict:
    """Fraction of calendar days present per year."""
    years = sorted(df["time"].dt.year.unique())
    cov = {}
    for y in years:
        n_days = len(df[df["time"].dt.year == y])
        n_cal = 366 if y in (2016, 2020, 2024) else 365
        if y == END_DATE.year:                      # partial year by design
            n_cal = (END_DATE - date(y, 1, 1)).days + 1
        cov[int(y)] = round(n_days / n_cal, 3)
    return cov


def trim_to_complete_window(df: pd.DataFrame) -> tuple[pd.DataFrame, int, dict]:
    """Keep the longest suffix of years whose coverage >= MIN_YEAR_COVERAGE.

    The selected station's feed is essentially complete from 2019 onwards;
    earlier years contain only a handful of observations, and windows built
    over them would span months of calendar time - unusable for daily
    forecasting. Returns (trimmed_df, first_year, coverage_dict).
    """
    cov = yearly_coverage(df)
    first_year = min(y for y, c in cov.items() if c >= MIN_YEAR_COVERAGE)
    trimmed = df[df["time"].dt.year >= first_year].copy()
    return trimmed, int(first_year), cov


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    candidates = {}
    for sid in CANDIDATE_STATIONS:
        print(f"[collect] fetching {sid} ({CANDIDATE_STATIONS[sid]}) "
              f"{START_DATE} .. {END_DATE} ...")
        df = fetch_station(sid)
        prof = missing_profile(df)
        candidates[sid] = {"rows": int(len(df)), "missing_profile": prof}
        print(f"[collect]   rows={len(df)}  mean_missing={prof['mean_missing_pct']:.2%}")

    # choose the station with the least missing data on required features
    best_sid = min(candidates, key=lambda s: candidates[s]["missing_profile"]["mean_missing_pct"])
    print(f"[collect] selected station {best_sid} ({CANDIDATE_STATIONS[best_sid]})")

    raw_full = fetch_station(best_sid)
    raw, first_year, coverage = trim_to_complete_window(raw_full)
    print(f"[collect] per-year coverage: {coverage}")
    print(f"[collect] dataset window trimmed to {first_year}-01-01 .. {END_DATE} "
          f"({len(raw)} rows; earlier years are sparse)")

    # ------------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------------
    full_path = RAW_DIR / "lahore_daily_weather_raw_full.csv"
    raw_full.to_csv(full_path, index=False)
    print(f"[collect] wrote {full_path.relative_to(ROOT)} ({len(raw_full)} rows, full fetch)")

    csv_path = RAW_DIR / "lahore_daily_weather_raw.csv"
    raw.to_csv(csv_path, index=False)
    print(f"[collect] wrote {csv_path.relative_to(ROOT)} ({len(raw)} rows, "
          f"trimmed dataset window)")

    meta = {
        "dataset_title": "Daily weather observations, Lahore, Pakistan",
        "collected_by": "source/collect_data.py (programmatic download)",
        "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": SOURCE_URL,
        "data_license": DATA_LICENSE,
        "attribution": "Data provided by Meteostat (https://meteostat.net), derived from NOAA/GHCN and METAR sources.",
        "geography": {
            "city": "Lahore", "country": "Pakistan", "region": "Punjab",
            "approx_lat": 31.55, "approx_lon": 74.35, "climate": "hot semi-arid",
        },
        "station_selected": {"id": best_sid, "name": CANDIDATE_STATIONS[best_sid]},
        "stations_considered": candidates,
        "date_range": [f"{first_year}-01-01", str(END_DATE)],
        "window_selection": {
            "rule": f"keep the longest suffix of years with >= {int(MIN_YEAR_COVERAGE*100)}% of calendar days present",
            "first_year": first_year,
            "per_year_coverage": coverage,
            "reason": ("the station feed is complete from 2019 onwards; 2015-2018 "
                       "contain only a handful of observations per year, and sliding "
                       "windows over them would span months of calendar time"),
        },
        "excluded_features": {
            "prcp": (f"precipitation missing in "
                     f"{candidates[best_sid]['missing_profile'].get('prcp', 1.0):.0%} of rows "
                     "at the selected station -> imputation would fabricate half the signal"),
        },
        "granularity": "daily",
        "parameters_requested": [p.name for p in FETCHED_PARAMETERS],
        "data_dictionary": {
            "temp": "daily mean air temperature (deg C)  -> prediction TARGET",
            "tmin": "daily minimum temperature (deg C)",
            "tmax": "daily maximum temperature (deg C)",
            "rhum": "mean relative humidity (%)",
            "prcp": "total precipitation (mm)",
            "wspd": "max sustained wind speed (km/h)",
            "pres": "mean sea-level pressure (hPa)",
        },
        "pre_filter_note": ("Raw values as returned by Meteostat; cleaning, feature "
                            "engineering and splitting happen in source/prepare_data.py."),
    }
    meta_path = RAW_DIR / "collection_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[collect] wrote {meta_path.relative_to(ROOT)}")

    # quick integrity summary
    df = raw.set_index("time")
    print("\n[collect] integrity summary (selected station):")
    print(f"  date span : {df.index.min().date()} .. {df.index.max().date()}  "
          f"({len(df)} days, {df.index.duplicated().sum()} duplicates)")
    gaps = df[REQUIRED_COLS].isna().sum()
    for col in REQUIRED_COLS:
        print(f"  {col:<5}: {gaps[col]:>5} missing ({gaps[col]/len(df):.2%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
