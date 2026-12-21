"""Smart-meter data: a realistic sample building generator and a CSV loader.

Schema (long format, one row per meter per hour):
    timestamp, meter, kwh, pf, temp_c
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Sub-meters of a mid-size hospital block in Islamabad (main incomer = sum of these)
METERS = {
    "HVAC & Chillers":        {"base": 38.0, "peak": 95.0, "pf": 0.93, "temp_sens": 2.6},
    "Ground Floor - OPD":     {"base": 9.0,  "peak": 42.0, "pf": 0.93, "temp_sens": 0.3},
    "First Floor - Wards":    {"base": 22.0, "peak": 34.0, "pf": 0.94, "temp_sens": 0.4},
    "Second Floor - OT & ICU": {"base": 30.0, "peak": 41.0, "pf": 0.95, "temp_sens": 0.2},
    "Lighting & Common Areas": {"base": 6.0,  "peak": 18.0, "pf": 0.95, "temp_sens": 0.0},
    "Water Pumps & Lifts":    {"base": 4.0,  "peak": 16.0, "pf": 0.93, "temp_sens": 0.0},
}

REQUIRED_COLS = {"timestamp", "meter", "kwh"}


def _islamabad_temp(ts: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    doy = ts.dayofyear.values
    hour = ts.hour.values
    seasonal = 23 + 11 * np.sin(2 * np.pi * (doy - 105) / 365)       # ~12C Jan, ~34C Jun
    diurnal = 6 * np.sin(2 * np.pi * (hour - 9) / 24)
    noise = rng.normal(0, 1.2, len(ts))
    return seasonal + diurnal + noise


def _occupancy(ts: pd.DatetimeIndex) -> np.ndarray:
    """0..1 occupancy profile: OPD hours 8-17 Mon-Sat, lighter Sunday."""
    h = ts.hour.values
    dow = ts.dayofweek.values
    occ = np.where((h >= 8) & (h < 17), 1.0, np.where((h >= 6) & (h < 21), 0.45, 0.12))
    occ = np.where(dow == 6, occ * 0.45, occ)
    return occ


def generate_sample(days: int = 120, end: str | None = None, seed: int = 7) -> pd.DataFrame:
    """Generate hourly sub-meter data with realistic patterns and injected waste events."""
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.now().floor("D")
    ts = pd.date_range(end=end_ts - pd.Timedelta(hours=1), periods=days * 24, freq="h")
    temp = _islamabad_temp(ts, rng)
    occ = _occupancy(ts)
    # cooling degree (above 24C) and heating degree (below 14C) both drive HVAC
    cdd = np.clip(temp - 24, 0, None)
    hdd = np.clip(14 - temp, 0, None)

    frames = []
    for name, p in METERS.items():
        load = p["base"] + (p["peak"] - p["base"]) * occ
        load = load + p["temp_sens"] * (cdd + 0.6 * hdd) * (0.5 + occ)
        load = load * rng.normal(1.0, 0.04, len(ts))
        pf = np.clip(p["pf"] + rng.normal(0, 0.012, len(ts)) - 0.02 * (1 - occ), 0.6, 0.99)
        frames.append(pd.DataFrame({"timestamp": ts, "meter": name, "kwh": load, "pf": pf}))
    df = pd.concat(frames, ignore_index=True)

    # ---- Injected, realistic waste events (what the copilot should discover) ----
    last = ts[-1]
    # 1) HVAC left running overnight for the last 9 nights (BMS schedule override)
    m = (df.meter == "HVAC & Chillers") & (df.timestamp > last - pd.Timedelta(days=9)) \
        & (df.timestamp.dt.hour.isin([22, 23, 0, 1, 2, 3, 4, 5]))
    df.loc[m, "kwh"] *= 2.1
    # 2) Water pumps: capacitor bank failure -> PF drops over last 3 weeks
    m = (df.meter == "Water Pumps & Lifts") & (df.timestamp > last - pd.Timedelta(days=21))
    df.loc[m, "pf"] = np.clip(df.loc[m, "pf"] - 0.11, 0.6, 0.99)
    # 3) Lighting in common areas on all weekend (Sunday) for last 4 weeks
    m = (df.meter == "Lighting & Common Areas") & (df.timestamp > last - pd.Timedelta(days=28)) \
        & (df.timestamp.dt.dayofweek == 6)
    df.loc[m, "kwh"] = df.loc[m, "kwh"].clip(lower=0) + 11.0
    # 4) A single spike on OPD (faulty heater) 3 days ago, 4 hours
    t0 = (last - pd.Timedelta(days=3)).floor("D") + pd.Timedelta(hours=13)
    m = (df.meter == "Ground Floor - OPD") & (df.timestamp >= t0) & (df.timestamp < t0 + pd.Timedelta(hours=4))
    df.loc[m, "kwh"] += 45.0

    df["kwh"] = df["kwh"].clip(lower=0).round(2)
    df["pf"] = df["pf"].round(3)
    temp_map = pd.Series(np.round(temp, 1), index=ts)
    df["temp_c"] = df["timestamp"].map(temp_map)
    return df


MAX_GAP_HOURS = 6          # short meter outages are interpolated; longer ones stay missing
MAX_ROWS = 2_000_000       # guards the free server's memory against oversized uploads
MAX_METERS = 200
MAX_NAME_LEN = 60


class DataError(ValueError):
    """A problem with an uploaded file, worded for the person who uploaded it."""


def load_csv(file, report: dict | None = None) -> pd.DataFrame:
    """Load a user CSV in long format (timestamp, meter, kwh[, pf, temp_c]).

    A wide CSV (timestamp + one column per meter) is also accepted. Any interval is
    resampled to hourly. Missing hours stay missing (never counted as zero use);
    gaps of up to MAX_GAP_HOURS are interpolated. Pass a dict as `report` to receive
    a short data-quality summary.
    """
    rep = report if report is not None else {}
    try:
        raw = pd.read_csv(file)
    except pd.errors.EmptyDataError:
        raise DataError("The file is empty.")
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise DataError("This doesn't look like a CSV file. Export the meter data as CSV and try again.")
    known = {"timestamp", "meter", "kwh", "pf", "temp_c"}
    raw = raw.rename(columns={c: str(c).lower().strip() for c in raw.columns if str(c).lower().strip() in known})
    if "timestamp" not in raw.columns:
        raise DataError("The CSV needs a 'timestamp' column (date and time of each reading).")
    if not REQUIRED_COLS.issubset(raw.columns):
        value_cols = [c for c in raw.columns if c not in ("timestamp", "pf", "temp_c", "meter")]
        if not value_cols:
            raise DataError("No meter columns found. Use columns timestamp, meter, kwh, or one kWh column per meter.")
        raw = raw.melt(id_vars=["timestamp"], value_vars=value_cols, var_name="meter", value_name="kwh")
    if len(raw) > MAX_ROWS:
        raise DataError(f"The file has {len(raw):,} readings; the limit is {MAX_ROWS:,}. Upload a shorter period.")
    rep["rows_read"] = int(len(raw))

    ts = pd.to_datetime(raw["timestamp"], errors="coerce", utc=False, format="mixed")
    if getattr(ts.dt, "tz", None) is not None:          # keep local wall-clock time
        ts = ts.dt.tz_localize(None)
    raw["timestamp"] = ts
    bad_ts = int(raw["timestamp"].isna().sum())
    # meter names are shown on screen and sent to the AI model: keep them short and printable
    raw["meter"] = (raw["meter"].astype(str).str.replace(r"[\x00-\x1f\x7f<>`]", "", regex=True)
                    .str.strip().str.slice(0, MAX_NAME_LEN))
    if raw["meter"].nunique() > MAX_METERS:
        raise DataError(f"Found {raw['meter'].nunique():,} meters; the limit is {MAX_METERS}.")
    raw["kwh"] = pd.to_numeric(raw["kwh"], errors="coerce")
    negative = int((raw["kwh"] < 0).sum())
    raw.loc[raw["kwh"] < 0, "kwh"] = np.nan                 # a meter can't use negative energy
    for col in ("pf", "temp_c"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce") if col in raw.columns else np.nan
    raw.loc[(raw["pf"] <= 0) | (raw["pf"] > 1), "pf"] = np.nan
    raw = raw.dropna(subset=["timestamp", "kwh"])
    if raw.empty:
        raise DataError("No usable rows: check that timestamps are dates and kWh values are numbers.")
    rep.update(bad_timestamps=bad_ts, negative_readings=negative)

    # resample to hourly per meter; min_count=1 keeps a missing hour missing instead of 0
    hourly = (raw.set_index("timestamp").groupby("meter")
                 .resample("h").agg({"kwh": lambda x: x.sum(min_count=1), "pf": "mean", "temp_c": "mean"}))
    hourly = hourly.reset_index()
    missing_before = int(hourly["kwh"].isna().sum())
    hourly["kwh"] = (hourly.groupby("meter")["kwh"]
                     .transform(lambda s: s.interpolate(limit=MAX_GAP_HOURS, limit_area="inside")))
    filled = missing_before - int(hourly["kwh"].isna().sum())
    hourly = hourly.dropna(subset=["kwh"])
    rep.update(meters=int(hourly["meter"].nunique()), hours=int(hourly["timestamp"].nunique()),
               gaps_filled=int(filled), hours_still_missing=int(missing_before - filled),
               start=str(hourly["timestamp"].min()), end=str(hourly["timestamp"].max()))
    if hourly["timestamp"].nunique() < 48:
        raise DataError("Need at least 2 days of readings to analyse a building.")
    return hourly[["timestamp", "meter", "kwh", "pf", "temp_c"]].sort_values(["meter", "timestamp"]).reset_index(drop=True)


def total_series(df: pd.DataFrame) -> pd.DataFrame:
    """Building-level hourly total (main incomer).

    An hour where any meter has no reading would look like a sudden drop, so it is
    left missing and filled by interpolation (up to a day); longer gaps are dropped.
    """
    n_meters = df["meter"].nunique()
    g = df.groupby("timestamp")
    t = pd.DataFrame({"kwh": g["kwh"].sum(min_count=1).where(g["kwh"].count() == n_meters),
                      "temp_c": g["temp_c"].mean()})
    full = pd.date_range(t.index.min(), t.index.max(), freq="h")
    t = t.reindex(full)
    t["kwh"] = t["kwh"].interpolate(limit=24, limit_area="inside")
    t["temp_c"] = t["temp_c"].interpolate(limit_area="inside")
    t = t.dropna(subset=["kwh"]).rename_axis("timestamp").reset_index()
    return t
