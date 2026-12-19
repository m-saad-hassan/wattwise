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


def load_csv(file) -> pd.DataFrame:
    """Load a user CSV in long format (timestamp, meter, kwh[, pf, temp_c]).
    A wide CSV (timestamp + one column per meter) is also accepted."""
    raw = pd.read_csv(file)
    known = {"timestamp", "meter", "kwh", "pf", "temp_c"}
    raw = raw.rename(columns={c: c.lower().strip() for c in raw.columns if c.lower().strip() in known})
    if "timestamp" not in raw.columns:
        raise ValueError("CSV needs a 'timestamp' column.")
    if not REQUIRED_COLS.issubset(raw.columns):
        value_cols = [c for c in raw.columns if c not in ("timestamp", "pf", "temp_c")]
        raw = raw.melt(id_vars=["timestamp"], value_vars=value_cols, var_name="meter", value_name="kwh")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw["kwh"] = pd.to_numeric(raw["kwh"], errors="coerce")
    if "pf" not in raw.columns:
        raw["pf"] = np.nan
    if "temp_c" not in raw.columns:
        raw["temp_c"] = np.nan
    raw = raw.dropna(subset=["kwh"])
    # resample to hourly per meter
    out = (raw.set_index("timestamp").groupby("meter")
              .resample("h").agg({"kwh": "sum", "pf": "mean", "temp_c": "mean"})
              .reset_index())
    return out[["timestamp", "meter", "kwh", "pf", "temp_c"]]


def total_series(df: pd.DataFrame) -> pd.DataFrame:
    """Building-level hourly total (main incomer)."""
    t = df.groupby("timestamp").agg(kwh=("kwh", "sum"), temp_c=("temp_c", "mean")).reset_index()
    return t
