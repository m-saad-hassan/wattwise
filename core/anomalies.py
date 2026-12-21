"""Waste and anomaly detection against a learned per-meter baseline, with costed fixes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .tariff import Tariff, cost_frame

MIN_ISSUE_KWH = 50     # an event group must waste at least this much in the window to be reported

# Typical corrective actions, with indicative one-off cost in PKR (editable assumptions).
ACTIONS = {
    "after_hours": ("Re-enable the BMS/EMS night schedule (setback 22:00-06:00) and audit manual overrides.", 25_000),
    "weekend":     ("Add a Sunday schedule or occupancy sensors so loads switch off when areas are empty.", 60_000),
    "spike":       ("Inspect the circuit for a faulty or unauthorised appliance; add a kW alarm on this board.", 15_000),
    "daytime":     ("Check set-points and equipment cycling; compare with the same hour on normal days.", 20_000),
    "low_pf":      ("Repair or resize the capacitor bank / add automatic power-factor correction (APFC).", 180_000),
}


def _daytype(ts: pd.Series) -> pd.Series:
    return np.where(ts.dt.dayofweek == 6, "sun", "wkd")


def baseline(df: pd.DataFrame, analysis_days: int = 30) -> pd.DataFrame:
    """Median kWh per meter x day-type x hour, learned from data before the analysis window."""
    cutoff = df.timestamp.max() - pd.Timedelta(days=analysis_days)
    ref = df[df.timestamp <= cutoff]
    if ref.timestamp.nunique() < 24 * 21:          # not enough history -> robust median of everything
        ref = df
    ref = ref.assign(daytype=_daytype(ref.timestamp), hour=ref.timestamp.dt.hour)
    return ref.groupby(["meter", "daytype", "hour"])["kwh"].median().rename("baseline").reset_index()


def _pattern(hours: pd.Series) -> str:
    """Label a run of consecutive flagged hours by where most of it falls."""
    h, dow = hours.dt.hour, hours.dt.dayofweek
    day = (h >= 7) & (h < 21)
    if (dow == 6).mean() >= 0.5 and (day & (dow == 6)).any():
        return "weekend"
    if (~day).mean() >= 0.6:
        return "after_hours"
    if len(hours) <= 6:
        return "spike"
    return "daytime"


def detect(df: pd.DataFrame, tariff: Tariff, analysis_days: int = 30) -> dict:
    """Return hourly flags and a ranked list of costed issues for the last `analysis_days`."""
    base = baseline(df, analysis_days)
    start = df.timestamp.max() - pd.Timedelta(days=analysis_days)
    win = df[df.timestamp > start].copy()
    win["daytype"] = _daytype(win.timestamp)
    win["hour"] = win.timestamp.dt.hour
    win = win.merge(base, on=["meter", "daytype", "hour"], how="left")
    win["baseline"] = win["baseline"].fillna(win["kwh"])
    win = cost_frame(win, tariff)
    win["excess_kwh"] = (win.kwh - win.baseline).clip(lower=0)
    win["flag"] = (win.kwh > win.baseline * 1.3) & (win.excess_kwh > np.maximum(3.0, 0.15 * win.baseline))
    win["excess_pkr"] = np.where(win.flag, win.excess_kwh * win.rate, 0.0)

    # group consecutive flagged hours per meter into runs and label each run's pattern
    flags = win[win.flag].sort_values(["meter", "timestamp"]).copy()
    issues = []
    if not flags.empty:
        flags["gap"] = flags.groupby("meter").timestamp.diff() != pd.Timedelta(hours=1)
        flags["run"] = flags.gap.cumsum()
        runs = flags.groupby("run").agg(meter=("meter", "first"), start=("timestamp", "min"),
                                         hours=("timestamp", "size"), excess_kwh=("excess_kwh", "sum"),
                                         excess_pkr=("excess_pkr", "sum"))
        runs["pattern"] = flags.groupby("run").timestamp.apply(_pattern)
        for (meter, pattern), g in runs.groupby(["meter", "pattern"]):
            days_seen = g.start.dt.normalize().nunique()
            ex_kwh, ex_pkr = float(g.excess_kwh.sum()), float(g.excess_pkr.sum())
            if ex_kwh < MIN_ISSUE_KWH:          # too small to be worth a technician's visit
                continue
            monthly = ex_pkr * 30 / analysis_days
            action, fix_cost = ACTIONS[pattern]
            issues.append({
                "meter": meter, "type": pattern, "occurrences": int(len(g)), "days_affected": int(days_seen),
                "hours": int(g.hours.sum()), "first_seen": str(g.start.min()), "last_seen": str(g.start.max()),
                "excess_kwh": round(ex_kwh, 1), "excess_cost_pkr": round(ex_pkr),
                "monthly_saving_pkr": round(monthly), "action": action, "fix_cost_pkr": fix_cost,
                "payback_months": round(fix_cost / monthly, 1) if monthly > 0 else None,
            })

    # power factor: compare the last 14 days with the meter's threshold
    recent = win[win.timestamp > win.timestamp.max() - pd.Timedelta(days=14)]
    for meter, g in recent.groupby("meter"):
        if g.pf.notna().any():
            pf = float(g.pf.mean())
            if pf < tariff.pf_threshold:
                points = (tariff.pf_threshold - pf) * 100
                monthly_pen = float(g.cost_pkr.sum()) * 30 / 14 * tariff.pf_penalty_per_point * points
                hist_pf = float(df[(df.meter == meter) & (df.timestamp <= start)].pf.mean())
                action, fix_cost = ACTIONS["low_pf"]
                issues.append({
                    "meter": meter, "type": "low_pf", "occurrences": 1, "days_affected": 14, "hours": len(g),
                    "first_seen": str(g.timestamp.min()), "last_seen": str(g.timestamp.max()),
                    "avg_pf_recent": round(pf, 3), "avg_pf_before": round(hist_pf, 3) if not np.isnan(hist_pf) else None,
                    "excess_kwh": 0.0, "excess_cost_pkr": round(monthly_pen * analysis_days / 30),
                    "monthly_saving_pkr": round(monthly_pen), "action": action, "fix_cost_pkr": fix_cost,
                    "payback_months": round(fix_cost / monthly_pen, 1) if monthly_pen > 0 else None,
                })

    issues.sort(key=lambda r: -r["monthly_saving_pkr"])
    for i, r in enumerate(issues, 1):
        r["id"] = f"W{i:02d}"
    return {"hourly": win, "issues": issues,
            "total_monthly_saving_pkr": int(sum(r["monthly_saving_pkr"] for r in issues))}
