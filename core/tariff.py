"""Time-of-use tariff and bill calculation (Pakistan-style commercial TOU).

All rates are editable assumptions; users should copy the figures from their own latest bill.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Tariff:
    peak_rate: float = 58.0          # PKR / kWh during peak hours (incl. surcharges, assumption)
    offpeak_rate: float = 49.0       # PKR / kWh off-peak (assumption)
    winter_peak: tuple = (17, 21)    # Nov-Feb peak window [start, end)
    summer_peak: tuple = (18, 22)    # Mar-Oct peak window
    pf_threshold: float = 0.90       # below this, a low-power-factor penalty applies
    pf_penalty_per_point: float = 0.02  # +2% of energy charge per 0.01 below threshold (assumption)
    co2_kg_per_kwh: float = 0.45     # grid emission factor (assumption)

    def is_peak(self, ts: pd.Series) -> np.ndarray:
        m = ts.dt.month
        h = ts.dt.hour
        winter = m.isin([11, 12, 1, 2])
        ws, we = self.winter_peak
        ss, se = self.summer_peak
        return np.where(winter, (h >= ws) & (h < we), (h >= ss) & (h < se))

    def rate(self, ts: pd.Series) -> np.ndarray:
        return np.where(self.is_peak(ts), self.peak_rate, self.offpeak_rate)


def cost_frame(df: pd.DataFrame, tariff: Tariff) -> pd.DataFrame:
    out = df.copy()
    out["peak"] = tariff.is_peak(out["timestamp"])
    out["rate"] = tariff.rate(out["timestamp"])
    out["cost_pkr"] = out["kwh"] * out["rate"]
    return out


def bill(df: pd.DataFrame, tariff: Tariff, start=None, end=None) -> dict:
    """Bill for a period: energy, peak/off-peak split, PF penalty per meter, CO2."""
    d = df
    if start is not None:
        d = d[d.timestamp >= pd.Timestamp(start)]
    if end is not None:
        d = d[d.timestamp < pd.Timestamp(end)]
    c = cost_frame(d, tariff)
    energy = float(c.cost_pkr.sum())
    penalty = 0.0
    per_meter = []
    for meter, g in c.groupby("meter"):
        pf = g["pf"].mean() if g["pf"].notna().any() else np.nan
        pen = 0.0
        if not np.isnan(pf) and pf < tariff.pf_threshold:
            points = (tariff.pf_threshold - pf) * 100
            pen = g.cost_pkr.sum() * tariff.pf_penalty_per_point * points
        penalty += pen
        per_meter.append({
            "meter": meter,
            "kwh": round(float(g.kwh.sum()), 1),
            "cost_pkr": round(float(g.cost_pkr.sum())),
            "avg_pf": None if np.isnan(pf) else round(float(pf), 3),
            "pf_penalty_pkr": round(pen),
        })
    kwh = float(c.kwh.sum())
    return {
        "period_start": str(c.timestamp.min()), "period_end": str(c.timestamp.max()),
        "total_kwh": round(kwh, 1),
        "peak_kwh": round(float(c.loc[c.peak, "kwh"].sum()), 1),
        "offpeak_kwh": round(float(c.loc[~c.peak, "kwh"].sum()), 1),
        "energy_cost_pkr": round(energy),
        "pf_penalty_pkr": round(penalty),
        "total_cost_pkr": round(energy + penalty),
        "co2_tonnes": round(kwh * tariff.co2_kg_per_kwh / 1000, 2),
        "per_meter": sorted(per_meter, key=lambda r: -r["cost_pkr"]),
    }
