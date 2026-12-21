"""LightGBM demand forecasting with lag features and recursive multi-step prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

MIN_HOURS = 24 * 21          # 3 weeks: enough for the one-week lag plus a one-week back-test
FEATURES = ["hour", "dow", "is_sunday", "month", "temp_c", "lag_24", "lag_48", "lag_168", "roll_24", "roll_168"]


def _calendar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df.timestamp.dt.hour
    df["dow"] = df.timestamp.dt.dayofweek
    df["is_sunday"] = (df.dow == 6).astype(int)
    df["month"] = df.timestamp.dt.month
    return df


def _lags(y: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "lag_24": y.shift(24), "lag_48": y.shift(48), "lag_168": y.shift(168),
        "roll_24": y.shift(24).rolling(24).mean(), "roll_168": y.shift(24).rolling(168).mean(),
    })


def build_features(series: pd.DataFrame) -> pd.DataFrame:
    s = _calendar(series.sort_values("timestamp").reset_index(drop=True))
    s = pd.concat([s, _lags(s["kwh"])], axis=1)
    s["temp_c"] = s["temp_c"].fillna(s["temp_c"].mean() if s["temp_c"].notna().any() else 20.0)
    return s


def _train(feat: pd.DataFrame) -> lgb.LGBMRegressor:
    train = feat.dropna(subset=FEATURES + ["kwh"])
    model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                              min_child_samples=20, subsample=0.9, subsample_freq=1,
                              colsample_bytree=0.9, verbose=-1, random_state=42)
    model.fit(train[FEATURES], train["kwh"])
    return model


def _recursive(model, history: pd.DataFrame, future_ts: pd.DatetimeIndex, future_temp: np.ndarray) -> np.ndarray:
    """Predict hour by hour; each prediction feeds the lags of later hours."""
    hist = history[["timestamp", "kwh", "temp_c"]].copy()
    fut = pd.DataFrame({"timestamp": future_ts, "kwh": np.nan, "temp_c": future_temp})
    full = pd.concat([hist, fut], ignore_index=True)
    n_hist = len(hist)
    # lags >= 24h, so predict one day (24 steps) at a time
    for start in range(n_hist, len(full), 24):
        feat = build_features(full)
        idx = list(range(start, min(start + 24, len(full))))
        full.loc[idx, "kwh"] = model.predict(feat.loc[idx, FEATURES])
    return full["kwh"].values[n_hist:]


def _future_temp(series: pd.DataFrame, future_ts: pd.DatetimeIndex) -> np.ndarray:
    """Weather assumption: same hour, mean of the last 7 days (no external API needed)."""
    last = series.tail(168)
    by_hour = last.groupby(last.timestamp.dt.hour)["temp_c"].mean()
    if by_hour.isna().all():
        return np.full(len(future_ts), 20.0)
    temps = future_ts.hour.map(by_hour).values.astype(float)
    return np.where(np.isnan(temps), np.nanmean(temps) if not np.isnan(temps).all() else 20.0, temps)


def forecast(series: pd.DataFrame, horizon_hours: int = 168, holdout_hours: int = 168) -> dict:
    """series: hourly building total with columns timestamp, kwh, temp_c.

    Returns validation MAPE (walk-forward on the last `holdout_hours`), the fitted history,
    and a future forecast of `horizon_hours`.
    """
    series = series.sort_values("timestamp").drop_duplicates("timestamp")
    # put every hour on the grid so lag features always mean "same hour yesterday / last week"
    series = series.set_index("timestamp").asfreq("h").rename_axis("timestamp").reset_index()
    if series["kwh"].notna().sum() < MIN_HOURS:
        raise ValueError(f"The forecast needs at least {MIN_HOURS // 24} days of hourly data.")
    # --- validation: train on everything before the holdout, forecast it recursively
    train_part = series.iloc[:-holdout_hours]
    test_part = series.iloc[-holdout_hours:]
    m_val = _train(build_features(train_part))
    val_pred = _recursive(m_val, train_part, pd.DatetimeIndex(test_part.timestamp), test_part.temp_c.values)
    actual = test_part.kwh.values
    ok = ~np.isnan(actual) & (actual > 0)
    mape = float(np.mean(np.abs(actual[ok] - val_pred[ok]) / actual[ok]) * 100) if ok.any() else float("nan")
    # --- final model on all data, forecast forward
    model = _train(build_features(series))
    last_ts = series.timestamp.iloc[-1]
    future_ts = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")
    fut_pred = _recursive(model, series, future_ts, _future_temp(series, future_ts))
    importance = sorted(zip(FEATURES, model.feature_importances_.tolist()), key=lambda x: -x[1])
    return {
        "mape": round(mape, 2),
        "validation": pd.DataFrame({"timestamp": test_part.timestamp.values, "actual": actual, "predicted": val_pred}),
        "future": pd.DataFrame({"timestamp": future_ts, "forecast_kwh": np.clip(fut_pred, 0, None)}),
        "importance": importance,
    }
