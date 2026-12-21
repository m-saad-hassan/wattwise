import numpy as np
import pandas as pd
import pytest

from core.data import DataError, load_csv, total_series


def recent(sample, days=40):
    return sample[sample.timestamp > sample.timestamp.max() - pd.Timedelta(days=days)]


def test_long_and_wide_csv_give_same_data(sample, write_csv):
    d = recent(sample)
    a = load_csv(write_csv(d[["timestamp", "meter", "kwh"]], "long.csv"))
    wide = d.pivot_table(index="timestamp", columns="meter", values="kwh").reset_index()
    b = load_csv(write_csv(wide, "wide.csv"))
    assert a.meter.nunique() == b.meter.nunique() == 6
    assert a.kwh.sum() == pytest.approx(b.kwh.sum())


def test_header_case_is_ignored_and_meter_names_kept(sample, write_csv):
    d = recent(sample)[["timestamp", "meter", "kwh"]].rename(columns=str.upper)
    out = load_csv(write_csv(d))
    assert "HVAC & Chillers" in set(out.meter)


def test_missing_hours_are_not_counted_as_zero(sample, write_csv):
    d = recent(sample)
    holed = d.drop(d.sample(frac=0.2, random_state=1).index)
    rep = {}
    out = load_csv(write_csv(holed), rep)
    assert (out.kwh > 0).all()                      # no fake zero-use hours
    assert rep["gaps_filled"] > 0


def test_negative_and_bad_values_are_dropped_and_reported(sample, write_csv):
    d = recent(sample).copy()
    d.loc[d.index[:30], "kwh"] = -5
    d.loc[d.index[30:40], "pf"] = 3.0
    rep = {}
    out = load_csv(write_csv(d), rep)
    assert rep["negative_readings"] == 30
    assert (out.kwh >= 0).all() and (out.pf.dropna() <= 1).all()


def test_timezone_offsets_keep_local_time(sample, write_csv):
    d = recent(sample).copy()
    d["timestamp"] = d.timestamp.dt.strftime("%Y-%m-%dT%H:%M:%S+05:00")
    out = load_csv(write_csv(d))
    assert out.timestamp.dt.tz is None
    assert out.timestamp.max() == recent(sample).timestamp.max()


def test_15_minute_data_resampled_to_hourly(sample, write_csv):
    s = recent(sample)
    s = s[s.meter == "HVAC & Chillers"].set_index("timestamp")[["kwh"]]
    q = (s.resample("15min").ffill() / 4).reset_index().assign(meter="HVAC")
    out = load_csv(write_csv(q))
    assert out.timestamp.diff().dropna().eq(pd.Timedelta(hours=1)).all()


@pytest.mark.parametrize("content,msg", [
    ("", "empty"),
    ("foo,bar\n1,2\n", "timestamp"),
    ("timestamp,meter,kwh\nnot-a-date,A,3\n", "No usable rows"),
    ("timestamp,meter,kwh\n2026-01-01 00:00,A,3\n2026-01-01 01:00,A,4\n", "2 days"),
])
def test_bad_files_give_friendly_errors(tmp_path, content, msg):
    p = tmp_path / "bad.csv"
    p.write_text(content)
    with pytest.raises(DataError, match=msg):
        load_csv(p)


def test_total_series_skips_hours_with_a_missing_meter(sample):
    d = recent(sample).copy()
    t0 = d.timestamp.max() - pd.Timedelta(days=5)
    d = d[~((d.meter == "HVAC & Chillers") & (d.timestamp == t0))]
    t = total_series(d)
    full = total_series(recent(sample))
    hour = t.set_index("timestamp").loc[t0, "kwh"]
    assert hour > 0.8 * full.set_index("timestamp").loc[t0, "kwh"]   # interpolated, not a sudden drop
    assert not np.isnan(t.kwh).any()


def test_meter_names_are_cleaned_and_capped(sample, write_csv):
    d = recent(sample, 5)[["timestamp", "meter", "kwh"]].copy()
    d["meter"] = d["meter"].map(lambda m: "<script>x</script>`" + m * 10)
    out = load_csv(write_csv(d))
    assert all("<" not in m and "`" not in m and len(m) <= 60 for m in out.meter.unique())


def test_too_many_meters_is_refused(write_csv):
    import core.data as cd
    ts = pd.date_range("2026-01-01", periods=72, freq="h")
    wide = pd.DataFrame({"timestamp": ts, **{f"m{i}": 1.0 for i in range(cd.MAX_METERS + 1)}})
    with pytest.raises(DataError, match="limit"):
        load_csv(write_csv(wide))
