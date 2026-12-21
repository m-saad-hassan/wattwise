import pandas as pd
import pytest

from core.anomalies import detect
from core.data import total_series
from core.forecast import forecast
from core.tariff import Tariff, bill


def test_sample_numbers_match_the_slides(sample, tariff):
    w = detect(sample, tariff)
    assert len(w["issues"]) == 4
    assert w["total_monthly_saving_pkr"] == 330449
    assert {i["type"] for i in w["issues"]} == {"after_hours", "low_pf", "weekend", "spike"}


def test_forecast_accuracy_on_sample(sample):
    f = forecast(total_series(sample))
    assert f["mape"] == pytest.approx(4.14, abs=0.05)
    assert len(f["future"]) == 168 and (f["future"].forecast_kwh >= 0).all()


def test_forecast_refuses_short_data(sample):
    short = sample[sample.timestamp > sample.timestamp.max() - pd.Timedelta(days=10)]
    with pytest.raises(ValueError, match="21 days"):
        forecast(total_series(short))


def test_bill_split_and_penalty(sample, tariff):
    b = bill(sample, tariff, start=sample.timestamp.max() - pd.Timedelta(days=30))
    assert b["peak_kwh"] + b["offpeak_kwh"] == pytest.approx(b["total_kwh"], rel=1e-6)
    assert b["pf_penalty_pkr"] > 0                                  # failed capacitor bank on the pumps
    assert b["total_cost_pkr"] == b["energy_cost_pkr"] + b["pf_penalty_pkr"]


def test_higher_tariff_raises_bill(sample):
    lo = bill(sample, Tariff(peak_rate=50, offpeak_rate=40))["total_cost_pkr"]
    hi = bill(sample, Tariff(peak_rate=70, offpeak_rate=60))["total_cost_pkr"]
    assert hi > lo


def test_clean_building_has_no_waste(tariff):
    from core.data import generate_sample
    d = generate_sample(days=90, end="2026-12-19", seed=3)
    # the planted faults all sit in the last 4 weeks; cut them off to get a healthy building
    d = d[d.timestamp < d.timestamp.max() - pd.Timedelta(days=35)]
    w = detect(d, tariff)
    assert w["total_monthly_saving_pkr"] < 20000 and all(i["type"] != "low_pf" for i in w["issues"])
