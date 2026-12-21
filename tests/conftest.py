import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.data import generate_sample  # noqa: E402
from core.tariff import Tariff  # noqa: E402


@pytest.fixture(scope="session")
def sample():
    return generate_sample(days=120, end="2026-12-19")


@pytest.fixture
def tariff():
    return Tariff()


@pytest.fixture
def write_csv(tmp_path):
    def _write(df: pd.DataFrame, name="data.csv"):
        p = tmp_path / name
        df.to_csv(p, index=False)
        return p
    return _write
