"""Shared fixtures: small synthetic panels and settings, so the whole suite runs in seconds."""
import sys
from pathlib import Path

import pytest

# The scripts import each other as top-level modules (e.g. `from config import Settings`).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from config import Settings
from synthetic import PanelParams


@pytest.fixture
def small_params():
    """40 stocks over 1995-2004: 120 formation months."""
    return PanelParams(n_stocks=40, start=199501, end=200412)


@pytest.fixture
def small_settings():
    """Preview 1996-2004 (108 months), 24-month window, so n = 84 evaluation dates."""
    return Settings(preview_start=199601, preview_end=200412, window=24, validation_months=6)


@pytest.fixture
def tiny_stock(monkeypatch, tmp_path):
    """Store the given scenarios of scripts/stock.py in a temporary folder with few series:
    tiny_stock(names, reps=10, n_max=None) (n_max defaults to the scenario's own)."""
    from dataclasses import replace

    import numpy as np
    import stock
    monkeypatch.setattr(stock, 'STOCK', tmp_path)

    def make(names, reps=10, n_max=None):
        for name in names:
            scenario = stock.scenarios()[name]
            out = stock.simulate(replace(scenario, reps=reps, n_max=n_max or scenario.n_max))
            np.savez_compressed(stock.path_of(name), **out)
    return make


@pytest.fixture(autouse=True)
def no_local_stock(monkeypatch, tmp_path_factory):
    """Tests never read the stored series of data/results/stock (built only on some machines): the stock
    folder points to an empty temporary folder unless a test builds its own with tiny_stock."""
    import stock
    monkeypatch.setattr(stock, 'STOCK', tmp_path_factory.mktemp('empty_stock'))
