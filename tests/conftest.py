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
