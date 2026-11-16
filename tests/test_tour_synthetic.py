"""Guided tour figure of the synthetic panel: it is drawn and its quoted numbers are sensible."""
import numpy as np
import pytest
from tour_synthetic import autocorrelations, tour


def test_autocorrelations_of_a_known_series():
    y = np.tile([1.0, -1.0], 50)                      # alternating: lag 1 = -1, lag 2 = +1 (up to n)
    acf = autocorrelations(y, lags=2)
    assert acf[0] == pytest.approx(-0.99) and acf[1] == pytest.approx(0.98)


def test_tour_draws_the_figure_and_reports_its_numbers(small_params, small_settings, tmp_path):
    facts = tour(small_params, small_settings, seed=0, path=tmp_path / 'tour.pdf')
    assert (tmp_path / 'tour.pdf').stat().st_size > 0
    assert facts['missing_z'] == pytest.approx(0.15, abs=0.02)
    assert 0 < facts['r2_true_signal'] < 0.05          # the signal is real but faint
    assert facts['mean_y_useful'] > facts['mean_y_useless']
