"""Settings: defaults, derived quantities and validation."""
import dataclasses
import json

import pytest
from config import Settings, _months_between


def test_defaults_match_part0_choices():
    s = Settings()
    assert (s.preview_start, s.preview_end, s.window) == (200001, 201912, 60)
    assert s.preview_months == 240 and s.n_eval == 180
    assert s.utility == 'log' and s.eta is None
    assert len(s.alphas) == 11 and s.alphas[0] == pytest.approx(1e-3) and s.alphas[-1] == pytest.approx(1e2)


@pytest.mark.parametrize(('start', 'end', 'months'), [(200001, 200001, 1), (200001, 200012, 12),
                                                      (199911, 200002, 4), (200001, 201912, 240)])
def test_months_between_is_inclusive(start, end, months):
    assert _months_between(start, end) == months


def test_replace_creates_validated_copy():
    s = dataclasses.replace(Settings(), window=20)
    assert s.window == 20 and s.n_eval == 220
    with pytest.raises(ValueError):
        dataclasses.replace(Settings(), window=5)


def test_settings_are_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Settings().window = 20


def test_settings_round_trip_through_json():
    """A run's saved settings can be loaded back into identical Settings."""
    s = Settings(utility='exp', eta=2.0, window=36)
    assert Settings(**json.loads(json.dumps(s.to_dict()))) == s


@pytest.mark.parametrize('kwargs', [
    {'window': 12},                                   # window not longer than validation block
    {'window': 240},                                  # preview not longer than window
    {'validation_months': 0},
    {'preview_start': 200013},
    {'preview_end': 200000},
    {'preview_start': 202001},                        # end before start
    {'alphas': ()},
    {'alphas': (0.1, 0.0)},
    {'cost_bps': -1},
    {'utility': 'crra'},
    {'utility': 'exp'},                               # exp needs an explicit eta
    {'utility': 'exp', 'eta': 0.0},
    {'eta': 1.0},                                     # eta without exp utility
])
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_part0_inference_and_data_defaults():
    s = Settings()
    assert s.min_feature_coverage == 0.10
    assert s.ewc_terms == 8 and s.confidence == 0.95


@pytest.mark.parametrize('change', [{'min_feature_coverage': -0.1}, {'min_feature_coverage': 1.0},
                                    {'ewc_terms': 0}, {'ewc_terms': 8.5}, {'confidence': 0.8}])
def test_part0_inference_and_data_settings_are_validated(change):
    with pytest.raises(ValueError):
        Settings(**change)


def test_sided_defaults_to_the_confirmed_two_sided_rule():
    assert Settings().sided == 'two'
    one = Settings(sided='lower', confidence=0.95)
    assert one.sided == 'lower'
    Settings(sided='lower', confidence=0.80)


@pytest.mark.parametrize('change', [{'sided': 'upper'}, {'sided': 'lower', 'confidence': 0.99},
                                    {'sided': 'two', 'confidence': 0.80}])
def test_sided_and_level_must_match(change):
    with pytest.raises(ValueError):
        Settings(**change)
