"""Part 0 point 16: the outside-data settings (Part 4 secondary analysis)."""
import dataclasses
import json

import pytest
from config import Settings


def test_point16_defaults():
    s = Settings()
    assert s.outside_model == 'mlp' and s.outside_robustness == 'linear'
    assert s.outside_hidden == (64, 64) and s.outside_seed == 0


def test_hidden_layers_round_trip_through_json():
    s = dataclasses.replace(Settings(), outside_hidden=[32, 16])
    assert s.outside_hidden == (32, 16)
    assert Settings(**json.loads(json.dumps(s.to_dict()))) == s


@pytest.mark.parametrize('change', [{'outside_model': 'forest'}, {'outside_robustness': 'mean'},
                                    {'outside_hidden': ()}, {'outside_hidden': (64, 0)},
                                    {'outside_hidden': (64.5,)}])
def test_invalid_outside_settings_are_rejected(change):
    with pytest.raises(ValueError):
        Settings(**change)
