"""Tests of the helpers behind the report figures (scripts/report_figures.py)."""
import pandas as pd
import pytest
from report_figures import (
    LEGEND_Y_ONLY,
    NAMES_L1,
    NAMES_P4,
    NAMES_P4L2,
    STYLE,
    Y_ONLY,
    relative_width,
)


def test_every_method_name_has_a_style():
    for names in (NAMES_L1, NAMES_P4, NAMES_P4L2):
        assert set(names.values()) <= set(STYLE)
    assert set(Y_ONLY) <= set(STYLE)


def test_legend_lists_each_y_only_method_once_and_the_benchmark():
    assert sorted(LEGEND_Y_ONLY) == sorted([*Y_ONLY, 'oracle'])


def test_colours_and_markers_are_distinct():
    styles = [(colour, marker) for _, colour, marker in STYLE.values()]
    assert len(set(styles)) == len(styles)
    assert len({colour for _, colour, _ in STYLE.values()}) == len(STYLE)


def test_relative_width_divides_by_the_oracle_of_the_same_cell():
    table = pd.DataFrame({'design': ['a', 'a', 'b', 'b'], 'n': [50, 50, 50, 50],
                          'method': ['hac', 'oracle', 'oracle', 'hac'], 'mean_width': [2.0, 4.0, 1.0, 3.0]})
    assert relative_width(table) == pytest.approx([0.5, 1.0, 1.0, 3.0])
    assert relative_width(table, ('design', 'n')) == pytest.approx([0.5, 1.0, 1.0, 3.0])
