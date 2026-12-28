import numpy as np
import pandas as pd
import pytest

from shaula.scripts.plant_transits import found_row, generate, plant


def test_flux_outside_dips_is_unchanged():
    flux = np.array([0.97, 1.0, 1.02])
    out = plant(np.array([0, 1, 2]), flux, 4, 1, 0.001, 0.1)
    np.testing.assert_array_equal(out[[0, 2]], flux[[0, 2]])
    assert flux[1] == 1


def test_depth_at_mid_dip():
    out = plant(np.array([1.0]), np.ones(1), 4, 1, 0.001, 0.1)
    assert 1 - out[0] == pytest.approx(0.001, rel=0.01)


@pytest.mark.parametrize(
    "period,epoch,want",
    [(4.03, 1.04, 0), (4.05, 1, None), (8, 1, None), (4, 1.11, None), (4, 9, 0)],
)
def test_found_needs_period_and_dip_time(period, epoch, want):
    table = pd.DataFrame({"period_days": [period], "t0": [epoch]})
    assert found_row(table, pd.DataFrame(), 4, 1, 0.1) == want


def test_a_signal_the_star_already_had_is_not_counted():
    table = pd.DataFrame({"period_days": [4.0], "t0": [1.0]})
    assert found_row(table, table, 4, 1, 0.1) is None


@pytest.mark.parametrize("kind,lower,upper", [("clear", 12, 25), ("weak", 7.1, 9)])
def test_expected_mes_and_dip_coverage(kind, lower, upper):
    t = np.arange(0, 60, 1 / 720)
    flux = 1 + np.random.default_rng(20261227).normal(0, 0.001, len(t))
    x = generate(t, flux, 1.0, kind, 1)
    assert lower <= x["expected_mes"] <= upper
    assert 1 <= x["period_days"] <= 20
    assert x["n_dips"] >= 3
