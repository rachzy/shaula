"""The sharper ephemeris and its errors, beside the candidate rows."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from ..timing import _clean, _Filter, fit_timing, timing_for_rows

CADENCE = 10.0 / 1440.0
PERIOD, EPOCH, DURATION = 3.217, 1501.3, 0.12


def _curve(
    rng, starts=(1500.0,), noise=6e-4, depth=0.003, period=PERIOD, shifts=None
):
    """27-day sectors with trapezoid dips; ``shifts`` moves single dips."""
    time = np.concatenate([np.arange(s, s + 26.0, CADENCE) for s in starts])
    orbit = np.round((time - EPOCH) / period).astype(int)
    centre = EPOCH + orbit * period
    if shifts is not None:
        centre = centre + shifts[orbit]
    dip = np.clip((0.5 * DURATION - np.abs(time - centre)) / 0.02, 0, 1)
    return time, 1.0 - depth * dip + rng.normal(0, noise, time.size)


def _pull(fit, period=PERIOD):
    return (fit.period_days - period) / fit.period_err_days


def test_errors_match_the_scatter_of_the_fits():
    pulls, epochs, far = [], [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        time, flux = _curve(rng, starts=(1500.0, 1527.0))
        start = PERIOD * (1 + rng.uniform(-3e-4, 3e-4))
        fit = fit_timing(time, flux, start, EPOCH + 0.01, DURATION * 1.1)
        pulls.append(_pull(fit))
        orbit = round((fit.epoch - EPOCH) / PERIOD)
        epochs.append((fit.epoch - EPOCH - orbit * PERIOD) / fit.epoch_err_days)
        back = -600 - orbit
        predicted = fit.epoch + back * fit.period_days
        far.append((predicted - EPOCH + 600 * PERIOD) / fit.error_at(back))
    for values in (pulls, epochs, far):
        within = np.abs(values)
        assert 0.5 <= np.mean(within < 1) <= 0.87
        assert np.mean(within < 2) >= 0.87


def test_the_epoch_sits_mid_data_where_the_errors_are_not_linked():
    time, flux = _curve(np.random.default_rng(1), starts=(1500.0, 1527.0, 1554.0))
    fit = fit_timing(time, flux, PERIOD, EPOCH, DURATION, mission="TESS")
    assert abs(fit.epoch - 1540.0) < 8.0
    link = fit.period_epoch_cov_days2 / (fit.period_err_days * fit.epoch_err_days)
    assert abs(link) < 0.15
    assert fit.n_dips == 25
    assert (fit.data_start, fit.data_end) == (time[0], time[-1])
    assert (fit.time_system, fit.bjd_offset) == ("BTJD", 2457000.0)


def test_a_miscounted_orbit_across_a_long_gap_is_corrected():
    # TOI-624: two sectors 1,800 d apart, period off by one orbit in the gap.
    time, flux = _curve(np.random.default_rng(2), starts=(1500.0, 3300.0))
    wrong = PERIOD * (1 + 1 / 560)
    fit = fit_timing(time, flux, wrong, EPOCH, DURATION)
    assert abs(fit.period_days / PERIOD - 1) < 5e-6
    assert abs(_pull(fit)) < 3
    assert fit.alias_probability < 0.05


def test_an_orbit_count_the_data_cannot_settle_is_flagged():
    rng = np.random.default_rng(3)
    time, flux = _curve(rng, starts=(1500.0, 4300.0), noise=6e-3)
    fit = fit_timing(time, flux, PERIOD, EPOCH, DURATION)
    assert fit.alias_probability > 0.05


def test_two_far_apart_dips_leave_the_orbit_count_open():
    # Dips 500 d apart fit 49, 50 or 51 orbits; the 12-day windows cannot tell.
    rng = np.random.default_rng(9)
    time = np.concatenate([np.arange(c - 6, c + 6, CADENCE) for c in (1506.0, 2006.0)])
    dip = np.minimum(np.abs(time - 1506.0), np.abs(time - 2006.0)) < 0.06
    flux = 1.0 - 0.01 * dip + rng.normal(0, 3e-4, time.size)
    fit = fit_timing(time, flux, 10.0, 1506.0, DURATION)
    assert fit.period_days == pytest.approx(10.0, abs=1e-3)
    assert fit.alias_probability > 0.4


def test_a_dip_beside_a_short_gap_keeps_its_data():
    time = np.arange(1500.0, 1512.0, CADENCE)
    keep = (time < 1505.0) | (time > 1505.55)
    rng = np.random.default_rng(10)
    flux = 1.0 + rng.normal(0, 3e-4, time.size)
    parts = _clean(time[keep], flux[keep], np.zeros(int(keep.sum()), bool))
    centre = np.array([1504.9])
    both, alone = (
        _Filter(p, 0.4, 0.4, 0.3, 5.0, CADENCE).at(centre)[1][0]
        for p in (parts, parts[:1])
    )
    assert alone > 0
    assert both >= alone * 0.999


def test_dips_off_a_steady_clock_widen_the_errors():
    rng = np.random.default_rng(4)
    shifts = rng.normal(0, 0.012, 100)
    steady = fit_timing(
        *_curve(np.random.default_rng(5), (1500.0, 1527.0)), PERIOD, EPOCH, DURATION
    )
    moved = fit_timing(
        *_curve(np.random.default_rng(5), (1500.0, 1527.0), shifts=shifts),
        PERIOD,
        EPOCH,
        DURATION,
    )
    assert steady.dip_scatter_days == 0.0
    assert 0.006 < moved.dip_scatter_days < 0.025
    assert moved.period_err_days > 3 * steady.period_err_days
    # One dip can be off by the scatter however well the clock is known.
    assert moved.error_at(0) >= moved.dip_scatter_days


def test_correlated_noise_widens_the_errors():
    rng = np.random.default_rng(6)
    time, flux = _curve(rng, (1500.0, 1527.0))
    walk = np.convolve(rng.normal(0, 1, time.size + 12), np.ones(13) / 13, "valid")
    white = fit_timing(time, flux, PERIOD, EPOCH, DURATION)
    red = fit_timing(time, flux + 3e-3 * walk, PERIOD, EPOCH, DURATION)
    assert red.period_err_days > 1.5 * white.period_err_days


def test_rows_are_read_only_and_answered_in_order():
    time, flux = _curve(np.random.default_rng(7), (1500.0, 1527.0))
    rows = [
        {"period_days": np.nan, "t0": EPOCH, "duration_days": DURATION},
        {
            "period_days": PERIOD,
            "t0": EPOCH,
            "duration_days": DURATION,
            "detection_status": "accepted",
        },
    ]
    before = copy.deepcopy(rows)
    fits = timing_for_rows(time, flux, rows, "TESS")
    assert repr(rows) == repr(before)
    assert fits[0].n_dips == 0 and math.isnan(fits[0].period_days)
    assert abs(fits[1].period_days / PERIOD - 1) < 1e-4
    assert timing_for_rows(time, flux, [], "TESS") == []


@pytest.mark.parametrize(
    "ephemeris",
    [
        (np.nan, EPOCH, DURATION),
        (PERIOD, np.nan, DURATION),
        (PERIOD, EPOCH, 0.0),
        (PERIOD, EPOCH, 2.0),
        (20.0, EPOCH, DURATION),  # only one dip is there
    ],
)
def test_an_unusable_ephemeris_gives_an_empty_result(ephemeris):
    time, flux = _curve(np.random.default_rng(8))
    fit = fit_timing(time, flux, *ephemeris)
    assert fit.n_dips == 0
    assert math.isnan(fit.period_err_days)


def test_flat_light_does_not_crash():
    time = np.arange(1500.0, 1526.0, CADENCE)
    assert fit_timing(time, np.ones(time.size), PERIOD, EPOCH, DURATION).n_dips == 0
