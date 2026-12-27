"""The sharper ephemeris and its errors, beside the candidate rows."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from .. import timing as timing_module
from ..timing import _clean, _Filter, _local_posterior, fit_timing, timing_for_rows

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


@pytest.mark.parametrize("seed", [9, 10, 11, 12])
def test_strong_dips_give_one_answer_from_any_start(seed):
    # Seed 9 from 1.0003 x P once stopped short of the peak, 232 sigma off.
    time, flux = _curve(np.random.default_rng(seed), depth=0.01, noise=1e-4)
    fits = [
        fit_timing(time, flux, PERIOD * start, EPOCH, DURATION)
        for start in (1.0, 1.0003, 0.9997, 1.001, 0.999)
    ]
    for fit in fits:
        assert abs(_pull(fit)) < 3
        assert abs(fit.period_days - fits[0].period_days) < 0.05 * fit.period_err_days
        assert fit.period_err_days == pytest.approx(fits[0].period_err_days, rel=0.05)


def test_a_fit_that_does_not_settle_is_reported_as_failed(monkeypatch):
    time, flux = _curve(np.random.default_rng(9), depth=0.01, noise=1e-4)
    monkeypatch.setattr(timing_module, "_local_posterior", lambda *args: None)
    fit = fit_timing(time, flux, PERIOD, EPOCH, DURATION, mission="TESS")
    assert fit.n_dips == 0 and math.isnan(fit.period_err_days)


def test_the_posterior_grid_follows_a_peak_outside_it():
    time, flux = _curve(np.random.default_rng(9), depth=0.01, noise=1e-4)
    parts = _clean(time, flux, np.zeros(time.size, bool))
    filt = _Filter(parts, DURATION, DURATION, 1 / 3, PERIOD, CADENCE)
    orbits = np.arange(8) - 3.5
    middle = EPOCH + 3.5 * PERIOD
    near = _local_posterior(filt, orbits, PERIOD, middle, 1e-5, 1e-5)
    far = _local_posterior(filt, orbits, PERIOD + 2e-3, middle + 2e-3, 1e-5, 1e-5)
    assert far[0] == pytest.approx(near[0], abs=0.05 * near[2][0, 0] ** 0.5)
    assert far[2][0, 0] == pytest.approx(near[2][0, 0], rel=0.05)


@pytest.mark.parametrize("orbits", [49, 50, 51, 52])
@pytest.mark.parametrize("seed", [9, 10])
def test_two_strong_dips_far_apart_leave_the_orbit_count_open(orbits, seed):
    rng = np.random.default_rng(seed)
    time = np.concatenate([np.arange(c - 6, c + 6, CADENCE) for c in (1506.0, 2006.0)])
    away = np.minimum(np.abs(time - 1506.0), np.abs(time - 2006.0))
    dip = np.clip((0.06 - away) / 0.015, 0, 1)
    flux = 1.0 - 0.01 * dip + rng.normal(0, 1e-4, time.size)
    fit = fit_timing(time, flux, 500.0 / orbits, 1506.0, DURATION)
    assert fit.n_dips == 2
    assert fit.alias_probability > 0.9


@pytest.mark.parametrize("error", [MemoryError, IndexError, RuntimeError])
def test_one_failing_candidate_leaves_the_others_alone(monkeypatch, error):
    time, flux = _curve(np.random.default_rng(7), (1500.0, 1527.0))
    rows = [
        {"period_days": PERIOD * k, "t0": EPOCH, "duration_days": DURATION}
        for k in (1.0, 1.0001, 1.0002)
    ]
    before = copy.deepcopy(rows)
    alone = timing_for_rows(time, flux, rows, "TESS")
    real, calls = timing_module.fit_timing, []

    def second_fails(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise error("inside the fit")
        return real(*args, **kwargs)

    monkeypatch.setattr(timing_module, "fit_timing", second_fails)
    fits = timing_for_rows(time, flux, rows, "TESS")
    assert rows == before
    assert (fits[0], fits[2]) == (alone[0], alone[2])
    assert fits[1].n_dips == 0 and math.isnan(fits[1].period_days)
    assert (fits[1].time_system, fits[1].data_start) == ("BTJD", time[0])


def test_a_failure_before_the_fits_gives_one_empty_result_per_row(monkeypatch):
    def broken(*args):
        raise IndexError("masks")

    monkeypatch.setattr("shaula.extract_feats.sibling_gap_masks", broken)
    time, flux = _curve(np.random.default_rng(7))
    fits = timing_for_rows(time, flux, [{}, {}], "TESS")
    assert [fit.n_dips for fit in fits] == [0, 0]


def test_a_light_curve_past_the_ceiling_is_not_fitted(monkeypatch):
    # 4,000 d in 4,000 pieces with 14-minute dips: 7 million nodes per filter.
    starts = np.arange(0.0, 4000.0)
    time = np.concatenate([s + np.linspace(0, 0.4, 125) for s in starts])
    flux = 1.0 + np.random.default_rng(1).normal(0, 1e-3, time.size)

    def never(*args):
        raise AssertionError("a filter was built")

    monkeypatch.setattr(timing_module, "_Filter", never)
    fit = fit_timing(time, flux, 0.6, 0.2, 0.01)
    assert fit.n_dips == 0
    assert (fit.data_start, fit.data_end) == (time[0], time[-1])


def test_the_scan_is_counted_before_it_runs(monkeypatch):
    time, flux = _curve(np.random.default_rng(1), (1500.0, 3300.0))
    monkeypatch.setattr(timing_module, "MAX_FIT_SECONDS", 0.5)

    def never(*args, **kwargs):
        raise AssertionError("the scan ran")

    monkeypatch.setattr(timing_module, "_score", never)
    assert fit_timing(time, flux, PERIOD, EPOCH, DURATION).n_dips == 0


@pytest.mark.parametrize(
    ("offset", "system"), [(2454833.0, "BKJD"), (2457000.0, "BTJD"), (None, "BTJD")]
)
def test_the_time_system_follows_the_given_offset(offset, system):
    time, flux = _curve(np.random.default_rng(7))
    rows = [{"period_days": PERIOD, "t0": EPOCH, "duration_days": DURATION}]
    (fit,) = timing_for_rows(time, flux, rows, "TESS", offset)
    assert fit.n_dips == 8
    assert (fit.time_system, fit.bjd_offset) == (system, offset or 2457000.0)


@pytest.mark.parametrize("offset", [math.nan, 0.0, 2400000.5])
def test_an_unknown_time_zero_gives_no_timing(offset):
    time, flux = _curve(np.random.default_rng(7))
    rows = [{"period_days": PERIOD, "t0": EPOCH, "duration_days": DURATION}]
    (fit,) = timing_for_rows(time, flux, rows, "TESS", offset)
    assert fit.n_dips == 0 and math.isnan(fit.period_days)
    assert fit.time_system == "" and math.isnan(fit.data_start)


@pytest.mark.parametrize(("rounded", "low", "high"), [(False, 1.0, 1.3), (True, 2, 99)])
def test_a_dip_that_is_no_trapezoid_widens_the_errors(monkeypatch, rounded, low, high):
    # Very clean data, 100 sigma per 2-minute point, flat or limb-darkened.
    rng = np.random.default_rng(5)
    time = np.arange(1500.0, 1526.0, 2.0 / 1440.0)
    x = np.abs((time - EPOCH + PERIOD / 2) % PERIOD - PERIOD / 2) / (0.5 * DURATION)
    dip = np.clip((1 - x) / 0.25, 0, 1)
    if rounded:
        dip *= 1 - 0.4 * (1 - np.sqrt(np.clip(1 - x**2, 0, 1)))
    flux = 1 - 0.01 * dip + rng.normal(0, 1e-4, time.size)
    real, seen = timing_module._misfit, []
    monkeypatch.setattr(
        timing_module, "_misfit", lambda *args: seen.append(real(*args)) or seen[-1]
    )
    used = fit_timing(time, flux, PERIOD, EPOCH, DURATION)
    monkeypatch.setattr(timing_module, "_misfit", lambda *args: 1.0)
    ignored = fit_timing(time, flux, PERIOD, EPOCH, DURATION)
    assert low <= seen[0] <= high
    assert abs(_pull(used)) < 3
    if rounded:
        assert used.period_err_days > 1.3 * ignored.period_err_days


@pytest.mark.parametrize("scatter", [0.0, 1e-3, 3e-3])
@pytest.mark.parametrize("seed", [45, 46, 47])
def test_the_misfit_never_makes_an_error_smaller(monkeypatch, scatter, seed):
    # Seed 45 with 3e-3 once lost its dip scatter to the misfit, and 71% of the
    # error at one dip.
    shifts = np.random.default_rng(seed).normal(0, scatter, 100)
    time, flux = _curve(
        np.random.default_rng(5), depth=0.01, noise=1e-4, shifts=shifts
    )

    def errors(misfit):
        monkeypatch.setattr(timing_module, "_misfit", lambda *args: misfit)
        fit = fit_timing(time, flux, PERIOD, EPOCH, DURATION)
        orbits = np.arange(-1000, 1001) - round((fit.epoch - EPOCH) / PERIOD)
        return fit, fit.error_at(orbits)

    plain, floor = errors(1.0)
    for misfit in (1.5, 5.0, 50.0):
        fit, widened = errors(misfit)
        assert fit.period_err_days >= plain.period_err_days * (1 - 1e-9)
        assert fit.dip_scatter_days >= plain.dip_scatter_days * (1 - 1e-9)
        assert np.all(widened >= floor * (1 - 1e-9))


def test_every_filter_is_checked_before_it_is_built(monkeypatch):
    # The shape search narrows the width, which makes the grid finer.
    time, flux = _curve(np.random.default_rng(9), depth=0.01, noise=1e-4)
    built, real = [], timing_module._Filter.finish

    def finish(self):
        built.append(sum(s["N"].size for s in self.segments))
        return real(self)

    monkeypatch.setattr(timing_module._Filter, "finish", finish)
    monkeypatch.setattr(timing_module, "MAX_FILTER_NODES", 5000)
    assert fit_timing(time, flux, PERIOD, EPOCH, 0.3).n_dips == 0
    assert built and max(built) <= 5000
    parts = _clean(time, flux, np.zeros(time.size, bool))
    with pytest.raises(timing_module._TooLarge):
        _Filter(parts, 0.1, 0.1, 0.25, PERIOD, CADENCE)


@pytest.mark.parametrize("period", [30.0, 15.0, 10.0, 7.5])
def test_two_dips_across_a_short_gap_leave_the_orbit_count_open(period):
    # All four periods fit equally well, so the reported one has 1 chance in 4.
    time = np.concatenate([np.arange(c - 6, c + 6, CADENCE) for c in (1506.0, 1536.0)])
    away = np.minimum(np.abs(time - 1506.0), np.abs(time - 1536.0))
    noise = np.random.default_rng(9).normal(0, 1e-4, time.size)
    flux = 1.0 - 0.01 * np.clip((0.06 - away) / 0.015, 0, 1) + noise
    fit = fit_timing(time, flux, period, 1506.0, DURATION)
    assert fit.alias_probability == pytest.approx(0.75, abs=0.01)


def test_well_covered_dips_have_no_other_orbit_count():
    time, flux = _curve(np.random.default_rng(1), (1500.0, 1560.0))
    fit = fit_timing(time, flux, PERIOD, EPOCH, DURATION)
    assert fit.alias_probability < 1e-3


def test_the_callback_runs_before_each_fit_and_can_cancel(monkeypatch):
    time, flux = _curve(np.random.default_rng(7))
    rows = [{"period_days": PERIOD, "t0": EPOCH, "duration_days": DURATION}] * 3
    seen, real = [], timing_module.fit_timing

    def fit(*args, **kwargs):
        seen.append("fit")
        return real(*args, **kwargs)

    def progress(number, total):
        seen.append((number, total))
        if number == 2:
            raise ValueError("cancelled")

    monkeypatch.setattr(timing_module, "fit_timing", fit)
    with pytest.raises(ValueError, match="cancelled"):
        timing_for_rows(time, flux, rows, "TESS", progress=progress)
    assert seen == [(1, 3), "fit", (2, 3)]
