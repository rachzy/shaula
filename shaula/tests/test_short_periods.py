"""TESS planets below the 0.5 d search floor, found at a multiple."""

import contextlib
import io
from unittest.mock import patch

import numpy as np
import pytest

from shaula.extract_feats import _skipped_dip_trials, extract_features_from_arrays
from shaula.search_profile import DEFAULT_PROFILE, TESS_PROFILE
from shaula.sesmes import compute_SES_MES, fold_statistics

CADENCE = 2.0 / 1440.0
DURATION = 0.03
DEPTH = 1e-3
TIME = np.arange(0.0, 25.0, CADENCE)


def _in_transit(period, epoch):
    phase = np.mod(TIME - epoch + 0.5 * period, period) - 0.5 * period
    return np.abs(phase) < DURATION / 2.0


def _series(signals, noise=1e-3, seed=5):
    """White noise plus box dips; ``signals`` holds (period, epoch, depth)."""
    flux = 1.0 + np.random.default_rng(seed).normal(0.0, noise, TIME.size)
    mask = np.zeros(TIME.size, dtype=bool)
    for period, epoch, depth in signals:
        inside = _in_transit(period, epoch)
        flux[inside] -= depth
        mask |= inside
    statistics = compute_SES_MES(
        TIME, flux, signals[0][0], signals[0][1], DURATION,
        cadence_hours=CADENCE * 24.0, transit_mask=mask,
    )["statistics"]
    return flux, statistics


def _best(statistics, period, epoch):
    trials = _skipped_dip_trials(statistics, period, epoch, DURATION, 4.0)
    return max(trials)[1] if trials else None


def _accepted_period(flux, statistics, period, epoch, profile):
    """Run the loop with a fake extractor that first returns ``period``."""

    def fake_single(t, f, **kwargs):
        hint = kwargs.get("candidate_hint") or {"period": period, "t0": epoch}
        folded = fold_statistics(statistics, hint["period"], hint["t0"], DURATION)
        feats = {
            "period_days": hint["period"], "t0": hint["t0"],
            "duration_days": DURATION, "max_mes": folded["max_mes"],
        }
        info = {
            "search_candidates": [{"period": period}],
            "n_mes_events": folded["max_mes_n_events"],
            "sesmes_statistics": statistics,
        }
        return feats, info, None

    with patch(
        "shaula.extract_feats._extract_single_candidate_from_arrays",
        side_effect=fake_single,
    ), patch("shaula.extract_feats.MAX_TRANSIT_CANDIDATES", 1), patch(
        "shaula.extract_feats.mask_sibling_secondaries"
    ), patch(
        "shaula.extract_feats.phase_curve_rows",
        side_effect=lambda t, f, rows: [{} for _ in rows],
    ), contextlib.redirect_stdout(io.StringIO()):
        rows = extract_features_from_arrays(TIME, flux, search_profile=profile)
    return rows[0]["period_days"]


@pytest.mark.parametrize("multiple", [3, 4, 5])
def test_a_multiple_steps_down_to_the_period_below_the_floor(multiple):
    """TOI-6255.01: 0.238 d, accepted at 3, 4 and 5 times that."""
    flux, statistics = _series([(0.238, 0.1, DEPTH)])
    assert _best(statistics, 0.238 * multiple, 0.1) == pytest.approx(0.238)
    period = _accepted_period(flux, statistics, 0.238 * multiple, 0.1, TESS_PROFILE)
    assert period == pytest.approx(0.238)


@pytest.mark.parametrize("period", [0.6, 0.9, 1.4, 2.3])
def test_a_right_period_stays(period):
    for seed in range(10):
        _, statistics = _series([(period, 0.1, 2 * DEPTH)], seed=seed)
        assert _best(statistics, period, 0.1) is None


@pytest.mark.parametrize("secondary", [0.3, 0.55, 0.7])
def test_a_binary_is_not_halved_onto_its_secondary(secondary):
    primary, eclipse = (0.8, 0.1, 10 * DEPTH), (0.8, 0.5, 10 * DEPTH * secondary)
    _, statistics = _series([primary, eclipse])
    assert _best(statistics, 0.8, 0.1) is None


def test_a_second_planet_near_two_to_one_does_not_halve_the_period():
    """Its dips and the flat events between them average to half a transit."""
    inner, outer = (0.8, 0.1, 5 * DEPTH), (1.6001, 0.5, 4.5 * DEPTH)
    flux, statistics = _series([inner, outer])
    assert _best(statistics, 0.8, 0.1) is None
    period = _accepted_period(flux, statistics, 0.8, 0.1, TESS_PROFILE)
    assert period == pytest.approx(0.8)


def test_periods_above_the_floor_are_left_to_the_mes_rule():
    _, statistics = _series([(0.7, 0.1, 3 * DEPTH)])
    assert _skipped_dip_trials(statistics, 2.8, 0.1, DURATION) == []


def test_only_the_tess_profile_steps_below_the_floor():
    flux, statistics = _series([(0.238, 0.1, DEPTH)])
    with patch("shaula.extract_feats._skipped_dip_trials", side_effect=AssertionError):
        _accepted_period(flux, statistics, 0.714, 0.1, DEFAULT_PROFILE)
