"""Periods settled on the events that only one of two periods predicts."""

import contextlib
import io
from unittest.mock import patch

import numpy as np
import pytest

from shaula.extract_feats import (
    _choose_trial as _choose,
)
from shaula.extract_feats import _event_depth_trials, extract_features_from_arrays
from shaula.search_profile import DEFAULT_PROFILE, TESS_PROFILE
from shaula.sesmes import compute_SES_MES, fold_statistics

CADENCE = 0.02
DURATION = 0.16
DEPTH = 2e-3


def _series(planets, time, noise=4e-4, seed=5):
    """White noise plus box transits; ``planets`` holds (period, epoch, depth)."""
    rng = np.random.default_rng(seed)
    sigma = np.broadcast_to(noise, time.shape)
    flux = 1.0 + rng.normal(0.0, 1.0, time.size) * sigma
    for period, epoch, depth in planets:
        phase = np.mod(time - epoch + 0.5 * period, period) - 0.5 * period
        flux[np.abs(phase) < DURATION / 2.0] -= depth
    return flux


def _statistics(time, flux, planets):
    mask = np.zeros(time.size, dtype=bool)
    for period, epoch, _ in planets:
        phase = np.mod(time - epoch + 0.5 * period, period) - 0.5 * period
        mask |= np.abs(phase) < DURATION / 2.0
    return compute_SES_MES(
        time, flux, planets[0][0], planets[0][1], DURATION,
        cadence_hours=CADENCE * 24.0, transit_mask=mask,
    )["statistics"]


def _best(statistics, period, epoch):
    trials = _event_depth_trials(statistics, period, epoch, DURATION, 2)
    return _choose(trials) if trials else None


def _accepted_period(time, flux, statistics, period, epoch, profile):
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
        "shaula.extract_feats.phase_curve_rows", side_effect=lambda t, f, r: [{} for _ in r]
    ), contextlib.redirect_stdout(io.StringIO()):
        rows = extract_features_from_arrays(time, flux, search_profile=profile)
    return rows[0]["period_days"]


@pytest.mark.parametrize("ratio", [1 / 2, 1 / 3, 2 / 3, 2 / 5, 3 / 5, 4 / 5])
def test_a_fraction_with_flat_extra_events_gives_way_to_the_true_period(ratio):
    planet = (6.0, 1.5, DEPTH)
    time = np.arange(0.0, 60.0, CADENCE)
    statistics = _statistics(time, _series([planet], time), [planet])
    best = _best(statistics, planet[0] * ratio, planet[1])
    assert best is not None
    assert best[1] == pytest.approx(planet[0])


def test_a_multiple_that_skips_real_dips_in_noisy_data_is_shortened():
    """TOI-2796.01: the skipped dips are full depth but add 5% to MES."""
    planet = (5.0, 1.5, DEPTH)
    time = np.arange(0.0, 45.0, CADENCE)
    index = np.round((time - planet[1]) / planet[0]).astype(int)
    noise = np.where(index % 3 == 0, 2e-4, 9e-4)
    statistics = _statistics(time, _series([planet], time, noise), [planet])
    tripled = fold_statistics(statistics, 15.0, 1.5, DURATION)["max_mes"]
    true = fold_statistics(statistics, 5.0, 1.5, DURATION)["max_mes"]
    assert true < 1.15 * tripled  # the MES margin alone cannot settle it
    assert _best(statistics, 15.0, 1.5)[1] == pytest.approx(5.0)


def test_a_true_period_beyond_half_the_observed_time_is_reached():
    """TOI-7471.01: two transits 2 x 9.39 d apart in 15.7 observed days."""
    planet = (9.4, 1.5, DEPTH)
    time = np.arange(0.0, 16.0, CADENCE)
    flux = _series([planet], time)
    statistics = _statistics(time, flux, [planet])
    period = _accepted_period(time, flux, statistics, 4.7, 1.5, TESS_PROFILE)
    assert period == pytest.approx(9.4)


@pytest.mark.parametrize("ratio", [1.5 * 1.026, 1.5, 2.0])
def test_two_planets_near_a_resonance_both_keep_their_period(ratio):
    inner = (6.0, 1.5, DEPTH)
    outer = (6.0 * ratio, 3.3, DEPTH)
    time = np.arange(0.0, 90.0, CADENCE)
    statistics = _statistics(time, _series([inner, outer], time), [inner, outer])
    assert _best(statistics, inner[0], inner[1]) is None
    assert _best(statistics, outer[0], outer[1]) is None


@pytest.mark.parametrize("secondary", [0.55, 0.7])
def test_a_binary_is_not_halved_onto_a_shallower_secondary(secondary):
    primary = (6.0, 1.5, 5 * DEPTH)
    eclipse = (6.0, 4.5, 5 * DEPTH * secondary)
    time = np.arange(0.0, 60.0, CADENCE)
    statistics = _statistics(
        time, _series([primary, eclipse], time), [primary, eclipse]
    )
    assert _best(statistics, 6.0, 1.5) is None


def test_a_second_planet_near_two_to_one_does_not_halve_the_period():
    """Its dips and the flat events between them average to half a transit."""
    inner = (6.0, 1.5, DEPTH)
    outer = (12.01, 4.5, 0.9 * DEPTH)
    time = np.arange(0.0, 24.0, CADENCE)
    flux = _series([inner, outer], time)
    statistics = _statistics(time, flux, [inner])
    assert _best(statistics, 6.0, 1.5) is None
    period = _accepted_period(time, flux, statistics, 6.0, 1.5, TESS_PROFILE)
    assert period == pytest.approx(6.0)


def test_a_late_transit_is_not_a_missing_one():
    """Timing variations: the middle of three transits is 0.75 T14 late."""
    time = np.arange(0.0, 17.0, CADENCE)
    for seed in range(10):
        flux = _series([], time, seed=seed)
        for centre in (1.5, 7.62, 13.5):
            flux[np.abs(time - centre) < DURATION / 2.0] -= DEPTH
        statistics = _statistics(time, flux, [(6.0, 1.5, DEPTH)])
        assert _best(statistics, 6.0, 1.5) is None


def test_trials_are_ranked_at_the_phase_their_events_were_checked_at():
    planet = (6.0, 1.5, DEPTH)
    time = np.arange(0.0, 60.0, CADENCE)
    statistics = _statistics(time, _series([planet], time), [planet])
    trials = _event_depth_trials(statistics, 4.0, 1.5, DURATION, 2)
    assert trials
    for mes, period, epoch, n_events in trials:
        exact = fold_statistics(statistics, period, epoch, DURATION)
        assert mes == pytest.approx(exact["MES"])
        assert n_events == exact["event_indices"].size


def test_a_right_period_is_left_alone():
    planet = (6.0, 1.5, DEPTH)
    time = np.arange(0.0, 60.0, CADENCE)
    for seed in range(20):
        statistics = _statistics(time, _series([planet], time, seed=seed), [planet])
        assert _best(statistics, *planet[:2]) is None


def test_one_deep_glitch_does_not_pull_the_period():
    """TOI-5168.01: 9.04 d won by collecting one 7,557 ppm edge artefact."""
    planet = (6.0, 1.5, DEPTH)
    time = np.arange(0.0, 60.0, CADENCE)
    flux = _series([planet], time)
    flux[np.abs(time - 10.5) < DURATION / 2.0] -= 5 * DEPTH  # on the 9 d train
    statistics = _statistics(time, flux, [planet])
    assert _best(statistics, 3.0, 1.5)[1] == pytest.approx(6.0)
    assert _best(statistics, 6.0, 1.5) is None


def test_a_glitch_averaged_with_flat_events_does_not_win():
    """TOI-5168.01 again: 7,494 ppm and six near-flat events average out fine."""
    planet = (6.0, 1.5, DEPTH / 2)
    time = np.arange(0.0, 60.0, CADENCE)
    flux = _series([planet], time)
    flux[np.abs(time - 9.5) < DURATION / 2.0] -= 5 * DEPTH  # on the 8 d train
    statistics = _statistics(time, flux, [planet])
    assert _best(statistics, 2.0, 1.5)[1] == pytest.approx(6.0)


def test_a_tie_between_periods_goes_to_the_shorter():
    """TOI-7250.01: the transit between the two observed ones fell in a gap."""
    planet = (9.0, 1.5, DEPTH)
    time = np.arange(0.0, 24.0, CADENCE)
    time = time[(time < 9.8) | (time > 11.4)]
    statistics = _statistics(time, _series([planet], time), [planet])
    assert _choose(_event_depth_trials(statistics, 6.0, 1.5, DURATION, 2))[
        1
    ] == pytest.approx(9.0)


@pytest.mark.parametrize("multiple", [2, 3, 4, 5])
def test_a_multiple_of_an_ultra_short_period_steps_below_the_search_floor(multiple):
    """TOI-6255.01: 0.238 d, accepted at 3, 4 and 5 times that."""
    period, duration = 0.238, 0.03
    time = np.arange(0.0, 25.0, 2.0 / 1440.0)
    phase = np.mod(time - 0.1 + 0.5 * period, period) - 0.5 * period
    mask = np.abs(phase) < duration / 2.0
    flux = 1.0 + np.random.default_rng(5).normal(0.0, 1e-3, time.size)
    flux[mask] -= 1e-3
    statistics = compute_SES_MES(
        time, flux, period, 0.1, duration, cadence_hours=2.0 / 60.0, transit_mask=mask
    )["statistics"]
    trials = _event_depth_trials(statistics, period * multiple, 0.1, duration, 2)
    assert _choose(trials)[1] == pytest.approx(period)


def test_a_right_period_does_not_step_below_the_search_floor():
    planet = (0.8, 0.3, DEPTH)
    time = np.arange(0.0, 25.0, CADENCE)
    statistics = _statistics(time, _series([planet], time), [planet])
    assert _event_depth_trials(statistics, 0.8, 0.3, DURATION, 2) == []


def test_a_near_miss_at_a_wrong_period_is_accepted_at_the_right_one():
    """TOI-6833.01: MES 7.07 at 2/5 of the period, 9.0 at the period itself."""
    planet = (8.0, 1.5, 5e-4)
    time = np.arange(0.0, 60.0, CADENCE)
    flux = _series([planet], time)
    statistics = _statistics(time, flux, [planet])
    alias = fold_statistics(statistics, 4.0, 1.5, DURATION)["max_mes"]
    assert 6.0 <= alias < 7.1
    period = _accepted_period(time, flux, statistics, 4.0, 1.5, TESS_PROFILE)
    assert period == pytest.approx(8.0)


def test_only_the_tess_profile_compares_event_depths():
    planet = (6.0, 1.5, DEPTH)
    time = np.arange(0.0, 60.0, CADENCE)
    flux = _series([planet], time)
    args = (time, flux, _statistics(time, flux, [planet]), 4.8, 1.5)
    assert _accepted_period(*args, TESS_PROFILE) == pytest.approx(6.0)
    with patch(
        "shaula.extract_feats._event_depth_trials", side_effect=AssertionError
    ):
        _accepted_period(*args, DEFAULT_PROFILE)
