"""Supplementary short-duration TESS search after the ordinary BLS queue."""

import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy.signal import savgol_filter

from .detrend_and_period import (
    BLS_FINE_VARIABILITY_WINDOW_DAYS,
    GLOBAL_BLS_DURATIONS,
    MAX_GLOBAL_PERIODS,
    TARGET_POINT_PERIOD_EVALUATIONS,
    _bin_series,
    _flatten_binned_median,
    rank_independent_bls_candidates,
    search_baseline_days,
)

# Coarse templates only. Final shape, epoch, duration and MES use the original data.
BOX_DAYS = (1 / 24, 3 / 24)
SAMPLES_PER_BOX = 4
MAX_PER_CLASS = 3


def trial_periods(time, profile, duration):
    """Use the observed baseline for the range and elapsed span for phase drift."""
    upper = search_baseline_days(time, profile.period_baseline) / profile.min_transit_events
    if upper <= 0.5:
        return np.array([])
    if profile.coherent_grid:
        # One box of endpoint drift per log step, at most half a box to
        # the nearest trial. Long boxes can afford wider spacing.
        steps = int(np.ceil(np.log(upper / 0.5) * np.ptp(time) / duration))
        return np.geomspace(0.5, upper, steps + 1)
    needed = np.ceil(np.log(upper / 0.5) * np.ptp(time) / 0.09)
    budget = min(MAX_GLOBAL_PERIODS, round(TARGET_POINT_PERIOD_EVALUATIONS / len(time)))
    count = max(2000, int(min(needed, budget * 200 / GLOBAL_BLS_DURATIONS)))
    return np.geomspace(0.5, upper, count)


def _proposal_series(time, flux, width, profile):
    if profile.short_boxes:
        return _high_pass(time, flux, width)
    flat = _flatten_binned_median(time, flux, BLS_FINE_VARIABILITY_WINDOW_DAYS)
    if flat is None:
        return np.array([]), np.array([])
    return _bin_series(time, flat, width)


def short_box_candidates(time, flux, profile):
    """Compete separately at each duration so long excursions cannot veto short dips."""
    if len(time) < 20 or np.ptp(flux) == 0:
        return []
    peaks = []
    for duration in BOX_DAYS:
        width = duration / SAMPLES_PER_BOX
        if np.median(np.diff(time)) > width:
            continue
        periods = trial_periods(time, profile, duration)
        if not len(periods):
            continue
        t, y = _proposal_series(time, flux, width, profile)
        if len(t) < 20 or not np.ptp(y):
            continue
        pg = BoxLeastSquares(t, y).power(periods, [duration], oversample=SAMPLES_PER_BOX)
        peaks.extend(rank_independent_bls_candidates(pg, max_candidates=MAX_PER_CLASS))
    return peaks


def _high_pass(time, flux, width):
    """Remove local curvature within each continuous stretch, never across a gap."""
    t, y = _bin_series(time, flux, width)
    usable = np.zeros(len(y), dtype=bool)
    # Five box widths keep the transit core narrower than the fitted trend.
    window = 5 * SAMPLES_PER_BOX + 1
    for segment in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 2 * width) + 1):
        if len(segment) < window:
            continue
        y[segment] -= savgol_filter(y[segment], window, 2)
        usable[segment] = True
    # Bound the leverage of isolated excursions in the proposals only.
    residual = y[usable]
    if not len(residual):
        return t[usable], residual
    residual -= np.median(residual)
    limit = 3 * 1.4826 * np.median(np.abs(residual))
    return t[usable], np.clip(residual, -limit, limit)
