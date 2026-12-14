"""Per-transit depth on 30-minute data for short transits."""

import numpy as np
import pytest

from shaula.per_trans_stat import per_transit_stats_simple

KEPLER_LONG_CADENCE_DAYS = 29.4244 / 1440.0


def _trapezoid_light_curve(duration_hours, cadence_days, depth=1e-3, seed=3):
    """A noiseless-enough trapezoid integrated over each cadence's exposure."""
    rng = np.random.default_rng(seed)
    period, t0 = 7.3, 1.1
    duration = duration_hours / 24.0
    ingress = 0.08 * duration
    time = np.arange(0.0, 80.0, cadence_days) + 0.37 * cadence_days
    sub = np.linspace(-cadence_days / 2, cadence_days / 2, 15)
    offset = np.abs(((time[:, None] + sub - t0) / period + 0.5) % 1 - 0.5) * period
    model = np.clip((duration / 2 - offset) / ingress, 0.0, 1.0).mean(axis=1) * depth
    flux = 1.0 - model + rng.normal(0.0, 2e-5, time.size)
    return time, flux, period, t0, duration


@pytest.mark.parametrize("duration_hours", [1.0, 1.5, 2.0, 2.5])
def test_short_transit_depth_is_not_diluted_by_contact_cadences(duration_hours):
    # With fewer than 3 cadences in the central half, the depth used to fall
    # back to every in-transit cadence, including those straddling first and
    # fourth contact: 0.80 of the true depth at 1 h, 0.92 at 2 h.
    time, flux, period, t0, duration = _trapezoid_light_curve(
        duration_hours, KEPLER_LONG_CADENCE_DAYS
    )
    depths = per_transit_stats_simple(time, flux, period, t0, duration)["depths"]
    assert depths.size >= 10
    assert np.mean(depths) / 1e-3 == pytest.approx(1.0, abs=0.05)


def test_long_transit_and_fine_cadence_depths_are_unchanged():
    for duration_hours, cadence in ((6.0, KEPLER_LONG_CADENCE_DAYS), (1.5, 2.0 / 1440.0)):
        time, flux, period, t0, duration = _trapezoid_light_curve(duration_hours, cadence)
        depths = per_transit_stats_simple(time, flux, period, t0, duration)["depths"]
        assert np.mean(depths) / 1e-3 == pytest.approx(1.0, abs=0.02)
