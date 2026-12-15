"""Fang's 2026-12-15 columns: phase curve, secondary limit, offset error, neighbours."""

import numpy as np
import pandas as pd
import pytest

from shaula.extract_feats import secondary_limit_features
from shaula.utils.centroid import centroid_offset_error_arcsec
from shaula.utils.neighbours import REQUIRED_DEPTH_CAP, neighbour_features
from shaula.utils.phase_curve import phase_curve_features

PERIOD, T0, DURATION = 3.0, 1.0, 0.1


def _tess_like(amplitude_ppm, *, duration=DURATION, seed=1):
    rng = np.random.default_rng(seed)
    time = np.concatenate([np.arange(0, 13, 2 / 1440), np.arange(14, 27, 2 / 1440)])
    phase = 2 * np.pi * (time - T0) / PERIOD
    flux = (
        1.0
        - amplitude_ppm * 1e-6 * np.cos(2 * phase)
        + rng.normal(0, 1e-3, time.size)
        + 2e-4 * np.sin(2 * np.pi * time / 20.0)  # slow trend
    )
    # The transit itself, which the fit must leave out.
    in_transit = np.abs((time - T0 + 0.5 * PERIOD) % PERIOD - 0.5 * PERIOD) < duration / 2
    flux[in_transit] -= 0.01
    return time, flux


def test_ellipsoidal_signal_is_recovered_with_its_sign():
    time, flux = _tess_like(200)
    out = phase_curve_features(time, flux, PERIOD, T0, DURATION, 0.01)
    assert out["ellipsoidal_amp_ppm"] == pytest.approx(200, abs=40)
    assert out["ellipsoidal_snr"] > 8
    assert out["ellipsoidal_depth_ratio"] == pytest.approx(0.02, abs=0.004)
    assert abs(out["beaming_snr"]) < 4


def test_flat_star_reads_no_phase_curve():
    time, flux = _tess_like(0)
    out = phase_curve_features(time, flux, PERIOD, T0, DURATION, 0.01)
    assert abs(out["ellipsoidal_snr"]) < 4
    assert abs(out["reflection_snr"]) < 4


def test_long_transits_do_not_split_the_segments():
    # Masking +-1 T14 opens 0.7 d holes, longer than the 0.5 d segment gap.
    time, flux = _tess_like(200, duration=0.35)
    out = phase_curve_features(time, flux, PERIOD, T0, 0.35, 0.01)
    assert np.isfinite(out["ellipsoidal_amp_ppm"])


def test_period_longer_than_every_segment_is_nan():
    time, flux = _tess_like(0)
    out = phase_curve_features(time, flux, 20.0, T0, DURATION, 0.01)
    assert all(np.isnan(v) for v in out.values())


def test_secondary_limit_from_the_row():
    # depth 1e-4 at SNR 2 -> sigma 5e-5, limit 2.5e-4
    out = secondary_limit_features(
        {"secondary_depth": 1e-4, "secondary_depth_snr": 2.0, "depth_mean_per_transit": 1e-2}
    )
    assert out["secondary_depth_upper_3sigma"] == pytest.approx(2.5e-4)
    assert out["secondary_depth_limit_ratio"] == pytest.approx(0.025)
    negative = secondary_limit_features(
        {"secondary_depth": -1e-4, "secondary_depth_snr": -2.0, "depth_mean_per_transit": 1e-2}
    )
    assert negative["secondary_depth_upper_3sigma"] == pytest.approx(5e-5)
    assert np.isnan(
        secondary_limit_features({"secondary_depth": 0.0, "secondary_depth_snr": 0.0})[
            "secondary_depth_upper_3sigma"
        ]
    )


def test_offset_error_propagates_shift_and_depth():
    # Shift along x only: relative error ex / dx = 0.5, depth term 1 / 10.
    err = centroid_offset_error_arcsec(10.0, 0.02, 0.01, 0.0, 0.01, 10.0)
    assert err == pytest.approx(10.0 * np.hypot(0.5, 0.1))
    assert np.isnan(centroid_offset_error_arcsec(np.nan, 0.02, 0.01, 0.0, 0.01, 10.0))


def _cone(rows):
    return pd.DataFrame(
        rows, columns=["ID", "Tmag", "GAIAmag", "dstArcSec", "disposition"]
    )


def test_required_depth_scales_with_flux_ratio():
    cone = _cone(
        [
            (1, 10.0, 10.3, 0.0, None),
            (2, 12.5, 12.8, 20.0, None),  # 10x fainter -> 10x the depth
            (3, 11.0, np.nan, 50.0, None),  # outside 42"
            (4, 10.5, 10.8, 10.0, "ARTIFACT"),
        ]
    )
    out = neighbour_features(0.01, 1, cone, "TESS")
    assert out["min_neighbour_required_depth"] == pytest.approx(0.1)
    assert out["min_neighbour_sep_arcsec"] == 20.0
    assert out["n_neighbours"] == 1
    # Kepler's 16" radius leaves nothing: capped.
    alone = neighbour_features(0.01, 1, cone, "Kepler")
    assert alone["min_neighbour_required_depth"] == REQUIRED_DEPTH_CAP
    assert alone["n_neighbours"] == 0
    assert np.isnan(neighbour_features(np.nan, 1, cone, "TESS")["n_neighbours"])
