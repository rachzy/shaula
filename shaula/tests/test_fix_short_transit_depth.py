"""Backfill of the short-transit depth rule into older CSVs."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from shaula.extract_feats import measure_short_transit_depth_change
from shaula.scripts.fix_short_transit_depth import fix_csv, updated_columns

CADENCE = 29.4244 / 1440.0
PERIOD, T0, DEPTH = 3.3, 1.05, 2e-3


def _light_curve(duration_hours, seed=5):
    rng = np.random.default_rng(seed)
    duration = duration_hours / 24.0
    time = np.arange(0.0, 60.0, CADENCE)
    sub = np.linspace(-CADENCE / 2, CADENCE / 2, 15)
    offset = np.abs(((time[:, None] + sub - T0) / PERIOD + 0.5) % 1 - 0.5) * PERIOD
    model = np.clip((duration / 2 - offset) / (0.08 * duration), 0, 1).mean(axis=1)
    flux = 1.0 - DEPTH * model + rng.normal(0.0, 5e-5, time.size)
    return time, flux, duration


def test_change_is_zero_for_a_long_transit_and_deeper_for_a_short_one():
    time, flux, duration = _light_curve(1.5)
    short = measure_short_transit_depth_change(time, flux, PERIOD, T0, duration)
    assert short["new_mean"] > short["old_mean"]
    assert short["new_mean"] / DEPTH == pytest.approx(1.0, abs=0.02)

    time, flux, duration = _light_curve(5.0)
    long = measure_short_transit_depth_change(time, flux, PERIOD, T0, duration)
    assert long["new_mean"] == long["old_mean"]


def test_updated_columns_shift_depth_and_rescale_derived_values():
    row = {
        "period_days": PERIOD,
        "duration_days": 1.5 / 24,
        "depth_mean_per_transit": 1.6e-3,
        "depth_std_per_transit": 2e-4,
        "snr_global": 16.0,
        "planet_radius_rearth": 1.0,
        "rho_star_transit": 1.0,
    }
    change = {"new_mean": 2.0e-3, "old_mean": 1.7e-3, "new_std": 1e-4, "old_std": 1e-4}
    star = {"radius_rsun": 0.5, "logg": 4.7}
    values = updated_columns(row, change, star)
    assert values["depth_mean_per_transit"] == pytest.approx(1.9e-3)
    assert values["depth_std_per_transit"] == pytest.approx(2e-4)
    assert values["snr_global"] == pytest.approx(19.0)
    assert values["planet_radius_rearth"] == pytest.approx(0.5 * 109.1 * np.sqrt(1.9e-3))
    assert np.isfinite(values["rho_star_transit"]) and np.isfinite(values["log_rho_ratio"])

    unchanged = dict(change, new_mean=change["old_mean"])
    assert updated_columns(row, unchanged, star) == {}


def test_fix_csv_rewrites_only_the_short_transit_row(tmp_path):
    time, flux, short = _light_curve(1.5)
    lc = SimpleNamespace(
        time=SimpleNamespace(value=time),
        flux=SimpleNamespace(value=flux),
        meta={"RADIUS": 0.5, "LOGG": 4.7, "TEFF": 3600.0},
    )
    path = tmp_path / "TIC1_20261212.csv"
    pd.DataFrame(
        [
            {"period_days": PERIOD, "t0": T0, "duration_days": short,
             "depth_mean_per_transit": 1.7e-3, "detection_status": "accepted",
             "label": "keep"},
            {"period_days": 7.77, "t0": 2.2, "duration_days": 0.3,
             "depth_mean_per_transit": 1.234567890123e-4,
             "detection_status": "provisional", "label": "keep"},
        ]
    ).to_csv(path, index=False)
    before = path.read_text().splitlines()

    assert fix_csv(path, lc, None) == 1
    after = path.read_text().splitlines()
    assert after[0] == before[0] and after[2] == before[2]
    assert pd.read_csv(path).loc[0, "depth_mean_per_transit"] > 1.72e-3
