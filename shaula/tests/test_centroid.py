"""Centroid shift and CROWDSAP blend diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from ..utils.centroid import (
    centroid_features,
    centroid_offset_arcsec,
    centroid_shift,
    crowdsap_of,
    median_crowdsap,
    pixel_scale_for,
)

PERIOD, T0, DURATION = 5.0, 1.0, 0.2
CADENCE = 2.0 / 60 / 24


def _series(shift_px=0.0, noise=1e-4, seed=0, drift=True):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, 40.0, CADENCE)
    col = 100.0 + rng.normal(0, noise, time.size)
    row = 200.0 + rng.normal(0, noise, time.size)
    if drift:  # pointing drift plus a sector jump, which the baseline removes
        col += 1e-3 * time + np.where(time > 20, 3.0, 0.0)
        row -= 5e-4 * time
    phase = np.mod(time - T0 + 0.5 * PERIOD, PERIOD) - 0.5 * PERIOD
    in_transit = np.abs(phase) < DURATION / 2
    col[in_transit] += shift_px
    return time, col, row


def test_an_on_target_transit_shows_no_significant_shift():
    time, col, row = _series()
    dx, _, sigma = centroid_shift(time, col, row, PERIOD, T0, DURATION)
    assert sigma < 4
    assert abs(dx) < 1e-4


def test_a_blend_shifts_the_centroid_significantly():
    time, col, row = _series(shift_px=2e-4)
    dx, _, sigma = centroid_shift(time, col, row, PERIOD, T0, DURATION)
    assert dx == pytest.approx(2e-4, rel=0.15)
    assert sigma > 10


def test_another_candidates_transit_is_left_out_of_the_baseline():
    time, col, row = _series()
    phase = np.mod(time - 1.3 + 0.5 * PERIOD, PERIOD) - 0.5 * PERIOD
    col[np.abs(phase) < 0.05] += 0.05  # a neighbour's eclipse beside each event
    _, _, polluted = centroid_shift(time, col, row, PERIOD, T0, DURATION)
    _, _, clean = centroid_shift(
        time, col, row, PERIOD, T0, DURATION, other_ephemerides=[(PERIOD, 1.3, 0.1)]
    )
    assert clean < 4
    assert polluted > clean


def test_missing_centroids_give_nan():
    time, _, _ = _series()
    assert all(np.isnan(v) for v in centroid_shift(time, None, None, PERIOD, T0, DURATION))
    nan = np.full(time.size, np.nan)
    assert np.isnan(centroid_shift(time, nan, nan, PERIOD, T0, DURATION)[2])


def test_offset_is_shift_over_aperture_depth_times_pixel_scale():
    assert centroid_offset_arcsec(3e-4, 4e-4, 0.01, 21.0) == pytest.approx(1.05)
    # PDC depth is diluted back to the raw aperture depth by CROWDSAP.
    assert centroid_offset_arcsec(3e-4, 4e-4, 0.01, 21.0, 0.5) == pytest.approx(2.1)
    assert np.isnan(centroid_offset_arcsec(3e-4, 4e-4, -0.01, 21.0))


def test_header_values():
    assert crowdsap_of({"CROWDSAP": 0.97}) == 0.97
    assert np.isnan(crowdsap_of({}))
    assert np.isnan(crowdsap_of({"CROWDSAP": None}))

    class _LC:
        def __init__(self, value):
            self.meta = {"CROWDSAP": value}

    assert median_crowdsap([_LC(0.9), _LC(0.8), _LC(None)]) == pytest.approx(0.85)
    assert pixel_scale_for({"TELESCOP": "TESS"}) == 21.0
    assert pixel_scale_for({"MISSION": "Kepler"}) == 3.98
    assert np.isnan(pixel_scale_for({}))


class _Time:
    def __init__(self, value):
        self.value = value


class _FakeLightCurve(dict):
    def __init__(self, time, col=None, row=None, meta=None):
        super().__init__()
        self.time = _Time(time)
        self.meta = meta or {}
        if col is not None:
            self["centroid_col"], self["centroid_row"] = col, row

    @property
    def columns(self):
        return list(self.keys())


def test_rows_get_all_three_columns_and_qlp_style_files_get_nan():
    time, col, row = _series(shift_px=2e-4)
    rows = [{"period_days": PERIOD, "t0": T0, "duration_days": DURATION,
             "depth_mean_per_transit": 0.01}]
    spoc = _FakeLightCurve(time, col, row, {"TELESCOP": "TESS", "CROWDSAP": 0.9})
    (feats,) = centroid_features(spoc, rows)
    assert feats["centroid_shift_sigma"] > 10
    assert feats["centroid_offset_arcsec"] == pytest.approx(2e-4 / 0.009 * 21, rel=0.15)
    assert feats["crowdsap"] == 0.9

    (qlp,) = centroid_features(_FakeLightCurve(time, meta={"TELESCOP": "TESS"}), rows)
    assert all(np.isnan(v) for v in qlp.values())


def test_a_sector_boundary_inside_an_event_window_is_not_a_shift():
    time, col, row = _series()
    # Data stop 0.1 d after mid-transit at t = 21 and resume 1 d later on
    # pixels 5 columns away, inside the event's baseline window.
    keep = (time < 21.1) | (time > 22.1)
    time, col, row = time[keep], col[keep], row[keep]
    col[time > 22.1] += 5.0
    _, _, sigma = centroid_shift(time, col, row, PERIOD, T0, DURATION)
    assert sigma < 4


def test_consecutive_sectors_without_a_gap_are_split_at_the_centroid_jump():
    time, col, row = _series(drift=False)
    col[time > 21.05] += 800.0  # next sector, no time gap, star on other pixels
    _, _, sigma = centroid_shift(time, col, row, PERIOD, T0, DURATION)
    assert sigma < 4


def test_backfill_inserts_the_columns_after_log_rho_ratio_and_keeps_cells(tmp_path):
    from ..scripts.add_centroid_features import fill_csv

    path = tmp_path / "TIC1_20261128.csv"
    path.write_text(
        "period_days,t0,duration_days,depth_mean_per_transit,log_rho_ratio,detection_status\n"
        f"{PERIOD},{T0},{DURATION},0.01,0.123456789012345,accepted\n"
    )
    time, col, row = _series(shift_px=2e-4)
    lc = _FakeLightCurve(time, col, row, {"TELESCOP": "TESS", "CROWDSAP": 0.9})
    assert fill_csv(path, lc) == 1
    header, values = path.read_text().splitlines()
    assert header.split(",")[4:9] == [
        "log_rho_ratio", "centroid_shift_sigma", "centroid_offset_arcsec",
        "centroid_offset_err_arcsec", "crowdsap",
    ]
    assert values.split(",")[4] == "0.123456789012345"
    assert float(values.split(",")[5]) > 10
