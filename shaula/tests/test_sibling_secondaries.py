"""Sibling candidates are gapped before a candidate's secondary-eclipse checks."""

from __future__ import annotations

import contextlib
import io

import numpy as np

from ..extract_feats import (
    SIBLING_MASKED_COLUMNS,
    TRANSIT_MASK_WIDTH,
    _periodic_mask,
    mask_sibling_secondaries,
    measure_sibling_masked_secondaries,
    sibling_gap_masks,
)

CADENCE_DAYS = 0.0204
NOISE = 1e-4
PLANET = {"period_days": 5.0, "t0": 1.3, "duration_days": 0.15}
SIBLING = {"period_days": 7.3, "t0": 2.9, "duration_days": 0.12}


def _box(time, period, t0, duration):
    dt = np.mod(time - t0 + 0.5 * period, period) - 0.5 * period
    return (np.abs(dt) < 0.5 * duration).astype(float)


def _two_planet_light_curve(seed=3, span=120.0):
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, span, CADENCE_DAYS)
    flux = 1.0 + rng.normal(0.0, NOISE, time.size)
    flux -= 1e-3 * _box(time, PLANET["period_days"], PLANET["t0"], PLANET["duration_days"])
    flux -= 3e-3 * _box(time, SIBLING["period_days"], SIBLING["t0"], SIBLING["duration_days"])
    return time, flux


def _rows():
    return [
        {**PLANET, "detection_status": "accepted"},
        {**SIBLING, "detection_status": "accepted"},
    ]


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def test_gap_masks_cover_the_other_candidates_transits_only():
    time = np.arange(0.0, 60.0, CADENCE_DAYS)
    masks = sibling_gap_masks(time, _rows())
    sibling_window = _periodic_mask(time, *SIBLING.values(), TRANSIT_MASK_WIDTH)
    planet_window = _periodic_mask(time, *PLANET.values(), TRANSIT_MASK_WIDTH)
    np.testing.assert_array_equal(masks[0], sibling_window & ~planet_window)
    np.testing.assert_array_equal(masks[1], planet_window & ~sibling_window)


def test_gap_masks_leave_same_period_and_half_period_siblings_in():
    # Such a sibling falls on the row's phase 0.5: it may be the row's own
    # secondary eclipse, and masking it would hide an eclipsing binary.
    time = np.arange(0.0, 60.0, CADENCE_DAYS)
    rows = [
        dict(PLANET),
        {"period_days": 5.02, "t0": 3.8, "duration_days": 0.1},
        {"period_days": 2.5, "t0": 0.9, "duration_days": 0.1},
    ]
    assert not np.any(sibling_gap_masks(time, rows)[0])


def test_gap_masks_ignore_rejected_rows_and_unusable_ephemerides():
    time = np.arange(0.0, 60.0, CADENCE_DAYS)
    rows = [
        dict(PLANET),
        {**SIBLING, "detection_status": "rejected"},
        {"period_days": np.nan, "t0": 1.0, "duration_days": 0.1},
    ]
    masks = sibling_gap_masks(time, rows)
    assert not np.any(masks[0])
    # A rejected row is still measured with the reported rows gapped.
    assert np.any(masks[1])
    assert not np.any(masks[2])


def test_masking_removes_a_sibling_that_reads_as_a_secondary():
    time, flux = _two_planet_light_curve()
    gap = sibling_gap_masks(time, _rows())[0]
    unmasked = _quiet(measure_sibling_masked_secondaries, time, flux, *PLANET.values())
    masked = _quiet(
        measure_sibling_masked_secondaries, time, flux, *PLANET.values(), gap_mask=gap
    )
    assert set(masked) == set(SIBLING_MASKED_COLUMNS)
    assert unmasked["secondary_max_snr_any_phase"] > 7.1
    assert masked["secondary_max_snr_any_phase"] < 5.0


def test_mask_sibling_secondaries_updates_rows_in_place():
    time, flux = _two_planet_light_curve()
    rows = [{**row, "secondary_max_snr_any_phase": 99.0} for row in _rows()]
    returned = _quiet(mask_sibling_secondaries, time, flux, rows)
    assert returned is rows
    for row in rows:
        assert row["secondary_max_snr_any_phase"] < 5.0


def test_mask_sibling_secondaries_leaves_single_candidates_alone():
    time, flux = _two_planet_light_curve()
    rows = [{**PLANET, "secondary_max_snr_any_phase": 99.0}]
    _quiet(mask_sibling_secondaries, time, flux, rows)
    assert rows[0]["secondary_max_snr_any_phase"] == 99.0


def test_measure_sibling_masked_secondaries_rejects_unusable_ephemerides():
    time, flux = _two_planet_light_curve(span=30.0)
    values = measure_sibling_masked_secondaries(time, flux, np.nan, 1.0, 0.1)
    assert set(values) == set(SIBLING_MASKED_COLUMNS)
    assert all(np.isnan(values[c]) for c in SIBLING_MASKED_COLUMNS if c != "secondary_scan_trials")


def test_refresh_script_rewrites_only_the_sibling_masked_columns(tmp_path):
    from types import SimpleNamespace

    import pandas as pd

    from ..scripts.refresh_features import needs_centroids, refresh_sibling_secondaries

    time, flux = _two_planet_light_curve()
    lc = SimpleNamespace(time=SimpleNamespace(value=time), flux=SimpleNamespace(value=flux))
    df = pd.DataFrame(
        [
            {**row, "max_mes": 0.123456789012345, **dict.fromkeys(SIBLING_MASKED_COLUMNS, 99.0)}
            for row in _rows()
        ]
    )
    path = tmp_path / "TIC1_20261214.csv"
    df.to_csv(path, index=False)
    assert _quiet(refresh_sibling_secondaries, path, lc, None) == 2
    out = pd.read_csv(path, float_precision="round_trip")
    assert list(out.columns) == list(df.columns)
    assert (out["max_mes"] == df["max_mes"]).all()
    assert (out["secondary_max_snr_any_phase"] < 5.0).all()
    assert needs_centroids(out)
    assert not needs_centroids(out.assign(crowdsap=[0.9, 0.9]))
