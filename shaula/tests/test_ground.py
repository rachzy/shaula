"""Exoplanet Watch ground nights measured at a known ephemeris (``ground``)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from .. import ground
from ..cli import extract_epw

PERIOD = 2.5
TC_BJD = 2459000.25
T14 = 0.1  # 2.4 h
DEPTH = 0.012
EPHEMERIS = ground.Ephemeris(
    period=PERIOD, t0=TC_BJD - ground.BJD_OFFSET, duration_days=T14, depth=DEPTH
)


def _night_rows(
    epoch,
    seed,
    *,
    noise=2e-3,
    depth=DEPTH,
    airmass_slope=0.03,
    start=-0.09,
    end=0.09,
    cadence=2.0 / 1440.0,
):
    """A night around transit ``epoch``: zero point, airmass trend, box dip."""
    rng = np.random.default_rng(seed)
    centre = TC_BJD + epoch * PERIOD
    time = np.arange(centre + start, centre + end, cadence)
    airmass = 1.2 + 4.0 * (time - time[0])
    flux = 0.97 * (1.0 + airmass_slope * (airmass - 1.2))
    flux = flux * (1.0 + rng.normal(0.0, noise, time.size))
    flux[np.abs(time - centre) < T14 / 2.0] *= 1.0 - depth
    header = ["BJD_TDB", "RNFLUX", "ERROR", "AIRMASS", "AIRMASS CORR"]
    rows = [
        [f"{t:.8f}", f"{f:.7f}", f"{noise:.7f}", f"{a:.5f}", "1.0"]
        for t, f, a in zip(time, flux, airmass)
    ]
    return [header, *rows]


def _write_night(directory, target, night, rows):
    path = ground.night_path(directory, target, night)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return path


def test_read_night_parses_header_and_offsets_time(tmp_path):
    rows = _night_rows(10, seed=1)
    rows.insert(5, ["nan", "1.0", "0.002", "1.3", "1.0"])
    path = _write_night(tmp_path, "toy_b", "0000001", rows)
    night = ground.read_epw_night(path)
    assert night.identifier == "0000001"
    assert night.time.size == len(rows) - 2  # header and the NaN row dropped
    assert np.all(np.diff(night.time) > 0)
    assert night.time[0] == pytest.approx(float(rows[1][0]) - ground.BJD_OFFSET)
    assert np.all(np.isfinite(night.airmass))


def test_read_night_rejects_files_without_flux(tmp_path):
    path = tmp_path / "data_1_toy.json"
    path.write_text(json.dumps([["BJD_TDB", "MAG"], ["1", "2"]]))
    with pytest.raises(ValueError, match="RNFLUX"):
        ground.read_epw_night(path)


def test_detrend_removes_zero_point_and_airmass_trend(tmp_path):
    rows = _night_rows(3, seed=2, noise=1e-4, airmass_slope=0.05)
    night = ground.read_epw_night(_write_night(tmp_path, "toy_b", "2", rows))
    flat = ground.detrend_night(night, EPHEMERIS)
    offset = night.time - (EPHEMERIS.t0 + 3 * PERIOD)
    oot = np.abs(offset) > 0.6 * T14
    assert np.median(flat[oot]) == pytest.approx(1.0, abs=2e-4)
    assert np.ptp(flat[oot]) < 2e-3  # the 5% airmass trend is gone
    depth = np.median(flat[oot]) - np.median(flat[np.abs(offset) < 0.3 * T14])
    assert depth == pytest.approx(DEPTH, rel=0.05)


def test_night_quality_roles(tmp_path):
    full = ground.read_epw_night(_write_night(tmp_path, "toy_b", "1", _night_rows(1, seed=3)))
    partial = ground.read_epw_night(
        _write_night(tmp_path, "toy_b", "2", _night_rows(2, seed=4, start=-0.02))
    )
    noisy = ground.read_epw_night(
        _write_night(tmp_path, "toy_b", "3", _night_rows(3, seed=5, noise=0.05))
    )
    good = ground.night_quality(full, EPHEMERIS)
    assert good["role"] == "qualifying"
    assert good["coverage"] == 1.0
    assert good["expected_snr"] > 7.1
    assert ground.night_quality(partial, EPHEMERIS)["role"] == "other"
    assert ground.night_quality(noisy, EPHEMERIS)["role"] == "noise"


def test_transit_duration_matches_central_transit():
    # b = 0: T14 = P / pi * asin((1 + k) / a)
    expected = 3.0 / np.pi * np.arcsin(1.1 / 8.0)
    assert ground.transit_duration_days(3.0, 0.1, 8.0, 90.0) == pytest.approx(expected)
    assert np.isnan(ground.transit_duration_days(3.0, 0.1, 8.0, 80.0))  # no transit


def test_extract_at_ephemeris_keeps_the_given_ephemeris(tmp_path):
    nights = [
        ground.read_epw_night(
            _write_night(tmp_path, "toy_b", str(i), _night_rows(epoch, seed=10 + i))
        )
        for i, epoch in enumerate((0, 7, 30, 101))
    ]
    star = ground.star_from_priors(5700, 4.44, 1.0)
    row = ground.extract_at_ephemeris(nights, EPHEMERIS, star)
    assert row["period_days"] == PERIOD
    assert row["t0"] == pytest.approx(EPHEMERIS.t0)
    assert row["duration_days"] == pytest.approx(T14)
    assert row["depth_mean_per_transit"] == pytest.approx(DEPTH, rel=0.15)
    assert row["MES"] > 20
    assert row["max_mes"] == row["MES"]
    assert row["n_ground_nights"] == 4
    assert np.isfinite(row["cdpp_3h"]) and np.isfinite(row["snr_global"])
    assert row["planet_radius_rearth"] == pytest.approx(
        109.1 * np.sqrt(row["depth_mean_per_transit"])
    )
    assert np.isfinite(row["log_rho_ratio"])
    assert np.isnan(row["centroid_shift_sigma"])


def test_extract_at_ephemeris_on_a_flat_night_is_weak(tmp_path):
    night = ground.read_epw_night(
        _write_night(tmp_path, "toy_b", "9", _night_rows(4, seed=20, depth=0.0))
    )
    row = ground.extract_at_ephemeris([night], EPHEMERIS)
    assert abs(row["MES"]) < 4.0


def _catalogue(tmp_path, nights):
    observations = [{"identifier": n, "obscode": {"org": "AAVSO"}} for n in nights] + [
        {"identifier": "tess1", "obscode": {"org": "EPW", "id": "TESS"}}
    ]
    catalogue = {
        "targets": [
            {
                "identifier": "toy_b",
                "name": "Toy b",
                "host": "Toy",
                "priors": {
                    "Period": {"value": str(PERIOD)},
                    "Tc": {"value": str(TC_BJD)},
                    "Rp/R*": {"value": str(np.sqrt(DEPTH))},
                    "a/R*": {"value": "8.0"},
                    "inc": {"value": "90.0"},
                    "T*": {"value": "5700"},
                    "LOGG": {"value": "4.44"},
                    "R*": {"value": "1.0"},
                },
                "ephemeris": {"Period": str(PERIOD), "Tc": str(TC_BJD)},
                "observations": observations,
            }
        ]
    }
    path = tmp_path / "exoplanet_watch_results.json"
    path.write_text(json.dumps(catalogue))
    return path


def test_epw_targets_lists_ground_nights_only(tmp_path):
    (target,) = ground.epw_targets(_catalogue(tmp_path, ["1", "2"]))
    assert target.ground_nights == ("1", "2")
    assert target.ephemeris.t0 == pytest.approx(TC_BJD - ground.BJD_OFFSET)
    assert target.ephemeris.depth == pytest.approx(DEPTH)
    assert target.star["radius_rsun"] == 1.0


def test_cli_writes_target_noise_and_index(tmp_path):
    data = tmp_path / "data"
    catalogue = _catalogue(tmp_path, ["1", "2", "3"])
    _write_night(data, "toy_b", "1", _night_rows(0, seed=1))
    _write_night(data, "toy_b", "2", _night_rows(40, seed=2))
    _write_night(data, "toy_b", "3", _night_rows(80, seed=3, noise=0.05))
    out = tmp_path / "out"
    rows = extract_epw.run(catalogue, data, out, stamp="20261218")
    kinds = sorted(row["kind"] for row in rows)
    assert kinds == ["noise", "target"]
    nights = pd.read_csv(out / "nights.csv", dtype={"night": str})
    assert sorted(nights["role"]) == ["noise", "qualifying", "qualifying"]
    assert nights["sha256"].str.len().eq(64).all()
    target = pd.read_csv(out / "targets" / "toy_b_20261218.csv")
    assert len(target) == 1 and target["period_days"].iloc[0] == PERIOD
    assert (out / "noise" / "toy_b-3_20261218.csv").exists()
    index = pd.read_csv(out / "index.csv", dtype=str)
    assert index.loc[index["kind"] == "target", "nights"].iloc[0] == "1 2"


@pytest.mark.parametrize("half_night", [0.09, 0.07])
def test_depth_holds_on_short_nights(tmp_path, half_night):
    """A 2.4 h transit on 3.4 h nights keeps its depth (it read 0.07 of it
    when measured on 29.4-minute bins), and odd/even and stability use the
    nights' own depths."""
    nights = [
        ground.read_epw_night(
            _write_night(
                tmp_path,
                "toy_b",
                str(i),
                _night_rows(epoch, seed=20 + i, start=-half_night, end=half_night),
            )
        )
        for i, epoch in enumerate((0, 7, 30, 101, 102, 150))
    ]
    row = ground.extract_at_ephemeris(nights, EPHEMERIS, ground.star_from_priors(5700, 4.44, 1.0))
    assert row["depth_mean_per_transit"] == pytest.approx(DEPTH, rel=0.05)
    assert row["depth_stability"] < 0.2
    assert row["odd_even_depth_ratio"] == pytest.approx(1.0, abs=0.1)
    assert np.isfinite(row["acf_lag_1h"])
    assert all(np.isnan(row[f"acf_lag_{h}h"]) for h in (3, 6, 12, 24))
