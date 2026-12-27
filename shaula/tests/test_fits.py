from unittest.mock import patch

import numpy as np
import pytest
from astropy.io import fits

from shaula import FitsError, extract_from_fits, validate_fits


def curve(tmp_path, mission="Kepler", *, count=200, days=4, pixel=False, star=True):
    primary = fits.PrimaryHDU()
    primary.header.update(TELESCOP=mission, RA_OBJ=0.0, DEC_OBJ=-24.0, RADIUS=1.0)
    if star:
        primary.header["TICID" if mission == "TESS" else "KEPLERID"] = 123
    flux = np.ones(count)
    flux[:3] = [np.nan, 2, 0.98]
    quality = np.zeros(count, dtype=int)
    quality[3] = 1
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name="TIME",
                format="D",
                unit="BJD - 2457000, days" if mission == "TESS" else "d",
                array=np.linspace(0, days, count),
            ),
            fits.Column(
                name="FLUX" if pixel else "PDCSAP_FLUX",
                format="2E" if pixel else "E",
                array=np.ones((count, 2)) if pixel else flux,
            ),
            fits.Column(
                name="QUALITY" if mission == "TESS" else "SAP_QUALITY", format="J", array=quality
            ),
        ],
        name="TARGETTABLES" if pixel else "LIGHTCURVE",
    )
    path = tmp_path / "input.fits"
    fits.HDUList([primary, table]).writeto(path)
    return path


@pytest.mark.parametrize(
    ("mission", "catalog"), [("Kepler", "KIC"), ("K2", "EPIC"), ("TESS", "TIC")]
)
def test_upload(tmp_path, mission, catalog):
    path = curve(tmp_path, mission)
    checks = []
    info = validate_fits(path, progress=checks.append)
    assert checks == [1, 2, 3, 4, 5]
    assert info.target.designation == f"{catalog} 123"
    assert info.points == 197
    with patch("shaula.api.extract_features_from_lightcurve", return_value=[]) as search:
        result = extract_from_fits(path)
    assert result.target == info.target.designation
    assert result.star.radius_rsun == 1
    assert min(search.call_args.args[0].flux.value) == pytest.approx(0.98)
    assert search.call_args.kwargs["search_profile"].min_transit_events == (
        2 if mission == "TESS" else 3
    )


@pytest.mark.parametrize(
    ("opts", "step"),
    [
        ({"pixel": True}, 2),
        ({"star": False}, 5),
        ({"mission": "Other"}, 5),
        ({"count": 50}, 4),
        ({"days": 1}, 4),
    ],
)
def test_rejected(tmp_path, opts, step):
    with pytest.raises(FitsError) as exc:
        validate_fits(curve(tmp_path, **opts))
    assert exc.value.step == step


@pytest.mark.parametrize("value", [np.nan, 0.0])
def test_unusable_flux_reports_completed_column_check(tmp_path, value):
    path = curve(tmp_path)
    with fits.open(path, mode="update") as hdus:
        hdus[1].data["PDCSAP_FLUX"][:] = value
    checks = []
    with pytest.raises(FitsError) as exc:
        validate_fits(path, progress=checks.append)
    assert checks == [1, 2, 3]
    assert exc.value.step == 4
    assert exc.value.code == "coverage"


def test_bad_inputs(tmp_path):
    path = curve(tmp_path)
    with fits.open(path, mode="update") as hdus:
        hdus[1].columns.change_name("TIME", "INVALID")
    with pytest.raises(FitsError) as exc:
        validate_fits(path)
    assert exc.value.step == 3
    path.write_bytes(b"garbage")
    with pytest.raises(FitsError) as exc:
        validate_fits(path)
    assert exc.value.step == 1


@pytest.mark.parametrize(
    ("key", "value", "step"),
    [
        ("TUNIT2", "mag", 3),
        ("TUNIT1", "seconds", 3),
        ("KEPLERID", 456, 5),
        ("DEC_OBJ", 100, 5),
    ],
)
def test_incompatible_metadata(tmp_path, key, value, step):
    path = curve(tmp_path)
    with fits.open(path, mode="update") as hdus:
        hdus[1].header[key] = value
    with pytest.raises(FitsError) as exc:
        validate_fits(path)
    assert exc.value.step == step


def test_tess_uses_observed_time(tmp_path):
    path = curve(tmp_path, "TESS", days=0.8)
    with fits.open(path, mode="update") as hdus:
        hdus[1].data["TIME"][100:] += 30
    with pytest.raises(FitsError) as exc:
        validate_fits(path)
    assert exc.value.step == 4


def test_callback_stops_validation(tmp_path):
    def cancel(step):
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        validate_fits(curve(tmp_path), progress=cancel)


@pytest.mark.parametrize(
    ("mission", "unit", "keys", "shift", "system"),
    [
        ("TESS", "BJD - 2457000, days", {}, 1500, "BTJD"),
        ("TESS", "BJD - 2454833, days", {}, 3700, "BKJD"),
        ("Kepler", "BJD - 2457000, days", {}, 1500, "BTJD"),
        ("Kepler", "d", {"BJDREFI": 2454833, "BJDREFF": 0.0}, 500, "BKJD"),
        ("Kepler", "d", {"BJDREFI": 2457000}, 1500, "BTJD"),
        # Unclear: nothing stated, full BJD, another zero, or a contradiction.
        ("TESS", "d", {}, 1500, ""),
        ("TESS", "d", {}, 2459000, ""),
        ("TESS", "BJD - 2457000, days", {}, 2459000, ""),
        ("TESS", "d", {"BJDREFI": 0}, 2459000, ""),
        ("TESS", "d", {"BJDREFI": 2457000, "BJDREFF": 0.5}, 1500, ""),
        ("TESS", "BJD - 2457000, days", {"BJDREFI": 2454833}, 1500, ""),
        ("TESS", "BJD - 2457000, days", {"TIMESYS": "UTC"}, 1500, ""),
        ("TESS", "BJD - 2457000, days", {"TIMEREF": "LOCAL"}, 1500, ""),
        ("TESS", "BJD - 2457000, days", {"BJDREFI": "soon"}, 1500, ""),
    ],
)
def test_the_timing_uses_the_files_own_time_zero(
    tmp_path, mission, unit, keys, shift, system
):
    path = curve(tmp_path, mission)
    with fits.open(path, mode="update") as hdus:
        hdus[1].header["TUNIT1"] = unit
        hdus[1].header.update(keys)
        hdus[1].data["TIME"][:] += shift
    row = {"period_days": 1.0, "t0": shift + 0.5, "duration_days": 0.1}
    with patch("shaula.api.extract_features_from_lightcurve", return_value=[row]):
        result = extract_from_fits(path)
    assert result.features == [row]
    (timing,) = result.timing
    assert timing.time_system == system
    if system:
        expected = {"BKJD": 2454833.0, "BTJD": 2457000.0}[system]
        assert timing.bjd_offset == expected
        assert timing.data_start == pytest.approx(shift, abs=0.2)
    else:
        assert np.isnan(timing.bjd_offset) and np.isnan(timing.data_start)
        assert timing.n_dips == 0
