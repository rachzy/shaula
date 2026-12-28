import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from shaula.scripts.hunt_sheets import (
    build_sheet,
    load_row,
    observed_dips,
    sector_label,
    shared_dips,
    sheet_data,
)

ROW = dict(
    period_days=3.0,
    t0=4000.0,
    duration_days=0.1,
    depth_mean_per_transit=0.01,
    MES=15.0,
    crowdsap=0.9,
    centroid_shift_sigma=1.3,
)
STAR = dict(rad=1.0, rho=1.0, Teff=5772, ra=123.456, dec=-20.3, tic_id=13579)
CONE = pd.DataFrame(
    dict(
        ID=[13579, 1234, 987],
        Tmag=[10.0, 13.0, 11.0],
        dstArcSec=[0.0, 18.0, 5.0],
        is_target=[True, False, False],
    )
)


def test_sheet_names_no_star():
    row = ROW | dict(
        star="TIC13579",
        original_file="TIC13579.csv",
        twin_toi=789,
        sector=99,
        lesath="doubtful",
        score=0.99,
        matched_target="KIC123",
    )
    sheet = sheet_data(row, STAR, CONE, 2, 4)
    text = json.dumps(sheet, allow_nan=False).lower()
    for forbidden in (
        "tic",
        "kic",
        "toi",
        "lesath",
        "score",
        "13579",
        "123.456",
        "sector",
        "csv",
        "4000",
    ):
        assert forbidden not in text
    assert sheet["neighbours"][0] == dict(distance_arcsec=5.0, delta_tmag=1.0)
    assert sheet["depth_ppm"] == 10000
    assert sheet["implied_radius_earth"] == pytest.approx(10.91)
    assert sheet["shared_dips"] == 2


def test_control_and_candidate_sheets_have_the_same_keys():
    control = sheet_data(ROW | dict(candidate_label="TRUE"), STAR, CONE, 0, 4)
    candidate = sheet_data(ROW, STAR, CONE, 0, 4)
    assert control == candidate


def test_missing_value_is_written_as_not_measured():
    data = sheet_data(ROW | dict(MES=np.nan, crowdsap=np.inf), {}, None, 0, 4)
    for field in [
        "MES",
        "crowdsap",
        "neighbours",
        "implied_radius_earth",
        "secondary_depth_ppm",
        "expected_duration_hours",
    ]:
        assert data[field] == "not measured"
    json.dumps(data, allow_nan=False)


def test_shared_dips_counts_only_same_camera_and_time():
    dips = np.array([[100.0, 2], [106.0, 2]])
    others = {
        "a": np.array([[100.0, 2], [106.0, 2]]),
        "b": np.array([[100.0, 1]]),
        "c": np.array([[106.05, 2]]),
        "d": np.array([[100.03, 2]]),
        "e": np.empty((0, 2)),
    }
    assert shared_dips(dips, others) == 2
    assert shared_dips(dips, others, tolerance_hours=0.5) == 1
    assert shared_dips(np.empty((0, 2)), others) == 0


def test_only_covered_dips_keep_their_camera_and_cycle():
    sectors = [
        dict(time=np.array([3997.0, 4003.0]), camera=1),
        dict(time=np.array([4012.01]), camera=3),
    ]
    np.testing.assert_allclose(observed_dips(ROW, sectors), [[3997.0, 1], [4003.0, 1], [4012.0, 3]])
    assert [sector_label(i) for i in (0, 25, 26, 39)] == ["A", "Z", "AA", "AN"]


def test_control_comes_from_exact_training_file_and_row(tmp_path):
    (tmp_path / "extracted").mkdir()
    name = "TIC1_20261222.csv"
    (tmp_path / name).write_text("period_days\n1\n2\n")
    (tmp_path / "extracted" / name).write_text("period_days\n3\n4\n")
    req = SimpleNamespace(star="TIC1", original_file=name, original_row=1)
    assert load_row(req, tmp_path, tmp_path, {"TIC1"}).period_days == 2
    assert load_row(req, tmp_path, tmp_path, set()).period_days == 4
    req.original_file = "../TIC1_20261222.csv"
    with pytest.raises(ValueError):
        load_row(req, tmp_path, tmp_path, set())


def test_build_sheet_has_only_anonymous_files(tmp_path):
    t = np.arange(3999.0, 4010.0, 1 / 720)
    flux = 1 - 0.01 * (np.abs((t - 4000 + 1.5) % 3 - 1.5) < 0.05) + 0.001 * np.sin(t * 1000)
    sector = dict(time=t, camera=1, sector=95, flux=flux)
    curve = SimpleNamespace(time=SimpleNamespace(value=t), flux=SimpleNamespace(value=flux))
    build_sheet(tmp_path, ROW, STAR, CONE, dict(curve=curve, sectors=[sector]), {})
    assert {p.name for p in tmp_path.iterdir()} == {
        "sheet.json",
        "folds.png",
        "dips.png",
        "sectors.png",
    }
    data = json.loads((tmp_path / "sheet.json").read_text())
    assert data["observed_dips"] == 4
    assert data["duration_hours"] == pytest.approx(2.4)


def test_one_hour_boundary_is_inclusive_at_btjd_precision():
    target = np.array([[2000.0, 1]])
    assert shared_dips(target, {"a": np.array([[2000.0 + 1 / 24, 1]])}) == 1
    assert shared_dips(target, {"a": np.array([[2000.0 + 1 / 24 + 1e-6, 1]])}) == 0


def test_dense_event_plot_keeps_gaps(tmp_path):
    from shaula.scripts.hunt_sheets import individual

    centres = np.arange(50.0)
    t = np.arange(-0.5, 50.0, 1 / 720)
    t = t[(t < 9.95) | (t > 10.01)]
    individual(tmp_path / "dips.png", t, np.sin(t * 100), centres, 1.0, 0.1)
    assert (tmp_path / "dips.png").read_bytes().startswith(b"\x89PNG")
