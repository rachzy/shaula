"""Is the same signal also a TOI on another star of the same TESS pixel? (Fang, 2026-12-25)."""

from __future__ import annotations

import csv
import io
import math
from datetime import date

import pandas as pd
import pytest

from shaula.scripts.add_twin_check import ADDED_COLUMNS, main
from shaula.utils.twins import (
    TWIN_PERIOD_TOLERANCE,
    TWIN_RADIUS_ARCSEC,
    load_toi_table,
    read_cone,
    twin_features,
)

RA, DEC, TIC = 150.0, 60.0, 100


def _star(tic=200, east=0.0, north=3.0, **extra):
    """One TIC entry ``east``/``north`` arcsec from the row's star."""
    ra = RA + east / 3600 / math.cos(math.radians(DEC))
    return {"ID": tic, "ra": ra, "dec": DEC + north / 3600, "is_target": False, **extra}


TARGET = _star(TIC, 0.0, 0.0, is_target=True)
TWIN = _star()


def _toi(tid=200, name="TOI-2.01", period=4.0, epoch=2459000.5, **extra):
    """One TOI. The table's own position is wrong on purpose: it must not be used."""
    return {
        "tid": tid,
        "toi": name.removeprefix("TOI-"),
        "toidisplay": name,
        "tfopwg_disp": "SECRET",
        "ra": 0.0,
        "dec": 0.0,
        "pl_orbper": period,
        "pl_tranmid": epoch,
        "toi_created": "2021-06-01 12:00:00",
        **extra,
    }


def _write_table(tmp_path, *tois):
    path = tmp_path / "toi_snapshot_20261222.csv"
    pd.DataFrame(tois).to_csv(path, index=False)
    return path


@pytest.fixture
def check(tmp_path):
    def run(*tois, stars=(TWIN,), target=TARGET, period=4.0, t0=2000.5, as_of=None):
        table = load_toi_table(_write_table(tmp_path, *tois), as_of)
        cone = None if target is None else pd.DataFrame([target, *stars])
        return twin_features(period, t0, cone, table)

    return run


def test_a_toi_on_another_star_with_the_same_signal_matches(check):
    out = check(_toi())
    assert out["n_twin_tois"] == 1
    assert (out["twin_toi"], out["twin_tic"]) == ("TOI-2.01", "TIC200")
    assert out["twin_sep_arcsec"] == pytest.approx(3.0, abs=1e-6)
    assert out["twin_period_ratio"] == 1.0
    assert out["twin_epoch_gap_hours"] == pytest.approx(0.0, abs=1e-6)
    assert out["twin_toi_created"] == "2021-06-01 12:00:00"


def test_the_same_tic_is_never_its_own_twin(check):
    assert check(_toi(tid=TIC))["n_twin_tois"] == 0


def test_no_match_is_zero_with_the_other_columns_blank(check):
    out = check(_toi(period=7.3))
    assert out.pop("n_twin_tois") == 0
    assert set(out.values()) == {None}


@pytest.mark.parametrize("ratio", [0.5, 1.0, 2.0])
def test_each_period_ratio_is_the_toi_period_over_the_row_period(check, ratio):
    out = check(_toi(period=4.0 * ratio))
    assert (out["n_twin_tois"], out["twin_period_ratio"]) == (1, ratio)


@pytest.mark.parametrize("ratio", [1 / 3, 2 / 3, 1.5, 3.0])
def test_other_period_ratios_do_not_match(check, ratio):
    assert check(_toi(period=4.0 * ratio))["n_twin_tois"] == 0


@pytest.mark.parametrize("ratio", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("sign", [-1, 1])
def test_period_limit(check, ratio, sign):
    inside, outside = (4.0 * ratio * (1 + sign * TWIN_PERIOD_TOLERANCE * f) for f in (0.99, 1.01))
    assert check(_toi(period=inside))["n_twin_tois"] == 1
    assert check(_toi(period=outside))["n_twin_tois"] == 0


@pytest.mark.parametrize("axis", ["east", "north"])
def test_separation_limit(check, axis):
    def at(sep):
        star = _star(**{"east": 0.0, "north": 0.0, axis: sep})
        return check(_toi(), stars=[star])["n_twin_tois"]

    assert (at(TWIN_RADIUS_ARCSEC - 0.01), at(TWIN_RADIUS_ARCSEC + 0.01)) == (1, 0)


def test_a_toi_on_a_star_outside_the_cone_does_not_match(check):
    assert check(_toi(tid=201))["n_twin_tois"] == 0


def test_separation_across_ra_zero(check):
    target, star = TARGET | {"ra": 0.0005, "dec": 0.0}, _star(ra=359.9995, dec=0.0)
    out = check(_toi(), target=target, stars=[star])
    assert out["twin_sep_arcsec"] == pytest.approx(3.6, abs=1e-6)


def test_several_matches_are_counted_and_the_nearest_is_named(check):
    out = check(
        _toi(300, "TOI-3.01"),
        _toi(200, "TOI-2.02", period=4.001),
        _toi(200, "TOI-2.01", period=8.0),
        _toi(400, "TOI-4.01"),
        stars=[_star(300, north=9.0), _star(200, north=3.0), _star(400, north=30.0)],
    )
    # Two TOIs of the nearest star match: the one with the closer period is named.
    assert (out["n_twin_tois"], out["twin_toi"], out["twin_period_ratio"]) == (3, "TOI-2.01", 2.0)


def test_epoch_gap_is_recorded_and_never_filters(check):
    assert check(_toi(epoch=2459001.5))["twin_epoch_gap_hours"] == pytest.approx(24.0)
    # TOI at P/2 and 2P: a shared transit every P/2 and P of the row.
    half = check(_toi(period=2.0, epoch=2459002.75))
    assert half["twin_epoch_gap_hours"] == pytest.approx(6.0)
    double = check(_toi(period=8.0, epoch=2459004.75))
    assert double["twin_epoch_gap_hours"] == pytest.approx(6.0)


def test_a_match_without_an_epoch_still_counts(check):
    for out in (check(_toi(epoch=None)), check(_toi(), t0=float("nan"))):
        assert (out["n_twin_tois"], out["twin_epoch_gap_hours"]) == (1, None)


@pytest.mark.parametrize(
    "missing",
    [
        {"target": None},
        {"target": TARGET | {"is_target": False}},
        {"target": TARGET | {"ra": float("nan")}},
        {"period": float("nan")},
    ],
)
def test_a_row_that_cannot_be_checked_is_blank_not_zero(check, missing):
    assert set(check(_toi(), **missing).values()) == {None}


def test_a_toi_without_a_period_cannot_match(check):
    assert check(_toi(period=None))["n_twin_tois"] == 0


def test_as_of_ignores_tois_created_later(check):
    late = _toi(toi_created="2021-06-01 23:59:59")
    assert check(late, as_of=date(2021, 5, 31))["n_twin_tois"] == 0
    assert check(late, as_of=date(2021, 6, 1))["n_twin_tois"] == 1  # the whole day counts
    undated = _toi(toi_created=None)
    assert check(undated)["n_twin_tois"] == 1
    assert check(undated, as_of=date(2026, 1, 1))["n_twin_tois"] == 0


def test_the_status_is_never_read(tmp_path):
    table = load_toi_table(_write_table(tmp_path, _toi()))
    assert "SECRET" not in table.to_csv()


def test_a_star_without_a_saved_cone_has_none(tmp_path):
    assert read_cone(tmp_path / "TIC1-tic.csv") is None


HEADER = "period_days,t0,depth_mean_per_transit,candidate_label"
ROWS = ["4.0,2000.5,0.010,CONFIRMED", "5.5,2001.10,,FALSE-POSITIVE"]


def _run(tmp_path, *extra):
    table = _write_table(tmp_path, _toi())
    args = [str(tmp_path / "rows"), "--toi-table", str(table), "--cones", str(tmp_path / "cones")]
    return main([*args, *extra])


@pytest.fixture
def folder(tmp_path):
    rows = tmp_path / "rows"
    rows.mkdir()
    for star in ("TIC100_20261222", "TIC100_inverted_20261222", "TIC555_20261222", "KIC7_20261222"):
        (rows / f"{star}.csv").write_text("\n".join([HEADER, *ROWS]) + "\n")
    (rows / "TIC100_20261223.csv").write_text("")
    (rows / "TIC556_20261222.csv").write_text("\n")  # no detections and no cone
    cones = tmp_path / "cones"
    cones.mkdir()
    pd.DataFrame([TARGET, TWIN]).to_csv(cones / "TIC100-tic.csv", index=False)
    return rows


def _read(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


def test_script_adds_the_columns_and_keeps_every_other_cell(tmp_path, folder, capsys):
    assert _run(tmp_path) == 0
    text = (folder / "TIC100_20261222.csv").read_text()
    assert "SECRET" not in text
    lines = text.splitlines()
    assert lines[0] == HEADER + "," + ",".join(ADDED_COLUMNS)
    assert [line[: len(row)] for line, row in zip(lines[1:], ROWS, strict=True)] == ROWS
    first, second = _read(folder / "TIC100_20261222.csv")
    assert (first["n_twin_tois"], first["twin_toi"], first["twin_tic"]) == (
        "1", "TOI-2.01", "TIC200",
    )
    assert (second["n_twin_tois"], second["twin_toi"]) == ("0", "")
    assert {first["twin_table_date"], second["twin_table_date"]} == {"2026-12-22"}
    assert first["twin_as_of"] == "2026-12-22"
    # No cone: blank, not 0, and the star is named.
    assert {row[c] for row in _read(folder / "TIC555_20261222.csv") for c in ADDED_COLUMNS} == {""}
    assert capsys.readouterr().out.endswith("1 stars have no saved cone: TIC555\n")
    # Kepler and empty files are not touched.
    assert (folder / "KIC7_20261222.csv").read_text() == "\n".join([HEADER, *ROWS]) + "\n"
    assert (folder / "TIC100_20261223.csv").read_text() == ""
    # Running it again changes nothing.
    assert _run(tmp_path) == 0
    assert (folder / "TIC100_20261222.csv").read_text() == text


def test_script_replays_an_earlier_date(tmp_path, folder):
    assert _run(tmp_path, "--as-of", "2020-01-01") == 0
    first = _read(folder / "TIC100_20261222.csv")[0]
    assert (first["n_twin_tois"], first["twin_as_of"]) == ("0", "2020-01-01")
    assert first["twin_table_date"] == "2026-12-22"


def test_script_refuses_an_as_of_date_after_the_table(tmp_path, folder):
    with pytest.raises(SystemExit):
        _run(tmp_path, "--as-of", "2026-12-23")


def test_script_needs_a_dated_table(tmp_path, folder):
    undated = tmp_path / "toi.csv"
    _write_table(tmp_path, _toi()).rename(undated)
    args = [str(folder), "--toi-table", str(undated), "--cones", str(tmp_path / "cones")]
    with pytest.raises(SystemExit):
        main(args)
    assert main([*args, "--table-date", "2026-12-22"]) == 0
