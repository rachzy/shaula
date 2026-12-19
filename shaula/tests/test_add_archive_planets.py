"""add_archive_planets: unmatched TESS rows that recover a published planet."""

from __future__ import annotations

import pandas as pd

from ..scripts.add_archive_planets import planets_by_tic, relabel_csv
from ..scripts.add_epoch_check import check_csv

BTJD = 2457000.0


def _planets(*rows):
    return pd.DataFrame(
        rows, columns=["pl_name", "tic_id", "pl_orbper", "pl_tranmid", "pl_trandur"]
    )


def _write(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.read_text()


def _row(period, t0, label="FALSE-POSITIVE", fp_source="unmatched", target=""):
    return {
        "period_days": period,
        "t0": t0,
        "duration_days": 0.08,
        "candidate_label": label,
        "matched_target": target,
        "matched_period_ratio": "direct" if target else "",
        "fp_source": fp_source,
    }


def test_an_unmatched_row_on_a_planets_transits_becomes_confirmed(tmp_path):
    path = tmp_path / "TIC1_20261218.csv"
    _write(path, [_row(1.9146, 1354.8833), _row(4.85, 1357.48)])
    planets = _planets(("TOI-178 b", "TIC 1", 1.91456, BTJD + 1354.8833 + 300 * 1.91456, 1.69))
    records = relabel_csv(path, planets)
    out = pd.read_csv(path, keep_default_na=False)
    assert [r["candidate_label"] for r in records] == ["CONFIRMED"]
    assert out.loc[0, "candidate_label"] == "CONFIRMED"
    assert out.loc[0, "matched_target"] == "TOI-178 b"
    assert out.loc[0, "candidate_label_original"] == "FALSE-POSITIVE"
    assert out.loc[0, "relabel_reason"] == "archive_planet"
    assert out.loc[0, "epoch_check"] == "pass"
    assert out.loc[0, "fp_source"] == ""
    assert out.loc[1, "candidate_label"] == "FALSE-POSITIVE"
    assert out.loc[1, "relabel_reason"] == ""


def test_off_epoch_rows_and_other_periods_are_left_alone(tmp_path):
    path = tmp_path / "TIC1_20261218.csv"
    before = _write(path, [_row(3.5588, 2448.77)])
    planets = _planets(("K2-138 c", "TIC 1", 3.56004, BTJD + 2448.77 + 0.4, 2.38))
    assert relabel_csv(path, planets) == []
    assert path.read_text() == before


def test_a_planet_already_recovered_makes_the_row_unknown(tmp_path):
    path = tmp_path / "TIC1_20261218.csv"
    _write(
        path,
        [_row(5.0, 1000.0, "CONFIRMED", "", "TOI-1.01"), _row(5.01, 1000.02)],
    )
    planets = _planets(("X b", "TIC 1", 5.0, BTJD + 1000.0, 2.0))
    records = relabel_csv(path, planets)
    assert [r["candidate_label"] for r in records] == ["UNKNOWN"]


def test_a_second_run_changes_nothing_and_the_epoch_backfill_keeps_the_row(tmp_path):
    path = tmp_path / "TIC1_20261218.csv"
    _write(path, [_row(2.0, 1500.0)])
    planets = _planets(("Y b", "TIC 1", 2.0, BTJD + 1500.0, 2.0))
    relabel_csv(path, planets)
    once = path.read_text()
    assert relabel_csv(path, planets) == []
    check_csv(path, tmp_path)  # no reference table: the archive row is kept as is
    assert path.read_text() == once


def test_planets_are_grouped_by_integer_tic():
    table = _planets(("A b", "TIC 42", 1.0, 0.0, 1.0), ("B b", None, 1.0, 0.0, 1.0))
    groups = planets_by_tic(table)
    assert list(groups) == [42]
