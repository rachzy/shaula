"""Epoch check on catalogue matches (Fang, 2026-12-18)."""

from __future__ import annotations

import math
from fractions import Fraction

import pandas as pd
import pytest

from ..scripts.add_epoch_check import check_csv
from ..utils.compare_extracted_confirmed import (
    _alias_ratios,
    _ratio_label,
    match_candidate_rows,
    parse_ratio_label,
)
from ..utils.ephemeris import harmonic_epoch_residual, mission_time
from ..utils.label_candidates import label_candidate_rows

# A TOI in full BJD; its transits in BTJD fall on 1000.5 + 10 k.
TOI = pd.DataFrame(
    {
        "target": ["TOI-1.01"],
        "period_days": [10.0],
        "t0": [2458000.5],
        "duration_days": [0.125],
        "disposition": ["CONFIRMED"],
        "fp_flags": [""],
        "catalog": ["toi"],
    }
)


def _label(**row):
    return label_candidate_rows([row], TOI)[0]


def test_residual_is_measured_on_transits_both_signals_share():
    # P/2: every other row transit is a TOI transit, so 5 d is on the grid.
    assert harmonic_epoch_residual(1005.0, 1000.0, 10.0, 2) == pytest.approx(0.0)
    assert harmonic_epoch_residual(1005.0, 1000.0, 10.0, 1) == pytest.approx(-5.0)
    # 3P/5: shared transits every P/5 = 2 d.
    assert harmonic_epoch_residual(1006.1, 1000.0, 10.0, 5) == pytest.approx(0.1)
    assert math.isnan(harmonic_epoch_residual(1.0, 0.0, float("nan")))


def test_mission_time_reduces_only_full_julian_dates():
    assert mission_time(2458000.5, "TESS") == pytest.approx(1000.5)
    assert mission_time(1000.5, "TESS") == 1000.5
    assert mission_time(2455000.0, "Kepler") == pytest.approx(167.0)


def test_ratio_labels_round_trip():
    for ratio in _alias_ratios():
        assert parse_ratio_label(_ratio_label(ratio)) == ratio
    assert parse_ratio_label("unmatched") is None
    assert parse_ratio_label("near") is None
    assert parse_ratio_label("1.987278287425187") == 2
    assert parse_ratio_label("0.6715790939394664") == Fraction(2, 3)


def test_a_direct_match_on_a_transit_stays_confirmed():
    row = _label(period_days=10.001, t0=1020.52, duration_days=0.12)
    assert row["candidate_label"] == "CONFIRMED"
    assert row["epoch_check"] == "pass"
    assert row["epoch_residual_hours"] == pytest.approx(0.48)


def test_a_period_match_off_the_transits_is_unknown_not_false():
    row = _label(period_days=10.001, t0=1025.5, duration_days=0.12)
    assert row["candidate_label"] == "UNKNOWN"
    assert row["matched_target"] == "TOI-1.01"
    assert row["matched_period_ratio"] == "direct"
    assert row["fp_source"] == ""
    assert row["epoch_check"] == "fail"
    assert abs(row["epoch_residual_hours"]) == pytest.approx(120.0)


def test_the_tolerance_is_the_reference_duration_with_a_one_hour_floor():
    # T14 is 3 h: 2.9 h off passes, 3.1 h fails.
    assert _label(period_days=10.0, t0=1000.5 + 2.9 / 24)["epoch_check"] == "pass"
    assert _label(period_days=10.0, t0=1000.5 + 3.1 / 24)["epoch_check"] == "fail"
    short = TOI.assign(duration_days=0.01)
    row = label_candidate_rows([{"period_days": 10.0, "t0": 1000.5 + 0.9 / 24}], short)
    assert row[0]["epoch_check"] == "pass"


def test_a_wild_alias_needs_a_shared_transit():
    # 3P/5 = 6 d: shared transits every 2 d from 1000.5.
    on = _label(period_days=6.0, t0=1002.5)
    off = _label(period_days=6.0, t0=1003.5)
    unchecked = _label(period_days=6.0)
    assert (on["candidate_label"], on["matched_period_ratio"]) == ("CONFIRMED", "3P/5")
    assert off["candidate_label"] == "UNKNOWN"
    assert unchecked["candidate_label"] == "UNKNOWN"
    assert unchecked["epoch_check"] == ""


def test_a_searched_harmonic_without_an_epoch_is_still_confirmed():
    assert _label(period_days=20.0)["candidate_label"] == "CONFIRMED"
    assert _label(period_days=10.0 / 3)["candidate_label"] == "CONFIRMED"


def test_a_row_that_lines_up_claims_the_planet_first():
    rows = label_candidate_rows(
        [
            {"period_days": 10.0, "t0": 1004.0},  # closest period, wrong phase
            {"period_days": 10.05, "t0": 1000.5},
        ],
        TOI,
    )
    assert [row["candidate_label"] for row in rows] == ["FALSE-POSITIVE", "CONFIRMED"]


def test_false_positive_labels_ignore_the_check():
    fp = TOI.assign(disposition="FALSE POSITIVE", fp_flags="fa")
    row = label_candidate_rows([{"period_days": 10.0, "t0": 1004.0}], fp)[0]
    assert (row["candidate_label"], row["fp_source"]) == ("FALSE-POSITIVE", "toi:fa")
    assert row["epoch_check"] == "fail"


def test_an_unknown_time_base_is_not_guessed():
    reference = TOI.drop(columns="catalog").assign(target="Planet b")
    matches = match_candidate_rows(
        pd.DataFrame({"period_days": [10.0], "t0": [1000.5]}), reference
    )
    assert matches[0]["epoch_consistent"] is None
    matches = match_candidate_rows(
        pd.DataFrame({"period_days": [10.0], "t0": [1000.5]}), reference, mission="TESS"
    )
    assert matches[0]["epoch_consistent"] is True


def test_backfill_demotes_only_misaligned_confirmed_rows(tmp_path):
    (tmp_path / "toi").mkdir()
    TOI.to_csv(tmp_path / "toi" / "TIC1-toi.csv", index=False)
    path = tmp_path / "TIC1_20261218.csv"
    path.write_text(
        "period_days,t0,duration_days,max_mes,candidate_label,matched_target,"
        "matched_period_ratio,fp_source\n"
        "10.0001,1000.51,0.12,12.3456789,CONFIRMED,TOI-1.01,direct,\n"
        "6.0,1003.5,0.12,9.0,CONFIRMED,TOI-1.01,3P/5,\n"
        "7.7,1001.0,0.12,8.0,FALSE-POSITIVE,,,unmatched\n"
    )
    tally = check_csv(path, tmp_path)
    first = path.read_text()
    lines = first.splitlines()
    assert lines[0].endswith(",fp_source,epoch_residual_hours,epoch_check")
    assert lines[1].startswith("10.0001,1000.51,0.12,12.3456789,CONFIRMED,")
    assert lines[1].endswith(",pass")
    assert ",UNKNOWN,TOI-1.01,3P/5,," in lines[2] and lines[2].endswith(",fail")
    assert lines[3] == "7.7,1001.0,0.12,8.0,FALSE-POSITIVE,,,unmatched,,"
    assert tally["demoted"] == 1
    check_csv(path, tmp_path)
    assert path.read_text() == first


def test_fraction_of_a_stored_float_ratio_is_exact():
    assert Fraction(0.6).limit_denominator(10) == Fraction(3, 5)
