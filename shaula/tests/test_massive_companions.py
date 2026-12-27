"""The mass cut is per published companion and only affects training labels."""

import csv

import pandas as pd
import pytest

from shaula.holdout import HoldoutStarError
from shaula.scripts.relabel_massive_companions import (
    DECISIONS,
    REVIEWED_ALIAS,
    apply_decisions,
    load_decisions,
    main,
)

HEADER = "period_days,matched_target,matched_period_ratio,epoch_check,candidate_label,fp_source"
ROW = "5.00000,TOI-1.01,direct,pass,CONFIRMED,"
DECISION = "star,toi,mass_mjup,source\nTIC1,TOI-1.01,14,paper\n"


@pytest.fixture
def batch(tmp_path):
    path = tmp_path / "tess-example" / "TIC1_20261225.csv"
    path.parent.mkdir()
    path.write_text(f"{HEADER}\n{ROW}\n{ROW.replace('1.01', '1.02')}\n")
    return path


def test_only_the_reviewed_signal_changes_once(batch):
    original = batch.read_bytes()
    for name in ("TIC1_inverted_20261225.csv", "TIC2_20261225.csv"):
        batch.with_name(name).write_bytes(original)
    decisions = {("TIC1", "TOI-1.01")}
    assert apply_decisions(batch.parents[1], decisions) == decisions
    first = batch.read_bytes()
    assert apply_decisions(batch.parents[1], decisions) == set()
    assert batch.read_bytes() == first
    for path in batch.parent.glob("*.csv"):
        if path != batch:
            assert path.read_bytes() == original
    with batch.open() as f:
        changed, sibling = csv.DictReader(f)
    assert changed["candidate_label"] == "FALSE-POSITIVE"
    assert changed["fp_source"] == "literature:mass"
    assert changed["candidate_label_original"] == "CONFIRMED"
    assert changed["relabel_reason"] == "companion_mass"
    assert changed["period_days"] == "5.00000"
    assert sibling["candidate_label"] == "CONFIRMED"
    assert sibling["candidate_label_original"] == sibling["relabel_reason"] == ""


@pytest.mark.parametrize("mass", ["13", "12.99", "NaN", "inf"])
def test_mass_must_be_finite_and_strictly_above_cut(tmp_path, mass):
    table = tmp_path / "decisions.csv"
    table.write_text(DECISION.replace(",14,", f",{mass},"))
    with pytest.raises(ValueError):
        load_decisions(table)


def test_blocked_alias_stops_before_reading_files(batch, monkeypatch):
    from shaula.scripts import relabel_massive_companions as script

    monkeypatch.setattr(script, "holdout_stars", lambda: {"TIC1"})
    with pytest.raises(HoldoutStarError):
        apply_decisions(batch.parents[1], {("TIC1", "TOI-1.01")})


@pytest.mark.parametrize(
    "old,new", [("direct", "2P"), ("direct", "P/5"), ("pass", "fail"), ("CONFIRMED", "UNKNOWN")]
)
def test_unreviewed_match_or_label_does_not_get_overwritten(batch, old, new):
    batch.write_text(batch.read_text().replace(old, new))
    before = batch.read_bytes()
    assert not apply_decisions(batch.parents[1], {("TIC1", "TOI-1.01")})
    assert batch.read_bytes() == before


def test_preserves_earlier_original_label(batch):
    batch.write_text(f"{HEADER},candidate_label_original,relabel_reason\n{ROW},UNKNOWN,earlier\n")
    apply_decisions(batch.parents[1], {("TIC1", "TOI-1.01")})
    assert batch.read_text().endswith("literature:mass,UNKNOWN,companion_mass\n")


def test_training_store_keeps_the_reviewed_companions_negative():
    from shaula.data_store import STORE_DIR
    from shaula.holdout import holdout_stars

    decisions = load_decisions(DECISIONS)
    stars = {star for star, _ in decisions}
    assert stars.isdisjoint(holdout_stars())
    rows = pd.read_parquet(STORE_DIR / "features", filters=[("star", "in", list(stars))])
    reviewed = rows[rows.relabel_reason == "companion_mass"]
    assert len(reviewed) == len(decisions) == 14
    assert set(zip(reviewed.star, reviewed.matched_target)) == decisions
    assert reviewed.matched_period_ratio.eq("direct").fillna(False).all()
    assert reviewed.epoch_check.eq("pass").fillna(False).all()
    assert (reviewed.candidate_label == "FALSE-POSITIVE").all()
    assert (reviewed.fp_source == "literature:mass").all()
    assert reviewed.candidate_label_original.notna().all()
    assert not reviewed.inverted.any()
    confirmed = rows[rows.candidate_label == "CONFIRMED"]
    assert decisions.isdisjoint(zip(confirmed.star, confirmed.matched_target))


def test_only_the_reviewed_alias_becomes_unknown(batch):
    path = batch.with_name("TIC156514476_20261225.csv")
    alias = "2.885189,TOI-6884.01,P/5,pass,CONFIRMED,"
    path.write_text(
        f"{HEADER}\n{alias}\n{alias.replace('P/5', 'direct')}\n"
        f"{alias.replace('2.885189', '3.0')}\n"
    )
    assert apply_decisions(batch.parents[1], {REVIEWED_ALIAS}) == {REVIEWED_ALIAS}
    with path.open() as f:
        changed, direct, other = csv.DictReader(f)
    assert changed["candidate_label"] == "UNKNOWN"
    assert changed["fp_source"] == ""
    assert changed["candidate_label_original"] == "CONFIRMED"
    assert changed["relabel_reason"] == "companion_mass_alias"
    assert direct["candidate_label"] == other["candidate_label"] == "CONFIRMED"


def test_training_store_keeps_toi_6884_alias_unknown():
    from shaula.data_store import STORE_DIR
    from shaula.holdout import holdout_stars

    assert "TIC156514476" not in holdout_stars()
    rows = pd.read_parquet(
        STORE_DIR / "features",
        filters=[("star", "=", "TIC156514476"), ("matched_target", "=", "TOI-6884.01")],
    )
    (alias,) = rows.itertuples()
    assert not alias.inverted
    assert alias.matched_period_ratio == "P/5"
    assert alias.period_days == pytest.approx(2.885189, abs=5e-7)
    assert alias.candidate_label == "UNKNOWN"
    assert alias.candidate_label_original == "CONFIRMED"
    assert alias.relabel_reason == "companion_mass_alias"
    assert pd.isna(alias.fp_source)


def test_report_lists_all_missing_but_recognizes_current_and_prior_relabels(batch, capsys):
    root = batch.parents[1]
    table = root / "decisions.csv"
    table.write_text(DECISION + "TIC2,TOI-2.01,15,paper\nTIC3,TOI-3.01,16,paper\n")
    batch.with_name("TIC2_20261225.csv").write_text(
        f"{HEADER}\n5,TOI-2.01,direct,pass,FALSE-POSITIVE,toi:fp\n"
    )
    batch.with_name("TIC156514476_20261225.csv").write_text(
        f"{HEADER}\n2.885189,TOI-6884.01,P/5,pass,CONFIRMED,\n"
    )
    for count in (2, 0):
        assert main(root, table) == 0
        result = capsys.readouterr()
        assert f"Updated {count} " in result.out
        assert result.err.splitlines() == [
            "No relabelled row for TIC2 TOI-2.01",
            "No relabelled row for TIC3 TOI-3.01",
        ]


def test_report_fails_for_remaining_confirmations_even_with_a_relabelled_row(batch, capsys):
    root = batch.parents[1]
    table = root / "decisions.csv"
    table.write_text(DECISION + "TIC1,TOI-1.02,15,paper\n")
    skipped = ROW.replace("direct", "2P")
    batch.write_text(f"{HEADER}\n{ROW}\n{skipped}\n{skipped.replace('1.01', '1.02')}\n")
    assert main(root, table) == 1
    errors = capsys.readouterr().err
    assert "No relabelled row for TIC1 TOI-1.01" not in errors
    assert "No relabelled row for TIC1 TOI-1.02" in errors
    assert "Still CONFIRMED: TIC1 TOI-1.01" in errors
    assert "Still CONFIRMED: TIC1 TOI-1.02" in errors
