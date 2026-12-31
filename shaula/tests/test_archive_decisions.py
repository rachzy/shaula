"""Labels decided by hand against the archive's own ephemeris (2026-12-29)."""

from __future__ import annotations

import csv
import io

import pandas as pd
import pytest

from shaula.scripts.add_archive_planets import relabel_csv as add_archive_planets
from shaula.scripts.add_epoch_check import check_csv
from shaula.scripts.relabel_archive_decisions import main
from shaula.scripts.relabel_unmatched import relabel_unmatched_rows
from shaula.utils import archive_decisions
from shaula.utils.archive_decisions import REASON, load_decisions
from shaula.utils.duplicate_tics import undone_decisions

DECISIONS = """\
star,toi,period_days,old_label,old_fp_source,new_label,matched_target,archive_planet,archive_t0_bjd,archive_duration_hours
TIC1,TOI-1.01,10.0,UNKNOWN,,CONFIRMED,TOI-1.01,Planet b,2458000.0,2.0
TIC2,TOI-2.01,4.0,FALSE-POSITIVE,toi:fp,UNKNOWN,TOI-2.01,Planet c,2458000.0,2.0
"""
HEADER = (
    "period_days,t0,duration_days,candidate_label,matched_target,matched_period_ratio,"
    "fp_source,epoch_residual_hours,epoch_check"
)
# BTJD 1010.05 and 1004.0 against an archive epoch of BTJD 1000 (BJD - 2457000).
ROWS = {
    "TIC1": [
        "10.001,1010.05,0.10,UNKNOWN,TOI-1.01,direct,,5.0,fail",
        "3.30,1001.50,0.10,FALSE-POSITIVE,,,unmatched,,",
    ],
    "TIC2": ["4.0,1004.0,0.10,FALSE-POSITIVE,TOI-2.01,direct,toi:fp,0.3,pass"],
}


def _write(path, rows, header=HEADER):
    path.write_text("\n".join([header, *rows]) + "\n")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "decisions.csv").write_text(DECISIONS)
    rows = tmp_path / "batch"
    rows.mkdir()
    for star, lines in ROWS.items():
        _write(rows / f"{star}_20261222.csv", lines)
        _write(rows / f"{star}_inverted_20261222.csv", lines)
    return rows


def _run(folder):
    return main([str(folder), "--decisions", str(folder.parent / "decisions.csv")])


def _read(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


def test_decided_rows_get_the_label_and_the_archive_epoch(folder):
    inverted = (folder / "TIC1_inverted_20261222.csv").read_text()
    assert _run(folder) == 0
    path = folder / "TIC1_20261222.csv"
    planet = _read(path)[0]
    assert planet["candidate_label"] == "CONFIRMED"
    assert planet["matched_target"] == "TOI-1.01"
    assert planet["candidate_label_original"] == "UNKNOWN"
    assert planet["relabel_reason"] == REASON
    assert planet["epoch_check"] == "pass"
    assert float(planet["epoch_residual_hours"]) == pytest.approx(1.2)
    assert path.read_text().splitlines()[2] == ROWS["TIC1"][1] + ",,"
    assert list(planet)[:9] == HEADER.split(",")
    (disputed,) = _read(folder / "TIC2_20261222.csv")
    assert (disputed["candidate_label"], disputed["fp_source"]) == ("UNKNOWN", "")
    assert disputed["candidate_label_original"] == "FALSE-POSITIVE"
    assert disputed["epoch_check"] == "pass"
    assert float(disputed["epoch_residual_hours"]) == pytest.approx(0.0)
    assert (folder / "TIC1_inverted_20261222.csv").read_text() == inverted


def test_a_second_run_changes_nothing(folder):
    _run(folder)
    before = {p: p.read_text() for p in folder.glob("*.csv")}
    assert _run(folder) == 0
    assert {p: p.read_text() for p in folder.glob("*.csv")} == before


@pytest.mark.parametrize(
    "row",
    [
        ROWS["TIC1"][0].replace("UNKNOWN", "FALSE-POSITIVE"),  # not the expected label
        ROWS["TIC1"][0].replace("1010.05", "1015.0"),  # half an orbit off the archive epoch
    ],
)
def test_a_row_that_does_not_fit_the_decision_is_left_and_reported(folder, capsys, row):
    path = folder / "TIC1_20261222.csv"
    _write(path, [row])
    before = path.read_text()
    assert _run(folder) == 1
    assert path.read_text() == before
    assert "LEFT ALONE" in capsys.readouterr().out


def test_later_label_scripts_keep_the_decided_rows(folder, tmp_path):
    _run(folder)
    paths = [folder / f"{star}_20261222.csv" for star in ROWS]
    before = [p.read_text() for p in paths]
    # The TOI table that caused the wrong labels: a drifted epoch, a false positive.
    reference = pd.DataFrame(
        {
            "target": ["TOI-1.01", "TOI-2.01"],
            "t0": [2458005.0, 2458000.0],
            "period_days": [10.0, 4.0],
            "duration_days": [0.1, 0.1],
            "depth_mean_per_transit": [0.01, 0.01],
            "disposition": ["CONFIRMED", "FALSE POSITIVE"],
            "fp_flags": ["", "fp"],
            "catalog": ["toi", "toi"],
        }
    )
    planets = pd.DataFrame(
        {
            "pl_name": ["Planet b", "Planet c"],
            "pl_controv_flag": [0, 0],
            "pl_orbper": [10.0, 4.0],
            "pl_orbpererr1": [1e-5, 1e-5],
            "pl_tranmid": [2458000.0, 2458000.0],
            "pl_tranmiderr1": [1e-3, 1e-3],
            "pl_trandur": [2.0, 2.0],
            "pl_bmassj": [None, None],
        }
    )
    (tmp_path / "toi").mkdir()
    for path, star in zip(paths, ROWS, strict=True):
        reference.to_csv(tmp_path / "toi" / f"{star}-toi.csv", index=False)
        check_csv(path, tmp_path)
        assert add_archive_planets(path, planets) == []
    assert [p.read_text() for p in paths] == before
    for path in paths:
        rows = pd.read_csv(path)
        out = relabel_unmatched_rows(rows, reference)
        columns = ["candidate_label", "candidate_label_original", "relabel_reason", "epoch_check"]
        pd.testing.assert_series_equal(out.loc[0, columns], rows.loc[0, columns])


def test_pack_refuses_rows_that_undo_a_decision(folder, tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from shaula import data_store

    store = tmp_path / "store"
    monkeypatch.setattr(archive_decisions, "DECISIONS_PATH", tmp_path / "decisions.csv")
    (tmp_path / "holdout.csv").write_text("star,holdout_set\n")
    monkeypatch.setattr(data_store, "HOLDOUT_PATH", tmp_path / "holdout.csv")
    monkeypatch.setattr(data_store, "STORE_DIR", store)
    data_store.pack(folder, tmp_path / "other-store")  # only the training store is guarded
    with pytest.raises(ValueError, match="relabel_archive_decisions"):
        data_store.pack(folder, store)
    assert not store.exists()
    _run(folder)
    data_store.pack(folder, store)


def test_training_store_has_the_eight_decided_labels():
    from shaula.data_store import STORE_DIR
    from shaula.holdout import holdout_stars

    decisions = load_decisions()
    assert sum(map(len, decisions.values())) == 8
    assert set(decisions).isdisjoint(holdout_stars())
    rows = pd.read_parquet(STORE_DIR / "features", filters=[("star", "in", list(decisions))])
    decided = rows[rows.relabel_reason == REASON].set_index("star")
    assert len(decided) == 8
    assert not decided.inverted.any()
    assert (decided.epoch_check == "pass").all()
    assert (decided.epoch_residual_hours.abs() < 0.14).all()
    for star, (decision,) in decisions.items():
        row = decided.loc[star]
        assert row.matched_target == decision["toi"]
        assert row.candidate_label == decision["new_label"]
        assert row.candidate_label_original == decision["old_label"]
        assert pd.isna(row.fp_source)
        matched = rows[(rows.star == star) & ~rows.inverted & rows.matched_target.notna()]
        assert undone_decisions(star, matched, decisions) == []
