"""Labels decided by hand for stars with two TIC IDs (Henrique, 2026-12-25)."""

from __future__ import annotations

import csv
import io

import pandas as pd
import pytest

from shaula.scripts.add_epoch_check import check_csv
from shaula.scripts.relabel_duplicate_tics import main
from shaula.scripts.relabel_unmatched import relabel_unmatched_rows
from shaula.utils.duplicate_tics import load_decisions, undone_decisions

DECISIONS = """\
star,toi,period_days,old_label,old_fp_source,new_label,matched_target,same_star_toi,same_star_tic
TIC1,TOI-1.01,10.0,FALSE-POSITIVE,toi:fa,UNKNOWN,TOI-1.01,TOI-91.01,TIC91
TIC2,TOI-2.01,4.0,FALSE-POSITIVE,toi:fa,CONFIRMED,Planet b,TOI-3.01,TIC3
TIC3,TOI-3.01,4.0,CONFIRMED,,DROPPED,Planet b,TOI-2.01,TIC2
TIC4,TOI-4.01,5.0,FALSE-POSITIVE,toi:fa,FALSE-POSITIVE,TOI-4.01,TOI-94.01,TIC94
"""
HEADER = "period_days,t0,candidate_label,matched_target,fp_source"
ROWS = {
    "TIC1": [
        "10.001,1.50,FALSE-POSITIVE,TOI-1.01,toi:fa",
        "9.94,2.0,FALSE-POSITIVE,TOI-1.01,toi:fa",
    ],
    "TIC2": ["1.0,2.10,FALSE-POSITIVE,,unmatched", "4.0,2.0,FALSE-POSITIVE,TOI-2.01,toi:fa"],
    "TIC3": ["3.93,1.0,FALSE-POSITIVE,,unmatched", "4.0,2.00,CONFIRMED,TOI-3.01,"],
    "TIC4": ["5.0,2.0,FALSE-POSITIVE,TOI-4.01,toi:fa"],
    "TIC5": ["10.0,2.0,FALSE-POSITIVE,TOI-1.01,toi:fa"],
}


def _text(rows, header=HEADER):
    return "\n".join([header, *rows]) + "\n"


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "decisions.csv").write_text(DECISIONS)
    rows = tmp_path / "batch"
    rows.mkdir()
    for star, lines in ROWS.items():
        (rows / f"{star}_20261222.csv").write_text(_text(lines))
        (rows / f"{star}_inverted_20261222.csv").write_text(_text(lines))
    return rows


def _run(folder):
    return main([str(folder), "--decisions", str(folder.parent / "decisions.csv")])


def _read(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


def test_a_decided_row_gets_its_label_and_keeps_the_old_one(folder):
    assert _run(folder) == 0
    changed, other = (folder / "TIC1_20261222.csv").read_text().splitlines()[1:]
    assert changed == "10.001,1.50,UNKNOWN,TOI-1.01,,FALSE-POSITIVE,duplicate_tic"
    # The same TOI 0.6% off in period is another signal: not decided, not touched.
    assert other == ROWS["TIC1"][1] + ",,"
    planet = _read(folder / "TIC2_20261222.csv")[1]
    assert (planet["candidate_label"], planet["matched_target"]) == ("CONFIRMED", "Planet b")
    assert (planet["fp_source"], planet["candidate_label_original"]) == ("", "FALSE-POSITIVE")


def test_a_dropped_row_is_saved_whole_and_the_others_stay(folder):
    _run(folder)
    assert (folder / "TIC3_20261222.csv").read_text() == _text(ROWS["TIC3"][:1])
    saved = folder.parent / "dropped" / "batch__TIC3_20261222.csv"
    assert saved.read_text() == _text(ROWS["TIC3"][1:])


def test_kept_undecided_and_inverted_files_are_not_touched(folder):
    _run(folder)
    for name in ("TIC4", "TIC5", "TIC1_inverted", "TIC3_inverted"):
        assert (folder / f"{name}_20261222.csv").read_text() == _text(ROWS[name.split("_")[0]])


def test_a_second_run_changes_nothing(folder):
    _run(folder)
    before = {p: p.read_text() for p in folder.parent.rglob("*.csv")}
    assert _run(folder) == 0
    assert {p: p.read_text() for p in folder.parent.rglob("*.csv")} == before


def test_a_row_that_is_not_as_expected_is_left_and_reported(folder, capsys):
    path = folder / "TIC1_20261222.csv"
    path.write_text(_text(["10.0,1.5,CONFIRMED,TOI-1.01,"]))
    assert _run(folder) == 1
    assert path.read_text() == _text(["10.0,1.5,CONFIRMED,TOI-1.01,"])
    assert "LEFT ALONE" in capsys.readouterr().out


def test_undone_decisions_are_found(folder):
    decisions = load_decisions(folder.parent / "decisions.csv")

    def undone(star):
        return undone_decisions(star, pd.read_csv(folder / f"{star}_20261222.csv"), decisions)

    assert [len(undone(star)) for star in ROWS] == [1, 1, 1, 0, 0]
    _run(folder)
    assert [len(undone(star)) for star in ROWS] == [0, 0, 0, 0, 0]
    # A dropped planet must not come back at another period either.
    other = pd.DataFrame({"period_days": [3.93], "matched_target": ["TOI-3.01"]})
    assert undone_decisions("TIC3", other.assign(candidate_label="CONFIRMED"), decisions)


def test_pack_refuses_rows_that_undo_a_decision(folder, tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from shaula import data_store
    from shaula.utils import duplicate_tics

    store = tmp_path / "store"
    monkeypatch.setattr(duplicate_tics, "DECISIONS_PATH", tmp_path / "decisions.csv")
    (tmp_path / "holdout.csv").write_text("star,holdout_set\n")
    monkeypatch.setattr(data_store, "HOLDOUT_PATH", tmp_path / "holdout.csv")
    monkeypatch.setattr(data_store, "STORE_DIR", store)
    data_store.pack(folder, tmp_path / "other-store")  # only the training store is guarded
    with pytest.raises(ValueError, match="relabel_duplicate_tics"):
        data_store.pack(folder, store)
    assert not store.exists()
    _run(folder)
    data_store.pack(folder, store)


def test_a_later_epoch_check_keeps_the_decided_row(folder, tmp_path):
    path = folder / "TIC2_20261222.csv"
    header = HEADER + ",matched_period_ratio,epoch_residual_hours,epoch_check"
    path.write_text(_text([ROWS["TIC2"][1] + ",direct,0.3,pass"], header))
    _run(folder)
    before = path.read_text()
    check_csv(path, tmp_path)
    assert path.read_text() == before


def test_a_later_relabel_keeps_the_record_and_the_dropped_planet_stays_dropped(folder):
    reference = pd.DataFrame(
        {
            "target": ["TOI-3.01"],
            "t0": [2458000.0],
            "period_days": [4.0],
            "depth_mean_per_transit": [0.01],
            "disposition": ["CONFIRMED"],
        }
    )
    left = pd.DataFrame(
        {
            "period_days": [3.93, 10.0],
            "t0": [1000.0, 1001.0],
            "depth_mean_per_transit": [0.01, 0.01],
            "candidate_label": ["FALSE-POSITIVE", "UNKNOWN"],
            "matched_target": [None, "TOI-1.01"],
            "matched_period_ratio": [None, "direct"],
            "fp_source": ["unmatched", None],
            "candidate_label_original": [None, "FALSE-POSITIVE"],
            "relabel_reason": [None, "duplicate_tic"],
        }
    )
    # Without the decision the noisy row 2% away would inherit the planet.
    assert relabel_unmatched_rows(left, reference)["candidate_label"][0] == "CONFIRMED"
    out = relabel_unmatched_rows(left, reference, recovered={"TOI-3.01"})
    assert list(out["candidate_label"]) == ["FALSE-POSITIVE", "UNKNOWN"]
    assert out["candidate_label_original"][1] == "FALSE-POSITIVE"
    assert out["relabel_reason"][1] == "duplicate_tic"
