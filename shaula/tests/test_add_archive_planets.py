"""add_archive_planets: published planets the TOI table misses or has out of date."""

from __future__ import annotations

import pandas as pd
import pytest

from ..scripts import add_archive_planets as script
from ..scripts.add_archive_planets import archive_table, main, planets_by_tic, relabel_csv
from ..scripts.add_epoch_check import check_csv
from ..scripts.relabel_archive_decisions import main as relabel_archive_decisions

BTJD = 2457000.0
T0 = 1500.0


def _paper(name="X b", period=5.0, t0=T0, sigma_p=1e-6, sigma_t=1e-3, **extra):
    """One line of the archive table: a planet's ephemeris in one paper."""
    line = dict.fromkeys(script.ARCHIVE_COLUMNS)
    line |= {
        "pl_name": name,
        "tic_id": "TIC 1",
        "pl_controv_flag": 0,
        "pl_orbper": period,
        "pl_orbpererr1": sigma_p,
        "pl_orbpererr2": None if sigma_p is None else -sigma_p,
        "pl_tranmid": BTJD + t0,
        "pl_tranmiderr1": sigma_t,
        "pl_tranmiderr2": None if sigma_t is None else -sigma_t,
        "pl_trandur": 2.0,
    }
    return line | extra


def _planets(*papers):
    return pd.DataFrame(papers)


def _row(period=5.0, t0=T0, label="FALSE-POSITIVE", fp_source="unmatched", target="", **extra):
    return {
        "period_days": period,
        "t0": t0,
        "duration_days": 0.08,
        "candidate_label": label,
        "matched_target": target,
        "matched_period_ratio": "direct" if target else "",
        "fp_source": fp_source,
        "epoch_residual_hours": "",
        "epoch_check": "",
    } | extra


def _stale(**extra):
    """A row on a planet whose TOI ephemeris has drifted by hours."""
    return _row(
        label="UNKNOWN",
        fp_source="",
        target="TOI-1.01",
        epoch_residual_hours="7.5",
        epoch_check="fail",
        **extra,
    )


def _toi(disposition="CONFIRMED", period=5.0, target="TOI-1.01", t0=BTJD + T0 + 0.3):
    return {
        "target": target,
        "period_days": period,
        "t0": t0,
        "duration_days": 0.08,
        "disposition": disposition,
        "catalog": "toi",
    }


@pytest.fixture
def path(tmp_path):
    return tmp_path / "TIC1_20261218.csv"


def _write(path, *rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.read_text()


def _read(path):
    return pd.read_csv(path, keep_default_na=False)


def _left_alone(path, rows, planets, **kwargs):
    """The reasons given for review, once nothing in the file has changed."""
    before = _write(path, *rows)
    review = []
    assert relabel_csv(path, planets, review=review, **kwargs) == []
    assert path.read_text() == before
    return [r["why"] for r in review]


def test_an_unmatched_row_on_a_planets_transits_becomes_confirmed(path):
    _write(path, _row(1.9146, 1354.8833), _row(4.85, 1357.48))
    planets = _planets(_paper("TOI-178 b", 1.91456, 1354.8833 + 300 * 1.91456))
    records = relabel_csv(path, planets)
    out = _read(path)
    assert [r["candidate_label"] for r in records] == ["CONFIRMED"]
    assert out.loc[0, "candidate_label"] == "CONFIRMED"
    assert out.loc[0, "matched_target"] == "TOI-178 b"
    assert out.loc[0, "candidate_label_original"] == "FALSE-POSITIVE"
    assert out.loc[0, "relabel_reason"] == "archive_planet"
    assert out.loc[0, "epoch_check"] == "pass"
    assert out.loc[0, "fp_source"] == ""
    assert out.loc[1, "candidate_label"] == "FALSE-POSITIVE"
    assert out.loc[1, "relabel_reason"] == ""


def test_a_stale_toi_time_gives_way_to_a_good_archive_time(path):
    _write(path, _stale())
    relabel_csv(path, _planets(_paper(t0=T0 + 0.01)), reference=pd.DataFrame([_toi()]))
    row = _read(path).loc[0]
    assert row["candidate_label"] == "CONFIRMED"
    assert row["matched_target"] == "TOI-1.01"  # the direct TOI match stays
    assert row["candidate_label_original"] == "UNKNOWN"
    assert row["relabel_reason"] == "archive_planet"
    assert row["epoch_check"] == "pass"
    assert float(row["epoch_residual_hours"]) == pytest.approx(-0.24)


@pytest.mark.parametrize("reason", ["", "viable", "alias"])
def test_open_rows_on_a_planet_are_confirmed_whatever_left_them_open(path, reason):
    row = _row(label="UNKNOWN", fp_source="", relabel_reason=reason)
    if reason == "alias":  # matched to the TOI at another ratio, so not that TOI's row
        row |= {"matched_target": "TOI-1.02", "matched_period_ratio": "0.667"}
    _write(path, row)
    assert len(relabel_csv(path, _planets(_paper()))) == 1
    out = _read(path).loc[0]
    assert (out["matched_target"], out["matched_period_ratio"]) == ("X b", "direct")


def test_a_matching_period_alone_changes_nothing(path):
    rows = [_row(3.5588, 2448.77), _stale()]
    planets = _planets(_paper("K2-138 c", 3.56004, 2448.77 + 0.4), _paper("X b", t0=T0 + 1.0))
    assert _left_alone(path, rows, planets) == []


def test_agreement_must_last_a_sector(path):
    # 0.8% off in period: on the planet's transits at t0, 5 h off after 27 days.
    assert _left_alone(path, [_row(5.04)], _planets(_paper())) == []


@pytest.mark.parametrize(
    "errors",
    [
        {"sigma_p": 5e-4},  # 200 periods later: 0.1 d
        {"sigma_t": 0.05},
        {"sigma_p": None},
        {"sigma_t": None},
        {"sigma_t": 0.0},
    ],
)
def test_an_ephemeris_too_uncertain_to_decide_leaves_the_label(path, errors):
    planets = _planets(_paper(t0=T0 - 200 * 5.0, **errors))
    (why,) = _left_alone(path, [_stale()], planets)
    assert "too uncertain" in why


def test_the_tolerance_is_capped_at_an_eighth_of_a_short_period(path):
    rows = [_row(0.25, T0 + 0.9 / 24)]  # within the 1 h floor, beyond 0.75 h
    assert _left_alone(path, rows, _planets(_paper(period=0.25))) == []


def test_an_uncertain_paper_does_not_block_a_precise_one(path):
    _write(path, _stale())
    planets = _planets(_paper(), _paper(t0=T0 + 0.1, sigma_t=0.1))
    assert len(relabel_csv(path, planets)) == 1


@pytest.mark.parametrize("sigma_t", [1e-3, 0.05])
def test_papers_that_disagree_are_left_for_review(path, sigma_t):
    planets = _planets(_paper(), _paper(t0=T0 + 0.5, sigma_t=sigma_t))
    (why,) = _left_alone(path, [_stale()], planets)
    assert "papers disagree" in why


@pytest.mark.parametrize("source", ["row", "reference", "current list"])
def test_a_toi_the_tess_team_rejects_is_left_for_review(path, source):
    row = _stale()
    kwargs = {"reference": pd.DataFrame([_toi("CANDIDATE")])}
    if source == "row":
        row |= {"candidate_label": "FALSE-POSITIVE", "fp_source": "toi:fp"}
    elif source == "reference":
        kwargs = {"reference": pd.DataFrame([_toi("FALSE POSITIVE")])}
    else:
        kwargs["false_tois"] = {"TOI-1.01"}
    (why,) = _left_alone(path, [row], _planets(_paper()), **kwargs)
    assert why == "the TESS team rejects TOI-1.01"


def test_a_controversial_planet_is_left_for_review(path):
    (why,) = _left_alone(path, [_stale()], _planets(_paper(pl_controv_flag=1)))
    assert "controversial" in why


@pytest.mark.parametrize("limit", [0, 1])
def test_a_companion_above_the_mass_cut_is_never_confirmed(path, limit):
    heavy = _paper(period=None, t0=float("nan"), pl_bmassj=22.0, pl_bmassjlim=limit)
    (why,) = _left_alone(path, [_stale()], _planets(_paper(), heavy))
    assert "22 Jupiter masses" in why


def test_reviewed_companions_are_left_to_their_own_script(path):
    kwargs = {"mass_decisions": {"TOI-1.01"}}
    assert _left_alone(path, [_stale()], _planets(_paper()), **kwargs) == []


@pytest.mark.parametrize("target", ["TOI-1.01", "X b"])
def test_a_planet_already_confirmed_by_another_row_is_not_confirmed_twice(path, target):
    first = _row(5.0, T0, "CONFIRMED", "", target)
    assert _left_alone(path, [first, _stale()], _planets(_paper())) == []
    _write(path, first, _row(5.01, T0 + 0.02))
    records = relabel_csv(path, _planets(_paper()))
    assert [(r["row"], r["candidate_label"]) for r in records] == [(1, "UNKNOWN")]


def test_a_planet_confirmed_at_an_alias_is_not_confirmed_twice(path):
    alias = _row(10.0, T0, "CONFIRMED", "", "TOI-1.01") | {"matched_period_ratio": "2P"}
    assert _left_alone(path, [alias, _stale()], _planets(_paper())) == []


def test_the_closest_of_several_passing_rows_is_confirmed(path):
    _write(path, _row(5.0, T0 + 0.05), _stale())
    relabel_csv(path, _planets(_paper()))
    assert list(_read(path)["candidate_label"]) == ["UNKNOWN", "CONFIRMED"]


def test_a_confirmed_row_that_disagrees_is_reported_not_demoted(path):
    rows = [_row(5.0, T0 + 1.0, "CONFIRMED", "", "TOI-1.01")]
    (why,) = _left_alone(path, rows, _planets(_paper()))
    assert why == "no archive ephemeris agrees"


@pytest.mark.parametrize(
    "reason", ["duplicate_tic", "archive_decision", "companion_mass", "companion_mass_alias"]
)
def test_rows_labelled_by_a_decision_are_left_alone(path, reason):
    row = _stale(relabel_reason=reason)
    assert _left_alone(path, [row], _planets(_paper())) == []


@pytest.mark.parametrize("new_label", ["CONFIRMED", "UNKNOWN", "DROPPED"])
def test_a_decision_not_applied_yet_still_wins(path, new_label):
    decision = {
        "toi": "TOI-1.01",
        "matched_target": "TOI-1.01",
        "period_days": "5.0",
        "new_label": new_label,
    }
    kwargs = {"decisions": [decision], "reference": pd.DataFrame([_toi()])}
    assert _left_alone(path, [_stale()], _planets(_paper()), **kwargs) == []
    # Another row cannot take a planet whose one row the decision settles.
    _write(path, _stale(), _row(5.01, T0 + 0.02))
    labels = [r["candidate_label"] for r in relabel_csv(path, _planets(_paper()), **kwargs)]
    assert labels == (["CONFIRMED"] if new_label == "UNKNOWN" else ["UNKNOWN"])


def test_a_second_run_changes_nothing_and_the_epoch_backfill_keeps_the_rows(path, tmp_path):
    _write(path, _stale(), _row(2.0, T0), _row(2.0005, T0 + 0.02))
    planets = _planets(_paper(), _paper("Y b", 2.0))
    assert len(relabel_csv(path, planets)) == 3
    once = path.read_text()
    assert relabel_csv(path, planets) == []
    (tmp_path / "toi").mkdir()
    pd.DataFrame([_toi()]).to_csv(tmp_path / "toi" / "TIC1-toi.csv", index=False)
    check_csv(path, tmp_path)  # the TOI epoch still fails, and is not used
    assert path.read_text() == once


def test_the_epoch_check_then_the_archive_repairs_a_stale_match(path, tmp_path):
    _write(path, _row(label="CONFIRMED", fp_source="", target="TOI-1.01"))
    (tmp_path / "toi").mkdir()
    reference = pd.DataFrame([_toi()])
    reference.to_csv(tmp_path / "toi" / "TIC1-toi.csv", index=False)
    check_csv(path, tmp_path)
    assert _read(path).loc[0, "candidate_label"] == "UNKNOWN"
    relabel_csv(path, _planets(_paper()), reference=reference)
    assert _read(path).loc[0, "candidate_label"] == "CONFIRMED"


@pytest.fixture
def archive(tmp_path):
    """The two cached tables, with the same planet on TIC 1 and TIC 2."""
    table = _planets(_paper(), _paper(tic_id="TIC 2"))
    table.to_csv(tmp_path / "archive_planets.csv", index=False)
    pd.DataFrame(columns=["tid", "toidisplay"]).to_csv(
        tmp_path / script.FALSE_TOIS_NAME, index=False
    )
    return tmp_path / "archive_planets.csv"


def _main(folder, archive):
    return main([str(folder), "--archive", str(archive), "--toi-dir", str(archive.parent)])


def test_held_out_and_inverted_files_are_skipped(tmp_path, archive, monkeypatch, capsys):
    batch = tmp_path / "batch"
    batch.mkdir()
    names = ["TIC1_20261218.csv", "TIC1_inverted_20261218.csv", "TIC2_20261218.csv"]
    before = [_write(batch / name, _stale()) for name in names]
    monkeypatch.setattr(script, "holdout_stars", lambda: {"TIC2"})
    assert _main(batch, archive) == 0
    changed = [(batch / name).read_text() != text for name, text in zip(names, before, strict=True)]
    assert changed == [True, False, False]
    assert "Skipped 1 CSVs of held-out stars" in capsys.readouterr().out


def test_the_hand_made_list_gives_the_same_file_before_or_after(tmp_path, archive, monkeypatch):
    decisions = tmp_path / "decisions.csv"
    decisions.write_text(
        "star,toi,period_days,old_label,old_fp_source,new_label,matched_target,"
        "archive_planet,archive_t0_bjd,archive_duration_hours\n"
        f"TIC1,TOI-1.01,5.0,UNKNOWN,,CONFIRMED,TOI-1.01,X b,{BTJD + T0},2.0\n"
    )
    monkeypatch.setattr(script.archive_decisions, "DECISIONS_PATH", decisions)
    monkeypatch.setattr(script, "holdout_stars", frozenset)
    results = []
    for order in ("archive first", "list first"):
        batch = tmp_path / order.replace(" ", "-")
        batch.mkdir()
        _write(batch / "TIC1_20261218.csv", _stale())
        steps = [
            lambda b=batch: _main(b, archive),
            lambda b=batch: relabel_archive_decisions([str(b), "--decisions", str(decisions)]),
        ]
        for step in steps if order == "archive first" else reversed(steps):
            assert step() == 0
        results.append((batch / "TIC1_20261218.csv").read_text())
    assert results[0] == results[1]
    assert "archive_decision" in results[0]


def test_planets_are_grouped_by_integer_tic():
    groups = planets_by_tic(_planets(_paper(tic_id="TIC 42"), _paper(tic_id=None)))
    assert list(groups) == [42]


def test_a_table_without_errors_is_refused():
    with pytest.raises(ValueError, match="--fetch"):
        planets_by_tic(pd.DataFrame({"pl_name": ["X b"], "tic_id": ["TIC 1"]}))


def test_the_cached_table_keeps_usable_lines_only():
    link = "<a refstr=A href=https://ui.adsabs.harvard.edu/abs/2020Natur.583...39A/abstract>A</a>"
    base = {"default_flag": 0, "pl_refname": link, "pl_orbperlim": 0, "pl_tranmidlim": 0}
    raw = _planets(
        _paper("ephemeris") | base,
        _paper("limit") | base | {"pl_tranmidlim": 1},
        _paper("limit, default") | base | {"pl_orbperlim": 1, "default_flag": 1},
        _paper("heavy", t0=float("nan")) | base | {"pl_bmassj": 20.0},
        _paper("light", t0=float("nan")) | base | {"pl_bmassj": 2.0},
    )
    table = archive_table(raw).set_index("pl_name")
    assert list(table.index) == ["ephemeris", "heavy", "limit, default"]
    assert table.loc["ephemeris", "pl_refname"] == "2020Natur.583...39A"
    assert pd.isna(table.loc["limit, default", "pl_orbper"])


def test_the_cached_tables_give_the_labels_decided_by_hand(tmp_path):
    from ..data_store import STORE_DIR
    from ..utils.archive_decisions import load_decisions

    decisions = load_decisions()
    planets = planets_by_tic(pd.read_csv(script.DEFAULT_ARCHIVE, low_memory=False))
    false_tois = pd.read_csv(script.DEFAULT_ARCHIVE.with_name(script.FALSE_TOIS_NAME))
    rows = pd.read_parquet(STORE_DIR / "features", filters=[("star", "in", list(decisions))])
    rows = rows[rows["relabel_reason"] == "archive_decision"].set_index("star")
    given = {}
    for star, (decision,) in decisions.items():
        path = tmp_path / f"{star}_20261229.csv"
        row = rows.loc[star]
        _write(
            path,
            _row(
                row["period_days"],
                row["t0"],
                decision["old_label"],
                decision["old_fp_source"],
                decision["toi"],
                duration_days=row["duration_days"],
            ),
        )
        tic = int(star[3:])
        rejected = set(false_tois.loc[false_tois["tid"] == tic, "toidisplay"])
        relabel_csv(path, planets[tic], false_tois=rejected)
        given[decision["toi"]] = _read(path).loc[0, "candidate_label"]
    assert given.pop("TOI-1836.02") == "FALSE-POSITIVE"  # left for a person, who decided UNKNOWN
    assert set(given.values()) == {"CONFIRMED"} and len(given) == 7
