import numpy as np
import pandas as pd
import pytest

from shaula.scripts.select_hunt_stars import draw, eligible

STAR = dict(
    tic_id=1, ra=0.0, dec=0.0, logg=4.1, rad=1.1, Tmag=12.0, contratio=0.1, lumclass="DWARF"
)


def select(sectors=5, known=(), blocked=(), **values):
    star = STAR | values
    return eligible(
        pd.DataFrame([star]),
        pd.Series({star["tic_id"]: sectors}),
        pd.DataFrame(known, columns=["tic_id", "ra", "dec", "kind"]),
        pd.DataFrame(blocked, columns=["tic_id", "ra", "dec"]),
    )


def test_limits_are_inclusive():
    assert select().tic_id.tolist() == [1]


@pytest.mark.parametrize(
    "field,value",
    [
        ("logg", 4.09),
        ("rad", 1.11),
        ("Tmag", 12.01),
        ("contratio", 0.11),
        ("sectors", 4),
        ("lumclass", "GIANT"),
    ],
)
def test_each_limit_rejects(field, value):
    assert select(**{field: value}).empty


@pytest.mark.parametrize("field", ["logg", "rad", "Tmag", "contratio", "sectors", "lumclass"])
def test_missing_value_rejects(field):
    assert select(**{field: np.nan}).empty


def test_known_signal_within_42_arcsec_rejects():
    assert select(known=[(2, 0, 41.9 / 3600, "planet")]).empty
    assert len(select(known=[(2, 0, 42.1 / 3600, "binary")])) == 1
    assert select(known=[(1, 5, 0, "ctoi")]).empty


def test_vsx_variable_counts_only_for_the_star():
    assert select(known=[(None, 0, 0.5 / 3600, "variable")]).empty
    assert len(select(known=[(None, 0, 20 / 3600, "variable")])) == 1


def test_blocked_by_alias_and_by_21_arcsec():
    assert select(tic_id=123233041, blocked=[("KIC6922244", 1, 1)]).empty
    assert select(blocked=[(123233041, 0, 20.9 / 3600)]).empty
    assert len(select(blocked=[(123233041, 0, 21.1 / 3600)])) == 1


def test_compare_at_common_epoch():
    blocked = [(123233041, 0, 30 / 3600)]
    assert select(pmDEC=1000, blocked=blocked).empty
    assert len(select(pmDEC=1000, RA_orig=0, Dec_orig=0, blocked=blocked)) == 1


def test_draw_is_repeatable():
    pool = pd.DataFrame({"tic_id": range(500), "n_sectors": 6})
    result = draw(pool)
    pd.testing.assert_frame_equal(result, draw(pool))
    assert result.order.tolist() == list(range(1, 301))
    assert result.target.nunique() == 300
    assert result.fake[:30].value_counts().to_dict() == {"clear": 20, "weak": 10}
    assert (result.fake[30:] == "").all()


def test_sector_count_deduplicates_each_list(tmp_path):
    from shaula.scripts.select_hunt_stars import sector_counts

    (tmp_path / "all_targets_S001_v1.csv").write_text("# test\nTICID,Tmag\n2,14\n2,14\n3,10\n")
    (tmp_path / "all_targets_S060_v2.csv").write_text("TICID,Tmag\n2,14\n")
    assert sector_counts(tmp_path).to_dict() == {2: 2, 3: 1}


def test_fallback_stops_at_first_sufficient_pool():
    from shaula.scripts.select_hunt_stars import choose_pool

    tic = pd.DataFrame([STAR | {"tic_id": i} for i in range(310)])
    sectors = pd.Series([5] * 299 + [4] * 3 + [3] * 8)
    empty = pd.DataFrame(columns=["tic_id", "ra", "dec", "kind"])
    pool, trials = choose_pool(tic, sectors, empty, empty)
    assert len(pool) == 302
    assert len(trials) == 2


def test_reservation_is_idempotent_and_refuses_a_changed_draw(tmp_path):
    from shaula.scripts.select_hunt_stars import reserve

    path = tmp_path / "held.csv"
    path.write_text("star,holdout_set\nTIC1,other\n")
    targets = pd.DataFrame({"target": ["TIC 2"]})
    reserve(targets, path)
    reserve(targets, path)
    assert path.read_text() == "star,holdout_set\nTIC1,other\nTIC2,hunt-20261227\n"
    with pytest.raises(ValueError):
        reserve(pd.DataFrame({"target": ["TIC 3"]}), path)


def test_known_tic_with_another_id_is_blocked():
    assert select(KIC=6922244, blocked=[(123233041, 10, 0)]).empty


def test_binary_in_vsx_uses_wider_limit():
    from shaula.scripts.select_hunt_stars import vsx_kind

    assert vsx_kind("EA/SD") == "binary"
    assert vsx_kind("ROT|EW:") == "binary"
    assert vsx_kind("ELL") == "variable"


def test_ambiguous_source_positions_fail_closed():
    from shaula.scripts.select_hunt_stars import blocked_positions

    stars = pd.DataFrame([STAR])
    with pytest.raises(ValueError, match="TIC2"):
        blocked_positions(stars, {"TIC1", "TIC2"}, pd.DataFrame())


def test_missing_fallback_motion_cannot_silently_move_a_star():
    assert select(pmRA=np.nan, pmDEC=np.nan, RA_orig=np.nan, Dec_orig=np.nan).empty


def test_freeze_refuses_another_draw(tmp_path):
    from shaula.scripts.select_hunt_stars import freeze

    pool = pd.DataFrame({"tic_id": range(40), "n_sectors": 5})
    freeze(pool, tmp_path)
    with pytest.raises(FileExistsError):
        freeze(pool.iloc[::-1], tmp_path)
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "targets.csv", keep_default_na=False), draw(pool)
    )


def test_cache_requires_both_files_and_the_correct_tic(tmp_path):
    from shaula.scripts.select_hunt_stars import cached

    folder = tmp_path / "lesath-cache/tic"
    folder.mkdir(parents=True)
    (tmp_path / "cones").mkdir()
    (tmp_path / "cones/TIC1-tic.csv").write_text("ID,is_target\n1,True\n")
    assert not cached(1, tmp_path)
    path = folder / "1.json"
    path.write_text('{"ID": 2, "place": [1, 2, 3]}')
    assert not cached(1, tmp_path)
    path.write_text('{"ID": 1, "place": [1, 2, 3]}')
    assert cached(1, tmp_path)


def test_vsx_j2000_does_not_compare_against_moved_position():
    known = pd.DataFrame([dict(tic_id=np.nan, ra=0, dec=0, kind="variable", source="vsx")])
    blocked = pd.DataFrame(columns=["tic_id", "ra", "dec"])
    tic = pd.DataFrame([STAR | {"pmDEC": 1000}])
    assert eligible(tic, pd.Series({1: 5}), known, blocked).empty
    known["dec"] = 15.5 / 3600
    assert len(eligible(tic, pd.Series({1: 5}), known, blocked)) == 1


def test_missing_stellar_batch_cannot_trigger_relaxation():
    from shaula.scripts.select_hunt_stars import check_coverage

    with pytest.raises(ValueError, match="Incomplete TIC"):
        check_coverage(pd.Series({1: 4, 2: 5}), pd.DataFrame([STAR]), 5)


def test_holdout_waits_for_complete_cache(tmp_path):
    from shaula.scripts.select_hunt_stars import reserve_cached

    held = tmp_path / "holdout.csv"
    held.write_text("star,holdout_set\n")
    (tmp_path / "targets.csv").write_text("target\nTIC 1\nTIC 2\n")
    with pytest.raises(ValueError, match="cache"):
        reserve_cached(tmp_path, held)
    assert held.read_text() == "star,holdout_set\n"


def test_prefetch_uses_saved_cone(tmp_path):
    from shaula.scripts.select_hunt_stars import prefetch_cone

    folder = tmp_path / "cones"
    folder.mkdir()
    (folder / "TIC1-tic.csv").write_text("ID,is_target\n2,True\n")
    with pytest.raises(ValueError, match="TIC1"):
        prefetch_cone(1, tmp_path)


def test_fresh_cone_accepts_mast_string_identifier(monkeypatch, tmp_path):
    from shaula.scripts import add_neighbour_depth
    from shaula.scripts.select_hunt_stars import prefetch_cone

    table = pd.DataFrame({"ID": ["42", "93"], "is_target": [True, False]})
    monkeypatch.setattr(add_neighbour_depth, "fetch_cone", lambda prefix, number: table)
    fresh = prefetch_cone(42, tmp_path)
    saved = prefetch_cone(42, tmp_path)
    assert fresh.ID.tolist() == saved.ID.tolist() == [42, 93]


def test_pilot_is_reserved_with_cross_mission_aliases():
    from shaula.holdout import HOLDOUT_PATH, HoldoutGuard, star_key
    from shaula.scripts.select_hunt_stars import ROOT

    targets = pd.read_csv(HOLDOUT_PATH.parents[1] / "hunt" / ROOT.name / "targets.csv")
    guard = HoldoutGuard(HOLDOUT_PATH)
    keys = set(targets.target.map(star_key))
    assert len(keys) == 300
    assert keys <= guard.groups.keys()
    assert all((key, ROOT.name) in guard.blocked[key] for key in keys)
    assert ("TIC123317643", ROOT.name) in guard.blocked["KIC8006792"]
    assert ("TIC386883908", ROOT.name) in guard.blocked["EPIC251384914"]
