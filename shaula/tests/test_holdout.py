import pandas as pd

from shaula.holdout import HOLDOUT_PATH, holdout_stars, holdout_tids, star_key


def test_star_keys_match_csv_name_prefixes():
    assert star_key("TIC 12345") == "TIC12345"
    assert star_key(" tic12345 ") == "TIC12345"


def test_holdout_list_reads_stars_and_tids(tmp_path):
    path = tmp_path / "holdout.csv"
    path.write_text("star,holdout_set\nTIC 100,a\nKIC5,b\n")
    assert holdout_stars(path) == {"TIC100", "KIC5"}
    assert holdout_tids(path) == {100}


def test_missing_list_holds_nothing(tmp_path):
    assert holdout_stars(tmp_path / "none.csv") == frozenset()


def test_the_tess_blind_set_is_held_out():
    stars = holdout_stars(HOLDOUT_PATH)
    assert set(pd.read_csv(HOLDOUT_PATH).star) <= stars
    assert "KIC6922244" in stars
    assert "TIC309792357" in stars


def test_the_epw_gate5_stars_are_held_out():
    sets = pd.read_csv(HOLDOUT_PATH)["holdout_set"].value_counts()
    assert sets["tess-blind-20261215"] == 450
    assert sets["tess-blind-20261222"] == 50
    assert sets["epw-gate5-20261218"] == 154
    assert "KIC10604335" in holdout_stars(HOLDOUT_PATH)


def test_alias_chain_and_missing_ids(monkeypatch, tmp_path):
    import pytest

    from shaula import holdout

    table = tmp_path / "cross_ids.csv"
    table.write_text(
        "star,tic_id,kic_id,epic_id,source\nTIC1,1,2,,tic\nKIC2,1,,3,k2\nTIC4,,,,unresolved\n"
    )
    monkeypatch.setattr(holdout, "CROSS_IDS", table)
    path = tmp_path / "held.csv"
    path.write_text("star,holdout_set\nEPIC003,test\nTIC4,second\n")
    with pytest.warns(UserWarning, match="TIC4"):
        guard = holdout.HoldoutGuard(path)
    assert set(guard.blocked) == {"TIC1", "KIC2", "EPIC3", "TIC4"}
    with pytest.raises(holdout.HoldoutStarError, match=r"KIC2.*EPIC3.*test"):
        guard.check(["kic 002"])
    with pytest.warns(UserWarning, match="TIC5"):
        guard.check(["TIC5"])


def test_pack_refuses_aliases_in_both_directions(monkeypatch, tmp_path):
    import pytest

    from shaula import data_store, holdout

    path = tmp_path / "held.csv"
    store = tmp_path / "store"
    monkeypatch.setattr(data_store, "STORE_DIR", store)
    monkeypatch.setattr(data_store, "HOLDOUT_PATH", path)
    for held, alias in [("TIC123233041", "KIC6922244"), ("KIC6922244", "TIC123233041")]:
        path.write_text(f"star,holdout_set\n{held},blind_set\n")
        extracted = tmp_path / alias
        extracted.mkdir()
        (extracted / f"{alias}_inverted_20261223.csv").touch()
        with pytest.raises(holdout.HoldoutStarError, match=f"{alias}.*{held}.*blind_set"):
            data_store.pack(extracted, store)
        assert not store.exists()


def test_known_cross_mission_overlaps():
    from shaula.holdout import aliases

    groups = aliases()
    for tic, kic in [
        (123233041, 6922244),
        (299220166, 11502867),
        (271042217, 9410930),
        (138364831, 3351888),
        (268604331, 7778437),
        (239277658, 9305831),
        (164786087, 8544996),
        (27774415, 11359879),
    ]:
        assert f"KIC{kic}" in groups[f"TIC{tic}"]


def test_training_reference_guard_names_the_alias_and_set(tmp_path, monkeypatch):
    import pytest

    from shaula import data_store, holdout

    held = tmp_path / "held.csv"
    held.write_text("star,holdout_set\nKIC6922244,gate4\n")
    store = tmp_path / "store"
    monkeypatch.setattr(data_store, "STORE_DIR", store)
    monkeypatch.setattr(data_store, "HOLDOUT_PATH", held)
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    (extracted / "KIC9941662_20261223.csv").touch()
    (tmp_path / "toi").mkdir()
    (tmp_path / "toi/TIC123233041-toi.csv").write_text("target\na\n")
    with pytest.raises(holdout.HoldoutStarError, match=r"TIC123233041.*KIC6922244.*gate4"):
        data_store.pack(extracted, store, reference_root=tmp_path)
    assert not store.exists()
