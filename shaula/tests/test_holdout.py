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
    assert len(stars) == 450 + 154  # gate 4 blind set + gate 5 EPW stars
    assert "TIC309792357" in stars


def test_the_epw_gate5_stars_are_held_out():
    sets = pd.read_csv(HOLDOUT_PATH)["holdout_set"].value_counts()
    assert sets["tess-blind-20261215"] == 450
    assert sets["epw-gate5-20261218"] == 154
    assert "KIC10604335" in holdout_stars(HOLDOUT_PATH)
