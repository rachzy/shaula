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
    assert len(stars) == 450
    assert "TIC309792357" in stars
