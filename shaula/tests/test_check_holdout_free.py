import csv

from ..holdout import CROSS_IDS, HOLDOUT_PATH, HoldoutGuard
from ..scripts.check_holdout_free import main


def _write(path, stars):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows([["star"], *([star] for star in stars)])
    return str(path)


def test_a_held_out_star_is_found_under_any_id_and_never_named(tmp_path, capsys):
    guard = HoldoutGuard(HOLDOUT_PATH)
    with HOLDOUT_PATH.open(newline="") as f:
        listed = {row["star"].replace(" ", "").upper() for row in csv.DictReader(f)}
    alias = next(key for key in sorted(guard.blocked) if key not in listed)
    assert main([_write(tmp_path / f"{alias}.csv", [alias])]) == 1
    out = capsys.readouterr().out
    assert "1 held out" in out
    assert alias[3:] not in out


def test_other_stars_pass(tmp_path, capsys):
    guard = HoldoutGuard(HOLDOUT_PATH)
    with CROSS_IDS.open(newline="") as f:
        free = [r["star"] for r in csv.DictReader(f)]
    free = [star for star in free if star.replace(" ", "") not in guard.blocked][:3]
    assert main([_write(tmp_path / "good.csv", free)]) == 0
    assert "OK" in capsys.readouterr().out
