"""Prove that no held-out star is in a set of result files, without naming any.

    python -m shaula.scripts.check_holdout_free RESULTS.csv...

Each CSV needs a ``star`` column (``TIC123``, ``KIC 123``, ...). Every star is
looked up in ``data/targets/holdout_stars.csv`` under all its catalogue IDs
(``data/stars/cross_ids.csv``). Only counts are printed, in the order the files
were given, since a file name can hold a star too; the exit code is 1
when a held-out star is found.
"""

from __future__ import annotations

import argparse
import csv
import warnings
from collections.abc import Sequence
from pathlib import Path

from ..holdout import HOLDOUT_PATH, HoldoutGuard, star_key


def count(path: Path, guard: HoldoutGuard) -> tuple[int, int, int, int]:
    """Rows, stars, held-out stars, and stars without an entry in the ID table."""
    with path.open(newline="") as f:
        stars = [star_key(row["star"]) for row in csv.DictReader(f)]
    unique = set(stars)
    held = sum(star in guard.blocked for star in unique)
    return len(stars), len(unique), held, sum(s not in guard.groups for s in unique)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args(argv)
    with warnings.catch_warnings():
        # The guard's warnings name stars.
        warnings.simplefilter("ignore")
        guard = HoldoutGuard(HOLDOUT_PATH)
    with HOLDOUT_PATH.open(newline="") as f:
        listed = len({star_key(row["star"]) for row in csv.DictReader(f)})
    print(f"{listed} held-out stars, {len(guard.blocked)} catalogue IDs")
    found = 0
    for number, path in enumerate(args.results, 1):
        rows, stars, held, unknown = count(path, guard)
        found += held
        print(
            f"file {number}: {rows} rows, {stars} stars, {held} held out, "
            f"{unknown} checked by exact ID only"
        )
    print("FAILED: held-out stars found" if found else "OK: no held-out star")
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main())
