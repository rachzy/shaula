#!/usr/bin/env python3
"""Mark TESS rows whose signal is also a TOI on another star of the same pixel.

Adds ``utils.twins.TWIN_COLUMNS`` to every ``TIC<id>_...csv`` of one or more
directories, plus ``twin_table_date`` (date of the TOI table) and
``twin_as_of`` (the ``--as-of`` day, or the table's date without one).
``n_twin_tois`` is 0 for a row that was checked and has no match; all columns
are blank for a row that could not be checked. The status of a matching TOI is
never read or written: it would give away the label.

Runs offline. Star positions come from the saved TIC cones
(``data/neighbours/<STAR>-tic.csv``, written by ``add_neighbour_depth``); a
star without one stays blank and is listed. The TOI table is a saved copy of
the Exoplanet Archive ``toi`` table with its date in the file name or given as
``--table-date``; ``data/toi/toi_table_20261222.csv`` holds only the columns
the check reads (``utils.twins.TOI_COLUMNS``), so no status.

``--as-of`` ignores TOIs created after that day, to replay what was known then
(their periods and epochs are still the table's). Columns are appended, or
rewritten in place, and every other cell is kept byte-for-byte. KIC, EPIC and
empty CSVs are not touched.

Usage (from the repo root)::

    python -m shaula.scripts.add_twin_check data/extracted/tess-* \
        --toi-table data/toi/toi_table_20261222.csv [--as-of 2025-06-30]
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ..data_store import not_unpacked
from ..utils.twins import TWIN_COLUMNS, load_toi_table, read_cone, twin_features
from .add_stellar_density import star_of

DATE_COLUMNS = ("twin_table_date", "twin_as_of")
ADDED_COLUMNS = (*TWIN_COLUMNS, *DATE_COLUMNS)


def table_date_of(path: Path) -> date | None:
    """The date in a table's file name: 2026-12-22 for ``toi_table_20261222.csv``."""
    match = re.search(r"(?<!\d)(\d{8})(?!\d)", path.stem)
    return datetime.strptime(match[1], "%Y%m%d").date() if match else None


def _number(text: str) -> float:
    return float(text) if text else float("nan")


def fill_csv(
    path: Path, cone: pd.DataFrame | None, tois: pd.DataFrame, table_date: date, as_of: date
) -> Counter:
    """Write the twin columns into one CSV; return a tally of its rows."""
    tally: Counter = Counter()
    text = path.read_text(newline="")
    if not text.strip():
        return tally
    header, *rows = csv.reader(io.StringIO(text))
    for column in ADDED_COLUMNS:
        if column not in header:
            header.append(column)
    at = {column: index for index, column in enumerate(header)}
    for row in rows:
        row.extend([""] * (len(header) - len(row)))
        period, t0 = _number(row[at["period_days"]]), _number(row[at["t0"]])
        values = twin_features(period, t0, cone, tois)
        checked = values["n_twin_tois"] is not None
        values.update(dict.fromkeys(DATE_COLUMNS))
        if checked:
            values.update(twin_table_date=table_date, twin_as_of=as_of)
        for column, value in values.items():
            row[at[column]] = "" if value is None else str(value)
        tally["matched" if values["n_twin_tois"] else "no match" if checked else "blank"] += 1
    out = io.StringIO()
    csv.writer(out, lineterminator="\r\n" if "\r\n" in text else "\n").writerows([header, *rows])
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(out.getvalue(), newline="")
    os.replace(tmp, path)
    return tally


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--toi-table", type=Path, required=True, help="Saved TOI table (CSV)")
    parser.add_argument("--table-date", type=date.fromisoformat, help="If not in the file name")
    parser.add_argument("--as-of", type=date.fromisoformat, help="Ignore TOIs created later")
    parser.add_argument("--cones", type=Path, default=Path("data/neighbours"))
    args = parser.parse_args(argv)

    table_date = args.table_date or table_date_of(args.toi_table)
    if table_date is None:
        parser.error(f"no date in the name of {args.toi_table}: give --table-date")
    if args.as_of and args.as_of > table_date:
        parser.error(f"--as-of {args.as_of} is after the table's date, {table_date}")
    as_of = args.as_of or table_date
    tois = load_toi_table(args.toi_table, args.as_of)

    tally: Counter = Counter()
    no_cone = set()
    for directory in args.directories:
        if hint := not_unpacked(directory):
            parser.error(hint)
        if not directory.is_dir():
            parser.error(f"{directory} is not a directory")
        for path in sorted(directory.glob("*.csv")):
            star = star_of(path)
            if star is None or star[0] != "TIC":
                continue
            name = f"TIC{star[1]}"
            cone = read_cone(args.cones / f"{name}-tic.csv")
            rows = fill_csv(path, cone, tois, table_date, as_of)
            if cone is None and rows:
                no_cone.add(name)
            tally += rows
    print(f"{len(tois)} TOIs with a period, table of {table_date}, as of {as_of}")
    print(", ".join(f"{tally[key]} rows {key}" for key in ("matched", "no match", "blank")))
    if no_cone:
        print(f"{len(no_cone)} stars have no saved cone: {', '.join(sorted(no_cone))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
