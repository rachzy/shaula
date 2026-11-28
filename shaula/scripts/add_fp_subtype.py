#!/usr/bin/env python3
"""Tag rows that match a TOI false positive with its subtype (withheld column).

``fp_subtype`` says what kind of false positive the matched TOI is, from the
TFOPWG notes in the ExoFOP TOI table ``Comments``: ``EB`` (eclipsing binary
on the target), ``NEB`` (a nearby star's eclipse, including a signal located
on another star), ``BEB`` (blended background EB), ``other`` (giant, stellar
variability, duplicate) or empty when the comment gives no reason.
``fp_subtype_strength`` is ``strong`` for an explicit TFOP verdict and
``weak`` for vetting hints only. The table is ``data/toi/tess_fp_subtypes.csv``
(classified 2026-11-14 from the ExoFOP download of that day).

These columns describe the label, so a classifier must not train on them;
they say which kind of false positive fools it. Every row whose
``matched_target`` is in the table gets them, at any period ratio; other rows
get empty cells. The two columns are appended (or rewritten in place), and
every other cell is kept byte-for-byte.

Usage (from the repo root)::

    python -m shaula.scripts.add_fp_subtype data/extracted/tess-train-20261110
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLE = REPO_ROOT / "data" / "toi" / "tess_fp_subtypes.csv"
SUBTYPE_COLUMNS = ("fp_subtype", "fp_subtype_strength")


def load_subtypes(path: Path) -> dict[str, tuple[str, str]]:
    """``{"TOI-1969.01": ("NEB", "strong"), ...}``."""
    with path.open(newline="") as handle:
        return {
            row["toi"]: (row["fp_subtype"], row["fp_subtype_strength"])
            for row in csv.DictReader(handle)
        }


def tag_csv(path: Path, subtypes: dict[str, tuple[str, str]]) -> int:
    """Write the subtype columns into one CSV; return how many rows matched."""
    text = path.read_text(newline="")
    if not text.strip():
        return 0
    rows = list(csv.reader(io.StringIO(text)))
    header = rows[0]
    if "matched_target" not in header:
        return 0
    target = header.index("matched_target")
    for column in SUBTYPE_COLUMNS:
        if column not in header:
            header.append(column)
            for row in rows[1:]:
                row.append("")
    positions = [header.index(column) for column in SUBTYPE_COLUMNS]
    matched = 0
    for row in rows[1:]:
        values = subtypes.get(row[target], ("", ""))
        matched += row[target] in subtypes
        for position, value in zip(positions, values):
            row[position] = value
    newline = "\r\n" if "\r\n" in text else "\n"
    out = io.StringIO()
    csv.writer(out, lineterminator=newline).writerows(rows)
    path.write_text(out.getvalue(), newline="")
    return matched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    args = parser.parse_args(argv)
    subtypes = load_subtypes(args.table)
    files = matched = 0
    for path in sorted(args.directory.glob("*.csv")):
        if not path.name.startswith(("TIC", "KIC", "EPIC")):
            continue
        matched += tag_csv(path, subtypes)
        files += 1
    print(f"Tagged {matched} rows in {files} CSVs from {args.table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
