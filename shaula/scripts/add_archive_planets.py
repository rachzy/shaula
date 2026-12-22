#!/usr/bin/env python3
"""Label unmatched TESS rows that recover a published planet missing from the TOI table.

The TOI table does not disposition every published planet (TOI-178 b, HIP 29442 c
and d, K2-138 c), so a row that recovers one is labelled ``FALSE-POSITIVE`` with
``fp_source`` ``unmatched``. This script checks those rows against the NASA
Exoplanet Archive's confirmed planets (``pscomppars``, by TIC id). A row is
relabelled when an archive planet of its star has a period within 1% of the
row's (a direct match, no aliases) and the row's ``t0`` falls on one of that
planet's transits (``epoch_check`` ``pass``, the same rule as
``label_candidate_rows``):

- ``CONFIRMED`` when no other row of the CSV already recovered the planet (a
  ``CONFIRMED`` row within 1% of its period); among several passing rows the one
  closest in time wins;
- ``UNKNOWN`` otherwise.

A relabelled row gets ``matched_target`` = the archive ``pl_name``,
``matched_period_ratio`` ``direct``, an empty ``fp_source``, the epoch columns,
``candidate_label_original`` (the label before, unless already set) and
``relabel_reason`` ``archive_planet``. Rows that fail the epoch check and every
other row are kept byte-for-byte; a second run changes nothing. Inverted CSVs
are skipped.

The archive table is cached in ``data/toi/archive_planets.csv`` (``--fetch``
refreshes it: one TAP query of ``pscomppars`` for planets with a TIC id).

Usage (from the repo root)::

    python -m shaula.scripts.add_archive_planets data/extracted/tess-* [--fetch]
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pandas as pd

from ..utils.compare_extracted_confirmed import epoch_check
from ..utils.label_candidates import CANDIDATE_LABEL_CONFIRMED, epoch_check_value

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = REPO_ROOT / "data" / "toi" / "archive_planets.csv"
TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
ARCHIVE_QUERY = (
    "select pl_name, hostname, tic_id, pl_orbper, pl_tranmid, pl_trandur "
    "from pscomppars where tic_id is not null"
)
PERIOD_TOLERANCE = 0.01
REASON = "archive_planet"
LABEL_FALSE_POSITIVE = "FALSE-POSITIVE"
LABEL_UNKNOWN = "UNKNOWN"
FP_SOURCE_UNMATCHED = "unmatched"
ADDED_COLUMNS = (
    "matched_target",
    "matched_period_ratio",
    "fp_source",
    "epoch_residual_hours",
    "epoch_check",
    "candidate_label_original",
    "relabel_reason",
)


def fetch_archive(path: Path) -> pd.DataFrame:
    """Query ``pscomppars`` for planets with a TIC id and cache the result."""
    import requests

    response = requests.post(
        TAP_URL, data={"query": ARCHIVE_QUERY, "format": "csv"}, timeout=120
    )
    response.raise_for_status()
    table = pd.read_csv(io.StringIO(response.text))
    if "pl_name" not in table.columns:
        raise RuntimeError(f"Unexpected archive answer: {response.text[:200]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def planets_by_tic(table: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Archive planets grouped by integer TIC id."""
    tic = table["tic_id"].astype(str).str.extract(r"(\d+)")[0]
    table = table.assign(_tic=pd.to_numeric(tic, errors="coerce")).dropna(subset=["_tic"])
    return {int(key): group for key, group in table.groupby("_tic")}


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _star_tic(path: Path) -> int | None:
    star = path.name.split("_")[0]
    digits = star[3:] if star.startswith("TIC") else ""
    return int(digits) if digits.isdigit() else None


def relabel_csv(path: Path, planets: pd.DataFrame | None) -> list[dict]:
    """Relabel one CSV in place; return one record per changed row."""
    if planets is None or planets.empty:
        return []
    text = path.read_text(newline="")
    if not text.strip():
        return []
    rows = list(csv.reader(io.StringIO(text)))
    header = rows[0]
    needed = ("candidate_label", "period_days", "t0")
    if not all(column in header for column in needed) or len(rows) < 2:
        return []
    added = [column for column in ADDED_COLUMNS if column not in header]
    at = {column: header.index(column) for column in header}
    data = rows[1:]

    def cell(row, column) -> str:
        index = at.get(column)
        return row[index] if index is not None and index < len(row) else ""

    periods = [_number(cell(row, "period_days")) for row in data]
    changes: list[tuple[int, str, str, float]] = []
    claimed: set[int] = set()
    for _, planet in planets.iterrows():
        period = _number(planet.get("pl_orbper"))
        if not (math.isfinite(period) and period > 0):
            continue
        near = [
            i
            for i, p in enumerate(periods)
            if math.isfinite(p) and abs(p / period - 1.0) < PERIOD_TOLERANCE
        ]
        recovered = any(
            cell(data[i], "candidate_label") == CANDIDATE_LABEL_CONFIRMED for i in near
        )
        passing = []
        for i in near:
            row = data[i]
            if i in claimed or cell(row, "fp_source") != FP_SOURCE_UNMATCHED:
                continue
            if cell(row, "candidate_label") == CANDIDATE_LABEL_CONFIRMED:
                continue
            residual, consistent = epoch_check(
                _number(cell(row, "t0")),
                _number(cell(row, "duration_days")),
                _number(planet.get("pl_tranmid")),
                period,
                _number(planet.get("pl_trandur")) / 24.0,
                Fraction(1),
                "TESS",
            )
            if consistent:
                passing.append((abs(residual), i, residual))
        for rank, (_, i, residual) in enumerate(sorted(passing)):
            label = (
                CANDIDATE_LABEL_CONFIRMED if rank == 0 and not recovered else LABEL_UNKNOWN
            )
            changes.append((i, label, str(planet["pl_name"]), residual))
            claimed.add(i)
    if not changes:
        return []

    if added:
        header.extend(added)
        at = {column: header.index(column) for column in header}
    for row in data:
        row.extend([""] * (len(header) - len(row)))
    records = []
    for i, label, name, residual in changes:
        row = data[i]
        old = row[at["candidate_label"]]
        if not row[at["candidate_label_original"]]:
            row[at["candidate_label_original"]] = old
        row[at["candidate_label"]] = label
        row[at["matched_target"]] = name
        row[at["matched_period_ratio"]] = "direct"
        row[at["fp_source"]] = ""
        row[at["epoch_residual_hours"]] = repr(residual)
        row[at["epoch_check"]] = epoch_check_value(True)
        row[at["relabel_reason"]] = REASON
        records.append(
            {
                "file": str(path),
                "row": i,
                "period_days": periods[i],
                "candidate_label_original": old,
                "candidate_label": label,
                "matched_target": name,
                "epoch_residual_hours": residual,
            }
        )
    newline = "\r\n" if "\r\n" in text else "\n"
    out = io.StringIO()
    csv.writer(out, lineterminator=newline).writerows(rows)
    path.write_text(out.getvalue(), newline="")
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument(
        "--fetch", action="store_true", help="Refresh the archive table from the TAP service"
    )
    parser.add_argument("--changes", type=Path, help="Write the changed rows to this CSV")
    args = parser.parse_args(argv)
    table = fetch_archive(args.archive) if args.fetch else pd.read_csv(args.archive)
    by_tic = planets_by_tic(table)
    records: list[dict] = []
    files = 0
    for directory in args.directories:
        for path in sorted(directory.glob("TIC*.csv")):
            if "_inverted_" in path.name:
                continue
            tic = _star_tic(path)
            files += 1
            records += relabel_csv(path, by_tic.get(tic) if tic is not None else None)
    tally = Counter(r["candidate_label"] for r in records)
    print(f"Checked {files} CSVs; relabelled {len(records)} rows: {dict(tally)}")
    for r in records:
        print(
            f"  {r['file']}: P {r['period_days']:.4f} -> {r['candidate_label']}"
            f" ({r['matched_target']})"
        )
    if args.changes and records:
        pd.DataFrame(records).to_csv(args.changes, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
