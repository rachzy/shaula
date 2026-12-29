#!/usr/bin/env python3
"""Check that each labelled row's epoch lines up with the signal it matched.

``label_candidate_rows`` now pairs a row with a catalogue signal on period and
then checks transit times (``match_candidate_rows``); CSVs written before
2026-12-18 were labelled on period alone. This script brings them in line
without re-pairing anything: for every row with a ``matched_target`` it looks
the signal up in the star's reference table (``data/toi/TIC<id>-toi.csv``,
``data/koi/KIC<id>-koi.csv``), takes the ratio from ``matched_period_ratio``,
and writes

- ``epoch_residual_hours``: hours from the row's ``t0`` to the nearest time
  both ephemerides transit (signed; empty when either epoch is missing);
- ``epoch_check``: ``pass`` within max(reference T14, 1 h), ``fail`` beyond,
  empty when it cannot be measured.

A ``CONFIRMED`` row that fails becomes ``UNKNOWN`` (``epoch_checked_label``),
as does one at a ratio other than 1, 2, 3, 1/2 or 1/3 that cannot be checked.
Its ``matched_target`` and ``matched_period_ratio`` stay, so the old label can
be read back. No other label changes. The two columns are appended (or
rewritten in place) and every other cell is kept byte-for-byte, so running it
twice gives the same file.

Usage (from the repo root)::

    python -m shaula.scripts.add_epoch_check data/extracted data/extracted/tess-*
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from ..utils.archive_decisions import REASON as ARCHIVE_DECISION_REASON
from ..utils.compare_extracted_confirmed import (
    _reference_mission,
    epoch_check,
    parse_ratio_label,
)
from ..utils.duplicate_tics import REASON as DUPLICATE_TIC_REASON
from ..utils.label_candidates import (
    CANDIDATE_LABEL_CONFIRMED,
    epoch_check_value,
    epoch_checked_label,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EPOCH_COLUMNS = ("epoch_residual_hours", "epoch_check")
ARCHIVE_REASON = "archive_planet"  # add_archive_planets.REASON
# Rows labelled from elsewhere than the star's reference table: left alone.
KEPT_REASONS = (ARCHIVE_REASON, DUPLICATE_TIC_REASON, ARCHIVE_DECISION_REASON)
# Star-name prefix of a CSV -> (reference folder, mission of the row epochs).
REFERENCE_SOURCES = {
    "TIC": ("toi", "TESS"),
    "KIC": ("koi", "Kepler"),
}


def reference_for(path: Path, data_root: Path) -> tuple[pd.DataFrame | None, str | None]:
    """The star's reference table and the mission its rows' epochs are in."""
    star = path.name.split("_")[0]
    for prefix, (folder, mission) in REFERENCE_SOURCES.items():
        if star.startswith(prefix):
            reference = data_root / folder / f"{star}-{folder}.csv"
            if reference.is_file():
                return pd.read_csv(reference), mission
            return None, mission
    return None, None


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def check_csv(path: Path, data_root: Path) -> Counter:
    """Write the epoch columns into one CSV; return a tally of what happened."""
    tally: Counter = Counter()
    text = path.read_text(newline="")
    if not text.strip():
        return tally
    rows = list(csv.reader(io.StringIO(text)))
    header = rows[0]
    needed = ("matched_target", "matched_period_ratio", "candidate_label", "t0")
    if not all(column in header for column in needed):
        return tally
    for column in EPOCH_COLUMNS:
        if column not in header:
            header.append(column)
            for row in rows[1:]:
                row.append("")
    at = {column: header.index(column) for column in (*needed, *EPOCH_COLUMNS)}
    duration_at = header.index("duration_days") if "duration_days" in header else None

    reference, mission = reference_for(path, data_root)
    signals = (
        {str(ref["target"]): ref for _, ref in reference.iterrows()}
        if reference is not None and "target" in reference.columns
        else {}
    )
    reason_at = header.index("relabel_reason") if "relabel_reason" in header else None
    for row in rows[1:]:
        if reason_at is not None and reason_at < len(row) and row[reason_at] in KEPT_REASONS:
            # Matched to an archive planet (add_archive_planets) or decided by
            # hand (relabel_duplicate_tics, relabel_archive_decisions), not from
            # the reference table: its epoch columns were written there.
            tally[row[reason_at]] += 1
            continue
        row[at["epoch_residual_hours"]] = ""
        row[at["epoch_check"]] = ""
        target = row[at["matched_target"]]
        if not target:
            continue
        signal = signals.get(target)
        ratio = parse_ratio_label(row[at["matched_period_ratio"]])
        if signal is None or ratio is None:
            tally["no_reference"] += 1
            continue
        residual, consistent = epoch_check(
            _number(row[at["t0"]]),
            _number(row[duration_at]) if duration_at is not None else math.nan,
            _number(signal.get("t0")),
            _number(signal.get("period_days")),
            _number(signal.get("duration_days")),
            ratio,
            mission or _reference_mission(signal),
        )
        row[at["epoch_residual_hours"]] = repr(residual) if math.isfinite(residual) else ""
        row[at["epoch_check"]] = epoch_check_value(consistent)
        old = row[at["candidate_label"]]
        new = epoch_checked_label(old, consistent, ratio)
        row[at["candidate_label"]] = new
        tally[f"{old}->{new}:{row[at['epoch_check']] or 'n/a'}"] += 1
        if old == CANDIDATE_LABEL_CONFIRMED and new != old:
            tally["demoted"] += 1

    newline = "\r\n" if "\r\n" in text else "\n"
    out = io.StringIO()
    csv.writer(out, lineterminator=newline).writerows(rows)
    path.write_text(out.getvalue(), newline="")
    return tally


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data",
        help="Folder holding toi/ and koi/ reference tables",
    )
    args = parser.parse_args(argv)
    total: Counter = Counter()
    files = 0
    for directory in args.directories:
        for path in sorted(directory.glob("*.csv")):
            if not path.name.startswith(tuple(REFERENCE_SOURCES)):
                continue
            total += check_csv(path, args.data_root)
            files += 1
    print(f"Checked {files} CSVs")
    for key, count in sorted(total.items()):
        print(f"  {key}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
