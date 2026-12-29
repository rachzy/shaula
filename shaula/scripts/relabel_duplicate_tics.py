#!/usr/bin/env python3
"""Apply the labels decided for TOIs of stars with two TIC IDs.

``data/targets/duplicate_tic_20261225/decisions.csv`` has one line per row:
its star, TOI and period, the label it had, the label decided, and the TOI and
TIC ID of the same star's other entry (``utils/duplicate_tics``). A row is
changed only when it still has the expected label and ``fp_source``; anything
else is left alone and reported (exit code 1).

A changed row gets ``candidate_label``, ``matched_target``, an empty
``fp_source``, ``candidate_label_original`` (the label before, unless already
set) and ``relabel_reason`` ``duplicate_tic``. A ``DROPPED`` row is removed, and
saved whole with its header in ``dropped/<batch>__<file>`` beside the
decisions. Every other cell is kept byte-for-byte, inverted files are skipped,
and a second run changes nothing. ``shaula-data pack`` refuses rows that
contradict a decision, so run this after extracting one of these stars again.

Usage (from the repo root)::

    python -m shaula.scripts.relabel_duplicate_tics data/extracted/tess-*
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from fractions import Fraction
from pathlib import Path

from ..data_store import not_unpacked
from ..utils.compare_extracted_confirmed import epoch_check
from ..utils.duplicate_tics import (
    DECISIONS_PATH,
    DROPPED,
    REASON,
    is_decided_row,
    load_decisions,
)
from ..utils.label_candidates import epoch_check_value

RECORD_COLUMNS = ("candidate_label_original", "relabel_reason")


def _archive_epoch(decision: dict, row: list[str], at: dict[str, int]) -> tuple | None:
    """Residual (hours) and verdict against the decision's own ephemeris, if it has one."""
    if "archive_t0_bjd" not in decision:
        return None
    return epoch_check(
        float(row[at["t0"]]),
        float(row[at["duration_days"]]),
        float(decision["archive_t0_bjd"]),
        float(decision["period_days"]),
        float(decision["archive_duration_hours"]) / 24.0,
        Fraction(1),
        "TESS",
    )


def relabel_csv(
    path: Path, decisions: list[dict], dropped_dir: Path, reason: str = REASON
) -> list[str]:
    """Apply one star's decisions to one CSV; return a line per row concerned.

    A decision with an ``archive_t0_bjd`` (``utils/archive_decisions``) also needs
    the row to pass the epoch check against that ephemeris, and records it.
    """
    text = path.read_text(newline="")
    if not text.strip():
        return []
    header, *rows = csv.reader(io.StringIO(text))
    if "matched_target" not in header:
        return []
    added = RECORD_COLUMNS
    if any("archive_t0_bjd" in d for d in decisions):
        added = ("epoch_residual_hours", "epoch_check", *RECORD_COLUMNS)
    columns = [*header, *(c for c in added if c not in header)]
    at = {column: index for index, column in enumerate(columns)}
    newline = "\r\n" if "\r\n" in text else "\n"
    kept, dropped, log = [], [], []
    for row in rows:
        full = row + [""] * (len(columns) - len(row))
        kept.append(full)
        target, period = full[at["matched_target"]], float(full[at["period_days"]])
        decision = next((d for d in decisions if is_decided_row(d, target, period)), None)
        if decision is None:
            continue
        old, new = decision["old_label"], decision["new_label"]
        label, source = full[at["candidate_label"]], full[at["fp_source"]]
        name = f"{path.parent.name}/{path.name} {target} {period:.4f} d"
        if label == new and (new == old or full[at["relabel_reason"]] == reason):
            log.append(f"as decided: {name} {label}")
        elif (label, source) != (old, decision["old_fp_source"]):
            log.append(f"LEFT ALONE: {name} is {label} {source}, expected {old}")
        elif (epoch := _archive_epoch(decision, full, at)) and not epoch[1]:
            log.append(f"LEFT ALONE: {name} is {epoch[0]:.2f} h off the archive epoch")
        elif new == DROPPED:
            log.append(f"dropped: {name} {label}")
            dropped.append(kept.pop()[: len(header)])
        else:
            log.append(f"changed: {name} {label} -> {new} ({decision['matched_target']})")
            full[at["candidate_label"]] = new
            full[at["matched_target"]] = decision["matched_target"]
            full[at["fp_source"]] = ""
            if epoch:
                full[at["epoch_residual_hours"]] = repr(epoch[0])
                full[at["epoch_check"]] = epoch_check_value(epoch[1])
            full[at["candidate_label_original"]] = full[at["candidate_label_original"]] or old
            full[at["relabel_reason"]] = reason

    def write(to: Path, lines: list[list[str]]) -> None:
        out = io.StringIO()
        csv.writer(out, lineterminator=newline).writerows(lines)
        to.write_text(out.getvalue(), newline="")

    if dropped:
        dropped_dir.mkdir(parents=True, exist_ok=True)
        write(dropped_dir / f"{path.parent.name}__{path.name}", [header, *dropped])
    if any(line.startswith("changed") for line in log):
        write(path, [columns, *kept])
    elif dropped:
        write(path, [header, *(row[: len(header)] for row in kept)])
    return log


def run(argv: list[str] | None, description: str, default_list: Path, reason: str) -> int:
    """Apply a decision list to the given folders; 1 when a row did not fit."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--decisions", type=Path, default=default_list)
    args = parser.parse_args(argv)
    decisions = load_decisions(args.decisions)
    log = []
    for directory in args.directories:
        if hint := not_unpacked(directory):
            parser.error(hint)
        for star, decided in decisions.items():
            for path in sorted(directory.glob(f"{star}_[0-9]*.csv")):
                log += relabel_csv(path, decided, args.decisions.parent / "dropped", reason)
    print("\n".join(sorted(log)))
    return 1 if any(line.startswith("LEFT ALONE") for line in log) else 0


def main(argv: list[str] | None = None) -> int:
    return run(argv, __doc__.splitlines()[0], DECISIONS_PATH, REASON)


if __name__ == "__main__":
    sys.exit(main())
