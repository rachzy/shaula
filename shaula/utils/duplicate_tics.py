"""Labels decided by hand for stars that have two TIC IDs.

The TIC lists some stars twice, and each ID can have its own TOI for the same
signal. One of the two is then usually retired as a false alarm only because it
is a duplicate, so its row is labelled ``FALSE-POSITIVE`` for a signal that is
an open candidate or a planet under the other ID.

``DECISIONS_PATH`` lists what was decided for each such row, by star, TOI and
period (the TOI's own, or the row's when the row sits off it).
``scripts/relabel_duplicate_tics`` applies it, and ``data_store.pack`` refuses
a training store that contradicts it, so an older copy, a new extraction or
another relabelling script cannot undo a decision unnoticed.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd

DECISIONS_PATH = (
    Path(__file__).resolve().parents[2] / "data/targets/duplicate_tic_20261225/decisions.csv"
)
DROPPED = "DROPPED"  # ``new_label`` of a row that leaves the data
REASON = "duplicate_tic"  # ``relabel_reason`` of a changed row
PERIOD_TOLERANCE = 0.002  # row against the decision's period, as in ``utils.twins``


def load_decisions(path: Path | None = None) -> dict[str, list[dict]]:
    """Decisions by star (``TIC376981340``); none when the file is missing."""
    path = path or DECISIONS_PATH
    decisions = defaultdict(list)
    if path.is_file():
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                decisions[row["star"]].append(row)
    return dict(decisions)


def is_decided_row(decision: dict, target: str, period_days: float) -> bool:
    """Is this row the signal the decision is about, before or after applying it?"""
    return (
        target in (decision["toi"], decision["matched_target"])
        and abs(period_days / float(decision["period_days"]) - 1) <= PERIOD_TOLERANCE
    )


def undone_decisions(star: str, rows: pd.DataFrame, decisions: dict[str, list[dict]]) -> list[str]:
    """What in one star's rows contradicts a decision; empty when nothing does.

    A dropped signal must not be matched at any period: with its row gone, a
    script that looks for an unrecovered planet can give it to another row.
    """
    problems = []
    if star not in decisions or "matched_target" not in rows.columns:
        return problems
    for decision in decisions[star]:
        for row in rows.itertuples(index=False):
            dropped = decision["new_label"] == DROPPED
            if dropped:
                undone = row.matched_target in (decision["toi"], decision["matched_target"])
            else:
                undone = (
                    is_decided_row(decision, row.matched_target, row.period_days)
                    and row.candidate_label != decision["new_label"]
                )
            if undone:
                problems.append(
                    f"{star} {row.period_days:.4f} d is {row.candidate_label}"
                    f" {row.matched_target}, decided {decision['new_label']}"
                )
    return problems
