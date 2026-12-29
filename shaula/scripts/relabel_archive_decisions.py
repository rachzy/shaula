#!/usr/bin/env python3
"""Apply the labels decided for rows on planets the TOI table has wrong.

``data/targets/archive_planet_labels_20261229.csv`` has one line per row: its
star, TOI and period, the label it had, the label decided, and the archive
planet with its epoch and duration (``utils/archive_decisions``). A row is
changed only when it still has the expected label and ``fp_source`` and its
``t0`` passes the epoch check against that archive ephemeris; anything else is
left alone and reported (exit code 1).

A changed row gets ``candidate_label``, an empty ``fp_source``,
``candidate_label_original`` and ``relabel_reason`` ``archive_decision``.
``epoch_residual_hours`` and ``epoch_check`` are rewritten against the archive
ephemeris in the list, not the TOI's. ``matched_target`` stays the TOI. Every
other cell is kept, inverted files are skipped, and a second run changes
nothing. ``shaula-data pack`` refuses rows that contradict a decision, so run
this after extracting one of these stars again.

Usage (from the repo root)::

    python -m shaula.scripts.relabel_archive_decisions data/extracted/tess-*
"""

from __future__ import annotations

import sys

from ..utils.archive_decisions import DECISIONS_PATH, REASON
from .relabel_duplicate_tics import run


def main(argv: list[str] | None = None) -> int:
    return run(argv, __doc__.splitlines()[0], DECISIONS_PATH, REASON)


if __name__ == "__main__":
    sys.exit(main())
