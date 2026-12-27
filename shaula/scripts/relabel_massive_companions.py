"""Apply the reviewed companion mass cut to unpacked TESS training rows.

Run python -m shaula.scripts.relabel_massive_companions after unpacking or
re-extracting training data. A published mass above 13 Jupiter masses is a
negative for planet detection. Keep that evidence separate from TOI FP flags.
"""

from __future__ import annotations

import csv
import io
import math
import re
import sys
from collections.abc import Iterator
from pathlib import Path

from ..data_store import EXTRACTED_DIR, REPO_ROOT, not_unpacked
from ..holdout import HoldoutStarError, holdout_stars
from ..utils.label_candidates import (
    CANDIDATE_LABEL_CONFIRMED,
    CANDIDATE_LABEL_FALSE_POSITIVE,
    CANDIDATE_LABEL_UNKNOWN,
)

DECISIONS = REPO_ROOT / "data/targets/massive_companions_20261226.csv"
MASS_CUT_MJUP = 13.0
SOURCE = "literature:mass"
REASON = "companion_mass"
# The P/5 detection disagrees with the revised 4.808264 d orbit (arXiv:2606.29666).
REVIEWED_ALIAS = ("TIC156514476", "TOI-6884.01")
ALIAS_REASON = "companion_mass_alias"


def load_decisions(path: Path = DECISIONS) -> set[tuple[str, str]]:
    decisions = set()
    with path.open(newline="") as f:
        for entry in csv.DictReader(f):
            mass = float(entry["mass_mjup"])
            if not math.isfinite(mass) or mass <= MASS_CUT_MJUP or not entry["source"]:
                raise ValueError("Expected a published mass above 13 Jupiter masses")
            star, target = entry["star"], entry["toi"]
            if not re.fullmatch(r"TIC[1-9]\d*", star) or not re.fullmatch(r"TOI-\d+\.\d+", target):
                raise ValueError("Expected a canonical TIC and TOI")
            decisions.add((star, target))
    return decisions


def _training_paths(root: Path, star: str) -> Iterator[Path]:
    """Only real TESS searches, excluding inverted files."""
    return root.glob(f"tess-*/{star}_[0-9]*.csv")


def apply_decisions(root: Path, decisions: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Mark direct matches negative and the separately reviewed P/5 alias unknown."""
    stars = {star for star, _ in decisions}
    if stars & holdout_stars():
        raise HoldoutStarError("Mass decisions include a held-out star or alias")
    changed = set()
    for star in sorted(stars):
        for path in _training_paths(root, star):
            text = path.read_text(newline="")
            if not text.strip():
                continue
            reader = csv.DictReader(io.StringIO(text))
            rows = list(reader)
            dirty = False
            for row in rows:
                key = (star, row.get("matched_target"))
                if (
                    key not in decisions
                    or row.get("candidate_label") != CANDIDATE_LABEL_CONFIRMED
                    or row.get("epoch_check") != "pass"
                    or row.get("fp_source")
                ):
                    continue
                if key == REVIEWED_ALIAS:
                    if row.get("matched_period_ratio") != "P/5" or not math.isclose(
                        float(row.get("period_days") or "nan"), 2.885189, abs_tol=0.0000005
                    ):
                        continue
                    row["candidate_label"] = CANDIDATE_LABEL_UNKNOWN
                    row["relabel_reason"] = ALIAS_REASON
                elif row.get("matched_period_ratio") == "direct":
                    row["candidate_label"] = CANDIDATE_LABEL_FALSE_POSITIVE
                    row["fp_source"] = SOURCE
                    row["relabel_reason"] = REASON
                else:
                    continue
                row["candidate_label_original"] = (
                    row.get("candidate_label_original") or CANDIDATE_LABEL_CONFIRMED
                )
                changed.add(key)
                dirty = True
            if dirty:
                columns = list(reader.fieldnames)
                for column in ("candidate_label_original", "relabel_reason"):
                    if column not in columns:
                        columns.append(column)
                buf = io.StringIO(newline="")
                newline = "\r\n" if "\r\n" in text else "\n"
                writer = csv.DictWriter(buf, fieldnames=columns, lineterminator=newline)
                writer.writeheader()
                writer.writerows(rows)
                path.write_text(buf.getvalue(), newline="")
    return changed


def _reviewed_rows(
    root: Path, decisions: set[tuple[str, str]]
) -> Iterator[tuple[tuple[str, str], dict[str, str]]]:
    for star in sorted({star for star, _ in decisions}):
        for path in _training_paths(root, star):
            with path.open(newline="") as f:
                for row in csv.DictReader(f):
                    key = (star, row.get("matched_target", ""))
                    if key in decisions:
                        yield key, row


def main(root: Path = EXTRACTED_DIR, table: Path = DECISIONS) -> int:
    if hint := not_unpacked(root):
        raise SystemExit(hint)
    decisions = load_decisions(table) | {REVIEWED_ALIAS}
    updated = apply_decisions(root, decisions)
    print(f"Updated {len(updated)} reviewed companions.")

    # Check the final files, including earlier runs and any additional matched rows.
    missing = decisions.copy()
    confirmed = set()
    for key, row in _reviewed_rows(root, decisions):
        label = row.get("candidate_label")
        reason = row.get("relabel_reason")
        if label == CANDIDATE_LABEL_CONFIRMED:
            confirmed.add(key)
        elif key == REVIEWED_ALIAS:
            if label == CANDIDATE_LABEL_UNKNOWN and reason == ALIAS_REASON:
                missing.discard(key)
        elif (
            label == CANDIDATE_LABEL_FALSE_POSITIVE
            and reason == REASON
            and row.get("fp_source") == SOURCE
        ):
            missing.discard(key)

    for star, target in sorted(missing):
        print(f"No relabelled row for {star} {target}", file=sys.stderr)
    for star, target in sorted(confirmed):
        print(f"Still CONFIRMED: {star} {target}", file=sys.stderr)
    return int(bool(confirmed))


if __name__ == "__main__":
    raise SystemExit(main())
