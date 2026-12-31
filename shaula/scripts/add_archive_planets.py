#!/usr/bin/env python3
"""Recognise published planets that the TOI table misses or has out of date.

A TESS row is labelled from its star's TOIs. That table does not list every
published planet (TOI-178 b, HIP 29442 c and d), an old TOI ephemeris drifts by
hours until a real planet fails the epoch check (TOI-1696 b), and a disposition
can lag the literature (TOI-201 d). This script checks the rows that are not
``CONFIRMED`` against the NASA Exoplanet Archive's confirmed planets, by TIC id.

The ephemerides come from the archive's ``ps`` table, one line per planet and
paper, so a period and its transit time always belong together; ``pscomppars``
may take them from two papers. For a planet whose period is within 1% of the
row's (a direct match, no aliases), each paper's ephemeris is carried to the
row's ``t0``:

- it can agree only when both errors are published and three times the carried
  error, 3 sqrt(sigma_T0^2 + (n sigma_P)^2), fits in the tolerance. That is the
  epoch check's (T14, at least 1 h), but never more than P/8, so that a chance
  agreement stays unlikely at the shortest periods. A less certain one can only
  disagree, when the row is off by more than the tolerance and that error together;
- it does agree when the row's transits fall within the tolerance both at ``t0``
  and one TESS sector later, so a period that is only close does not pass.

At least one paper must agree and none may disagree. The row then becomes

- ``CONFIRMED`` when no other row of the CSV already has the planet; among
  several passing rows the one closest in time wins;
- ``UNKNOWN`` when another row has it and the row was ``FALSE-POSITIVE`` only
  for lack of a match (``fp_source`` ``unmatched``). Other rows keep their label.

Nothing is relabelled when the sources conflict. A row on the planet's transits
is listed under "For review" instead when the archive flags the planet as
controversial, the TESS team calls the TOI a false positive or false alarm (in
the star's reference table or in the current list), a published mass or upper
limit is above 13 Jupiter masses, or the papers disagree. Rows no paper can
settle are listed as well, and so are ``CONFIRMED`` rows that no paper agrees
with; these are never demoted. ``--review`` writes the list to a file.

Labels decided by hand stay in force: rows covered by
``relabel_duplicate_tics``, ``relabel_archive_decisions`` or
``relabel_massive_companions`` are left to those scripts, before or after they
have run. Held-out stars and inverted CSVs are skipped.

A relabelled row gets ``relabel_reason`` ``archive_planet``,
``candidate_label_original`` (the label before, unless already set), an empty
``fp_source`` and the epoch columns against the most precise paper. A direct
TOI match stays in ``matched_target``; any other row gets the archive's
``pl_name`` and ``matched_period_ratio`` ``direct``. Other rows are kept
byte-for-byte, and a second run changes nothing.

``--fetch`` refreshes the two cached tables: ``data/toi/archive_planets.csv``
and, beside it, ``archive_host_false_tois.csv`` (the TOIs of those stars that
the TESS team calls ``FP`` or ``FA``).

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
from collections.abc import Collection
from fractions import Fraction
from pathlib import Path

import pandas as pd

from ..data_store import not_unpacked
from ..holdout import holdout_stars
from ..utils import archive_decisions, duplicate_tics
from ..utils.compare_extracted_confirmed import (
    EPOCH_MATCH_MIN_TOLERANCE_HOURS,
    epoch_check,
)
from ..utils.ephemeris import mission_time
from ..utils.label_candidates import (
    CANDIDATE_LABEL_CONFIRMED as CONFIRMED,
)
from ..utils.label_candidates import (
    CANDIDATE_LABEL_UNKNOWN,
    FP_SOURCE_UNMATCHED,
    epoch_check_value,
)
from . import relabel_massive_companions as massive

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = REPO_ROOT / "data" / "toi" / "archive_planets.csv"
FALSE_TOIS_NAME = "archive_host_false_tois.csv"
TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
ARCHIVE_COLUMNS = (
    "pl_name",
    "hostname",
    "tic_id",
    "default_flag",
    "pl_controv_flag",
    "pl_orbper",
    "pl_orbpererr1",
    "pl_orbpererr2",
    "pl_tranmid",
    "pl_tranmiderr1",
    "pl_tranmiderr2",
    "pl_trandur",
    "pl_bmassj",
    "pl_bmassjlim",
    "pl_refname",
)
# Other soltypes repeat the TOI and KOI tables or a paper's candidate.
ARCHIVE_QUERY = (
    f"select {', '.join(ARCHIVE_COLUMNS)}, pl_orbperlim, pl_tranmidlim from ps "
    "where tic_id is not null and soltype = 'Published Confirmed'"
)
FALSE_TOIS_QUERY = (
    "select tid, toidisplay, tfopwg_disp, pl_orbper from toi where tfopwg_disp in ('FP', 'FA')"
)
PERIOD_TOLERANCE = 0.01
EPHEMERIS_SIGMAS = 3.0
MAX_TOLERANCE_PERIODS = 1.0 / 8.0
SECTOR_DAYS = 27.4
REASON = "archive_planet"
# Rows labelled by a reviewed decision, or already by this script.
KEPT_REASONS = frozenset(
    {
        REASON,
        duplicate_tics.REASON,
        archive_decisions.REASON,
        massive.REASON,
        massive.ALIAS_REASON,
    }
)
ADDED_COLUMNS = (
    "matched_target",
    "matched_period_ratio",
    "fp_source",
    "epoch_residual_hours",
    "epoch_check",
    "candidate_label_original",
    "relabel_reason",
)


def _query(query: str, column: str) -> pd.DataFrame:
    import requests

    response = requests.post(TAP_URL, data={"query": query, "format": "csv"}, timeout=120)
    response.raise_for_status()
    table = pd.read_csv(io.StringIO(response.text), low_memory=False)
    if column not in table.columns:
        raise RuntimeError(f"Unexpected archive answer: {response.text[:200]}")
    return table


def archive_table(raw: pd.DataFrame) -> pd.DataFrame:
    """The ``ps`` lines worth caching, one per planet and paper.

    Kept: those with an ephemeris, those with a mass above the cut, and each
    planet's default line. A period or time that is only a limit is blanked.
    """
    table = raw.copy()
    for column in ("pl_orbper", "pl_tranmid"):
        table[column] = table[column].where(table[f"{column}lim"].fillna(0) == 0)
    table["pl_refname"] = table["pl_refname"].str.extract(r"/abs/([^/\s]+)")[0]
    keep = (
        (table["pl_orbper"].notna() & table["pl_tranmid"].notna())
        | (table["pl_bmassj"] > massive.MASS_CUT_MJUP)
        | (table["default_flag"] == 1)
    )
    columns = list(ARCHIVE_COLUMNS)
    return table.loc[keep, columns].sort_values(columns, ignore_index=True)


def fetch_archive(path: Path) -> None:
    """Refresh the cached planets and the false TOIs of their stars."""
    table = archive_table(_query(ARCHIVE_QUERY, "pl_name"))
    false_tois = _query(FALSE_TOIS_QUERY, "toidisplay")
    false_tois = false_tois[false_tois["tid"].isin(planets_by_tic(table))]
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    false_tois.sort_values("toidisplay").to_csv(path.with_name(FALSE_TOIS_NAME), index=False)


def planets_by_tic(table: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Archive planets grouped by integer TIC id."""
    if missing := set(ARCHIVE_COLUMNS) - set(table.columns):
        raise ValueError(f"Archive table lacks {sorted(missing)}: refresh it with --fetch")
    tic = table["tic_id"].astype(str).str.extract(r"(\d+)")[0]
    table = table.assign(_tic=pd.to_numeric(tic, errors="coerce")).dropna(subset=["_tic"])
    return {int(key): group for key, group in table.groupby("_tic")}


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _error(line: pd.Series, column: str) -> float:
    """The larger of a value's two published errors; NaN when none is given."""
    errors = [abs(_number(line.get(f"{column}err{side}"))) for side in (1, 2)]
    return max((e for e in errors if e > 0), default=math.nan)


def _near(period: float, reference: float) -> bool:
    return reference > 0 and abs(period / reference - 1.0) < PERIOD_TOLERANCE


def check_ephemeris(
    period: float, t0: float, duration_days: float, line: pd.Series
) -> tuple[float, float, bool | None]:
    """Residual (h), carried 1-sigma error (h) and verdict against one paper.

    The verdict is ``None`` when the paper cannot decide: no transit time, no
    published errors, or an ephemeris too uncertain at the row's ``t0``. Such an
    ephemeris can still disagree, when the row is off by more than the tolerance
    and the carried error together.
    """
    reference = _number(line.get("pl_orbper"))
    midpoint = _number(line.get("pl_tranmid"))
    residual, near = epoch_check(
        t0,
        duration_days,
        midpoint,
        reference,
        _number(line.get("pl_trandur")) / 24.0,
        Fraction(1),
        "TESS",
    )
    if near is None:
        return residual, math.nan, None
    cycles = round((t0 - mission_time(midpoint, "TESS")) / reference)
    error = 24.0 * math.hypot(_error(line, "pl_tranmid"), cycles * _error(line, "pl_orbper"))
    duration = _number(line.get("pl_trandur"))
    if not duration > 0:
        duration = 24.0 * duration_days
    if not duration > 0:
        duration = 0.0
    tolerance = min(
        max(duration, EPOCH_MATCH_MIN_TOLERANCE_HOURS),
        24.0 * reference * MAX_TOLERANCE_PERIODS,
    )
    if not EPHEMERIS_SIGMAS * error <= tolerance:  # also when an error is missing
        off = abs(residual) > tolerance + EPHEMERIS_SIGMAS * error
        return residual, error, False if off else None
    drift = 24.0 * (period - reference) * max(1, round(SECTOR_DAYS / reference))
    return residual, error, max(abs(residual), abs(residual + drift)) <= tolerance


def judge(
    period: float, t0: float, duration_days: float, planet: pd.DataFrame
) -> tuple[str, float]:
    """One row against every paper on a planet: the verdict and a residual (h).

    ``agree`` when all papers that can decide do, ``split`` when only some do,
    ``disagree`` when none does and ``undecided`` when none can decide. The
    residual is the most precise agreeing paper's, or else the smallest.
    """
    checks = [
        check_ephemeris(period, t0, duration_days, line)
        for _, line in planet.iterrows()
        if _near(period, _number(line.get("pl_orbper")))
    ]
    smallest = min((c[0] for c in checks if math.isfinite(c[0])), key=abs, default=math.nan)
    decided = [c for c in checks if c[2] is not None]
    agree = [c for c in decided if c[2]]
    if not decided:
        return "undecided", smallest
    if not agree:
        return "disagree", smallest
    best = min(agree, key=lambda c: c[1])[0]
    return ("agree" if len(agree) == len(decided) else "split"), best


def _conflict(verdict: str, planet: pd.DataFrame, rejected: Collection[str]) -> str:
    """Why a row on this planet must not be confirmed; empty when nothing says so."""
    if (planet["pl_controv_flag"].map(_number) > 0).any():
        return "the archive marks the planet as controversial"
    if rejected:
        return f"the TESS team rejects {', '.join(sorted(rejected))}"
    mass = planet["pl_bmassj"].map(_number).max()
    if mass > massive.MASS_CUT_MJUP:
        return f"published mass or limit of {mass:g} Jupiter masses"
    if verdict == "split":
        return "the archive's papers disagree on the transit time"
    return ""


def relabel_csv(
    path: Path,
    planets: pd.DataFrame | None,
    *,
    reference: pd.DataFrame | None = None,
    false_tois: Collection[str] = (),
    decisions: Collection[dict] = (),
    mass_decisions: Collection[str] = (),
    review: list[dict] | None = None,
) -> list[dict]:
    """Relabel one CSV in place; return one record per changed row.

    ``reference`` is the star's TOI table, ``false_tois`` its TOIs the TESS team
    rejects, ``decisions`` the reviewed ones of ``utils/duplicate_tics`` and
    ``utils/archive_decisions`` and ``mass_decisions`` the TOIs of
    ``relabel_massive_companions``. Rows left for a person go to ``review``.
    """
    review = [] if review is None else review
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
    tois = {}
    rejected = set(false_tois)
    if reference is not None and "target" in reference.columns:
        for _, toi in reference.iterrows():
            tois[str(toi["target"])] = _number(toi.get("period_days"))
            if toi.get("disposition") == "FALSE POSITIVE":
                rejected.add(str(toi["target"]))

    def left_to_decision(i: int) -> bool:
        target = cell(data[i], "matched_target")
        return (
            cell(data[i], "relabel_reason") in KEPT_REASONS
            or target in mass_decisions
            or any(duplicate_tics.is_decided_row(d, target, periods[i]) for d in decisions)
        )

    # TOIs whose one confirmed row a decision settles, whether or not it was applied yet.
    settled = {
        name
        for d in decisions
        if d["new_label"] in (CONFIRMED, duplicate_tics.DROPPED)
        for name in (d["toi"], d["matched_target"])
    }

    confirmed = [i for i, row in enumerate(data) if cell(row, "candidate_label") == CONFIRMED]
    changes: dict[int, tuple[str, str, float]] = {}
    for name, planet in planets.groupby("pl_name", sort=True):
        planet_periods = [_number(p) for p in planet["pl_orbper"]]

        def on_planet(period: float, planet_periods=planet_periods) -> bool:
            return any(_near(period, p) for p in planet_periods)

        names = {str(name)} | {toi for toi, p in tois.items() if on_planet(p)}
        passing = []
        for i, row in enumerate(data):
            if not on_planet(periods[i]) or i in changes:
                continue
            if i not in confirmed and left_to_decision(i):
                continue
            verdict, residual = judge(
                periods[i],
                _number(cell(row, "t0")),
                _number(cell(row, "duration_days")),
                planet,
            )
            target = cell(row, "matched_target")
            if i in confirmed:
                why = "no archive ephemeris agrees" if verdict == "disagree" else ""
            elif verdict == "disagree":
                continue
            elif verdict == "undecided":
                why = "the archive ephemeris is too uncertain to decide"
            else:
                false = (names | {target}) & rejected
                if cell(row, "fp_source").startswith("toi:"):
                    false.add(target)
                why = _conflict(verdict, planet, false)
                if not why:
                    passing.append((abs(residual), i, residual))
            if why:
                review.append(
                    {
                        "file": str(path),
                        "row": i,
                        "period_days": periods[i],
                        "candidate_label": cell(row, "candidate_label"),
                        "matched_target": target,
                        "archive_planet": str(name),
                        "archive_residual_hours": residual,
                        "why": why,
                    }
                )
        recovered = bool(names & settled) or any(
            on_planet(periods[i]) or cell(data[i], "matched_target") in names for i in confirmed
        )
        for _, i, residual in sorted(passing):
            # A row off its own TOI's epoch may have a confirmed alias of that TOI.
            target = cell(data[i], "matched_target")
            if not recovered and not any(
                target and cell(data[j], "matched_target") == target for j in confirmed
            ):
                changes[i] = (CONFIRMED, str(name), residual)
                recovered = True
            elif cell(data[i], "fp_source") == FP_SOURCE_UNMATCHED:
                changes[i] = (CANDIDATE_LABEL_UNKNOWN, str(name), residual)
    if not changes:
        return []

    if added:
        header.extend(added)
        at = {column: header.index(column) for column in header}
    for row in data:
        row.extend([""] * (len(header) - len(row)))
    records = []
    for i, (label, name, residual) in sorted(changes.items()):
        row = data[i]
        old = row[at["candidate_label"]]
        if not row[at["candidate_label_original"]]:
            row[at["candidate_label_original"]] = old
        row[at["candidate_label"]] = label
        if not (row[at["matched_target"]] and row[at["matched_period_ratio"]] == "direct"):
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
                "matched_target": row[at["matched_target"]],
                "archive_planet": name,
                "epoch_residual_hours": residual,
            }
        )
    newline = "\r\n" if "\r\n" in text else "\n"
    out = io.StringIO()
    csv.writer(out, lineterminator=newline).writerows(rows)
    path.write_text(out.getvalue(), newline="")
    return records


def _decisions_by_star() -> dict[str, list[dict]]:
    merged: dict[str, list[dict]] = {}
    for module in (duplicate_tics, archive_decisions):
        for star, decisions in module.load_decisions().items():
            merged.setdefault(star, []).extend(decisions)
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument(
        "--fetch", action="store_true", help="Refresh the archive tables from the TAP service"
    )
    parser.add_argument(
        "--toi-dir",
        type=Path,
        default=DEFAULT_ARCHIVE.parent,
        help="Folder of the per-star TOI tables",
    )
    parser.add_argument("--changes", type=Path, help="Write the changed rows to this CSV")
    parser.add_argument("--review", type=Path, help="Write the rows left for a person to this CSV")
    args = parser.parse_args(argv)
    for directory in args.directories:
        if hint := not_unpacked(directory):
            parser.error(hint)
    if args.fetch:
        fetch_archive(args.archive)
    by_tic = planets_by_tic(pd.read_csv(args.archive, low_memory=False))
    false_tois = pd.read_csv(args.archive.with_name(FALSE_TOIS_NAME))
    false_tois = false_tois.groupby("tid")["toidisplay"].agg(set).to_dict()
    held_out = holdout_stars()
    decisions = _decisions_by_star()
    mass_decisions = massive.load_decisions() | {massive.REVIEWED_ALIAS}
    records: list[dict] = []
    review: list[dict] = []
    files = skipped = 0
    for directory in args.directories:
        for path in sorted(directory.glob("TIC*.csv")):
            star = path.name.split("_")[0]
            if "_inverted_" in path.name or not star[3:].isdigit():
                continue
            if star in held_out:
                skipped += 1
                continue
            files += 1
            tic = int(star[3:])
            toi_path = args.toi_dir / f"{star}-toi.csv"
            records += relabel_csv(
                path,
                by_tic.get(tic),
                reference=pd.read_csv(toi_path) if toi_path.is_file() else None,
                false_tois=false_tois.get(tic, ()),
                decisions=decisions.get(star, ()),
                mass_decisions={toi for s, toi in mass_decisions if s == star},
                review=review,
            )
    tally = Counter(r["candidate_label"] for r in records)
    print(f"Checked {files} CSVs; relabelled {len(records)} rows: {dict(tally)}")
    if skipped:
        print(f"Skipped {skipped} CSVs of held-out stars")
    for r in records:
        print(
            f"  {r['file']}: P {r['period_days']:.4f} -> {r['candidate_label']}"
            f" ({r['archive_planet']})"
        )
    if review:
        print(f"For review, labels unchanged: {len(review)} rows")
    for r in review:
        print(
            f"  {r['file']}: P {r['period_days']:.4f} {r['candidate_label']}"
            f" ({r['archive_planet']}, {r['archive_residual_hours']:.2f} h): {r['why']}"
        )
    for output, found in ((args.changes, records), (args.review, review)):
        if output and found:
            pd.DataFrame(found).to_csv(output, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
