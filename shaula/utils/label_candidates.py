"""Label extracted candidate rows against the confirmed catalog.

The decision is delegated to :func:`match_candidate_rows`, the same pairing the
comparison report uses, so a row is labelled exactly as that report would
classify it. Matching is on orbital period alone - deliberately, since the point
of the label is to say whether a period belongs to a known planet, not whether
the recovered features are any good.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from .compare_extracted_confirmed import (
    PERIOD_MATCH_TOLERANCE,
    match_candidate_rows,
)

CANDIDATE_LABEL_CONFIRMED = "CONFIRMED"
CANDIDATE_LABEL_FALSE_POSITIVE = "FALSE-POSITIVE"
CANDIDATE_LABEL_UNKNOWN = "UNKNOWN"

LABEL_COLUMNS = (
    "candidate_label",
    "matched_target",
    "matched_period_ratio",
    "fp_source",
    "epoch_residual_hours",
    "epoch_check",
)

# ``epoch_check`` values: the row's epoch does or does not fall on a transit
# it shares with the reference it matched (``match_candidate_rows``); empty
# when either epoch is missing or the row matched nothing.
EPOCH_CHECK_PASS = "pass"
EPOCH_CHECK_FAIL = "fail"

# Period ratios a CONFIRMED label accepts without an epoch check: the ones the
# search itself tries (``extract_feats.HARMONIC_TRIAL_FACTORS``). The matcher
# pairs every n/m up to 5/5, 24 windows each 4% wide, so a spurious row on a
# planet host lands in one by chance about a third of the time; at 3P/5 or
# 5P/3 only a shared transit makes it the planet (Fang, 2026-12-18).
UNCHECKED_CONFIRMED_RATIOS = frozenset(
    {Fraction(1), Fraction(2), Fraction(3), Fraction(1, 2), Fraction(1, 3)}
)

# Reference tables may carry every KOI of a star, not only its planets. A
# missing ``disposition`` column means the legacy confirmed-only CSVs.
REFERENCE_DISPOSITION_LABELS = {
    "CONFIRMED": CANDIDATE_LABEL_CONFIRMED,
    "FALSE POSITIVE": CANDIDATE_LABEL_FALSE_POSITIVE,
}

# Robovetter flags that are judgements on the light curve itself: not
# transit-like and stellar eclipse. A KOI rejected only for a centroid offset
# or an ephemeris match looks like a planet in its own light curve, so pairing
# with one says nothing the features can learn from.
# ``fa`` is a TOI false alarm (TFOPWG ``FA``): the signal is not
# astrophysical, the TESS counterpart of ``nt``. A plain TOI ``FP`` (``fp``)
# does not say whether the eclipse is on the target or on a neighbour blended
# into the 21 arcsecond pixel, so it stays out of this set.
LIGHT_CURVE_FP_FLAGS = frozenset({"nt", "ss", "fa"})

# Flags that make a reference false positive a negative only when the row
# matches its period directly (ratio 1). A plain TOI ``FP`` is a real eclipse
# somewhere in the aperture, so the row at its period is that eclipse whether
# it sits on the target or on a neighbour: a safe negative. At a harmonic the
# row may be something else and stays ``UNKNOWN`` (Fang, 2026-11-28).
DIRECT_MATCH_FP_FLAGS = frozenset({"fp"})

# fp_source prefix for a reference table with no ``catalog`` column.
DEFAULT_REFERENCE_CATALOG = "koi"

# fp_source values for rows that no reference KOI explains.
FP_SOURCE_UNMATCHED = "unmatched"
FP_SOURCE_INVERTED = "inverted"


def _as_confirmed_frame(confirmed_rows) -> pd.DataFrame | None:
    """Accept a DataFrame, a CSV path, or nothing."""
    if confirmed_rows is None:
        return None
    if isinstance(confirmed_rows, pd.DataFrame):
        frame = confirmed_rows
    elif isinstance(confirmed_rows, (str, Path)):
        path = Path(confirmed_rows)
        if not path.is_file():
            return None
        frame = pd.read_csv(path)
    else:
        frame = pd.DataFrame(list(confirmed_rows))
    if frame.empty or "period_days" not in frame.columns:
        return None
    return frame


def label_candidate_rows(
    rows,
    confirmed_rows=None,
    *,
    tolerance: float = PERIOD_MATCH_TOLERANCE,
    mission: str | None = None,
) -> list[dict]:
    """Stamp ``candidate_label`` on every row, in the caller's original order.

    ``CONFIRMED`` when the row's period pairs with a confirmed planet,
    ``FALSE-POSITIVE`` when it pairs with none, and ``UNKNOWN`` for every row
    when no confirmed table is available for the star.

    The table may also list a star's other KOIs, with a ``disposition`` column
    (``CONFIRMED``, ``CANDIDATE``, ``FALSE POSITIVE``) and optional ``fp_flags``.
    A row pairing with a ``FALSE POSITIVE`` KOI is then ``FALSE-POSITIVE`` with
    ``fp_source`` ``koi:<flags>``, and one pairing with a ``CANDIDATE`` is
    ``UNKNOWN``, since nobody knows yet what it is. So is one pairing with a
    false positive that carries neither the ``nt`` nor the ``ss`` flag: those
    were rejected on pixel-level or other stars' data the features never see.
    A TOI reference table (``catalog`` column ``toi``) works the same way with
    its own flags: a false alarm (``fa``) is ``FALSE-POSITIVE`` with
    ``fp_source`` ``toi:fa``. A plain false positive (``fp``) is
    ``FALSE-POSITIVE`` with ``fp_source`` ``toi:fp`` when the row matches its
    period directly, and ``UNKNOWN`` at an alias.
    ``fp_source`` is ``unmatched`` for a false positive that pairs with nothing.

    A pairing at a small integer ratio of the catalog period counts as
    ``CONFIRMED`` - the comparison report treats those as recoveries of the
    planet rather than as unrelated rows - and ``matched_period_ratio`` records
    which ratio it was, so callers that want strict period agreement can filter
    on ``direct``. Each confirmed planet is claimed at most once, so a second
    row landing on an already-claimed planet is labelled ``FALSE-POSITIVE``.

    A period match is not enough for ``CONFIRMED``: the row's ``t0`` must also
    fall on a transit it shares with the planet (``epoch_check`` ``pass``,
    residual in ``epoch_residual_hours``). A row that matches the period but
    not the transit times is ``UNKNOWN``, not ``FALSE-POSITIVE``, since a stale
    catalogue ephemeris or TTVs fail the check too. Without an epoch on either
    side the check is skipped, and only the ratios in
    ``UNCHECKED_CONFIRMED_RATIOS`` stay ``CONFIRMED``. ``mission`` names the
    rows' time base; see :func:`match_candidate_rows`. False-positive labels
    are not affected by the check.
    """
    labelled = [dict(row) for row in rows]
    if not labelled:
        return labelled

    confirmed = _as_confirmed_frame(confirmed_rows)
    for row in labelled:
        row["candidate_label"] = (
            CANDIDATE_LABEL_UNKNOWN if confirmed is None else CANDIDATE_LABEL_FALSE_POSITIVE
        )
        row["matched_target"] = ""
        row["matched_period_ratio"] = ""
        row["fp_source"] = "" if confirmed is None else FP_SOURCE_UNMATCHED
        row["epoch_residual_hours"] = np.nan
        row["epoch_check"] = ""
    if confirmed is None:
        return labelled

    # Built without reordering, so match_candidate_rows' positional indices
    # address the same rows the caller handed in.
    extracted = pd.DataFrame(labelled)
    for match in match_candidate_rows(
        extracted, confirmed, tolerance=tolerance, mission=mission
    ):
        if match["kind"] not in ("direct", "alias"):
            continue
        row = labelled[match["extracted_index"]]
        reference = confirmed.iloc[match["confirmed_index"]]
        label, fp_source = _reference_label(
            reference, direct=match["kind"] == "direct"
        )
        consistent = match["epoch_consistent"]
        label = epoch_checked_label(
            label, consistent, Fraction(match["ratio"]).limit_denominator(10)
        )
        row["epoch_residual_hours"] = match["epoch_residual_hours"]
        row["epoch_check"] = epoch_check_value(consistent)
        row["candidate_label"] = label
        row["matched_target"] = match["target"] or ""
        row["matched_period_ratio"] = match["ratio_label"]
        row["fp_source"] = fp_source
    return labelled


def epoch_checked_label(label: str, consistent: bool | None, ratio: Fraction) -> str:
    """``CONFIRMED`` only when the epochs line up, or cannot be compared at a
    ratio in ``UNCHECKED_CONFIRMED_RATIOS``; ``UNKNOWN`` otherwise. Other
    labels pass through."""
    if label != CANDIDATE_LABEL_CONFIRMED:
        return label
    if consistent is False:
        return CANDIDATE_LABEL_UNKNOWN
    if consistent is None and ratio not in UNCHECKED_CONFIRMED_RATIOS:
        return CANDIDATE_LABEL_UNKNOWN
    return label


def epoch_check_value(consistent: bool | None) -> str:
    """The ``epoch_check`` cell for a pairing's ``epoch_consistent``."""
    if consistent is None:
        return ""
    return EPOCH_CHECK_PASS if consistent else EPOCH_CHECK_FAIL


def _reference_label(reference, *, direct: bool = False) -> tuple[str, str]:
    """Label and fp_source for a row paired with one reference KOI.

    ``direct`` says the row's period matches the reference's at ratio 1,
    which ``DIRECT_MATCH_FP_FLAGS`` require.
    """
    disposition = reference.get("disposition")
    if not isinstance(disposition, str) or not disposition.strip():
        return CANDIDATE_LABEL_CONFIRMED, ""
    label = REFERENCE_DISPOSITION_LABELS.get(
        disposition.strip().upper(), CANDIDATE_LABEL_UNKNOWN
    )
    if label != CANDIDATE_LABEL_FALSE_POSITIVE:
        return label, ""
    flags = reference.get("fp_flags")
    flags = flags.strip() if isinstance(flags, str) else ""
    accepted = LIGHT_CURVE_FP_FLAGS | (DIRECT_MATCH_FP_FLAGS if direct else frozenset())
    if not accepted.intersection(flags.split("+")):
        return CANDIDATE_LABEL_UNKNOWN, ""
    catalog = reference.get("catalog")
    catalog = catalog.strip().lower() if isinstance(catalog, str) else ""
    return label, f"{catalog or DEFAULT_REFERENCE_CATALOG}:{flags}"


def label_all_false_positive(rows, fp_source: str = FP_SOURCE_INVERTED) -> list[dict]:
    """Stamp every row ``FALSE-POSITIVE`` from one known-fake source.

    For light curves built so that no real transit can be detected, such as
    an inverted light curve, where any detection is a false alarm by
    construction and no catalogue is consulted.
    """
    labelled = [dict(row) for row in rows]
    for row in labelled:
        row["candidate_label"] = CANDIDATE_LABEL_FALSE_POSITIVE
        row["matched_target"] = ""
        row["matched_period_ratio"] = ""
        row["fp_source"] = fp_source
    return labelled


def summarize_labels(rows) -> str:
    """One-line tally of the labels applied, for run logs."""
    counts: dict[str, int] = {}
    for row in rows:
        label = str(row.get("candidate_label", CANDIDATE_LABEL_UNKNOWN))
        counts[label] = counts.get(label, 0) + 1
    if not counts:
        return "no candidate rows to label"
    return ", ".join(f"{label}={count}" for label, count in sorted(counts.items()))
