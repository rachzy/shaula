#!/usr/bin/env python3
"""Bring older feature CSVs up to the current code, one light-curve load per star.

Each step is opt-in and reuses the function a fresh run, or the single-purpose
backfill script, uses:

``--depth-fix``
    The short-transit depth rule (``fix_short_transit_depth.fix_csv``). The
    change is a difference, so finished CSVs are listed in
    ``.short_transit_depth_done`` (the same list that script keeps) and never
    fixed twice.
``--sibling-secondaries``
    ``extract_feats.SIBLING_MASKED_COLUMNS`` (the phase-0.5 secondary, the
    all-phase secondary search and the odd/even test) re-measured with the
    CSV's other accepted and provisional rows gapped
    (``extract_feats.mask_sibling_secondaries``), at the mission profile's
    feature cadence. Only CSVs with two or more reported rows change; finished
    ones are listed in ``.sibling_secondaries_done``.
``--eb-phase-curve``
    Fang's 2026-12-15 columns: ``utils.phase_curve.PHASE_CURVE_COLUMNS``
    (ellipsoidal, beaming and reflection amplitudes, on the same light curve
    the run searched, so cut and flipped for an ``_inverted_`` CSV),
    ``extract_feats.SECONDARY_LIMIT_COLUMNS`` (arithmetic on the row) and
    ``centroid_offset_err_arcsec`` (from the real light curve's centroids).
    New columns are inserted where a fresh run writes them; existing columns
    are never touched. Finished CSVs are listed in ``.eb_phase_curve_done``.
``--centroids``
    The blend columns (``add_centroid_features.fill_csv``) for CSVs without a
    ``crowdsap`` column or with no finite value in it; ``--centroids-all``
    recomputes every CSV.

The star comes from the file name (``KIC<id>_...``/``TIC<id>_...``). An
``_inverted_`` CSV is measured on the same cut and flipped light curve as the
run that wrote it, except for the centroids, which come from the real light
curve (as in ``add_centroid_features``). Every other cell is kept
byte-for-byte. Empty CSVs are skipped.

Usage (from the repo root)::

    python -m shaula.scripts.refresh_features data/extracted/tess-train-20261110 \\
        --depth-fix --sibling-secondaries --centroids --workers 4
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..data_store import not_unpacked
from ..extract_feats import (
    SECONDARY_LIMIT_COLUMNS,
    SIBLING_MASKED_COLUMNS,
    mask_sibling_secondaries,
    secondary_limit_features,
)
from ..paths import lightcurve_cache_dir
from ..search_profile import profile_for_mission
from ..utils.centroid import centroid_features
from ..utils.phase_curve import PHASE_CURVE_COLUMNS, phase_curve_rows
from . import add_centroid_features, fix_short_transit_depth
from .add_eb_checks import INVERTED_MARKER, MISSION_BY_PREFIX, split_into_folds

DEPTH_DONE = fix_short_transit_depth.DONE_LIST
SIBLING_DONE = ".sibling_secondaries_done"
PHASE_DONE = ".eb_phase_curve_done"
OFFSET_ERROR_COLUMN = "centroid_offset_err_arcsec"


def _read_list(directory: Path, name: str) -> set[str]:
    path = directory / name
    return set(path.read_text().split()) if path.is_file() else set()


def _record(path: Path, name: str) -> None:
    with (path.parent / name).open("a") as handle:
        handle.write(path.name + "\n")


def _read(path: Path) -> pd.DataFrame:
    # round_trip keeps every untouched value byte-for-byte when rewritten.
    return pd.read_csv(path, float_precision="round_trip")


def needs_centroids(df: pd.DataFrame) -> bool:
    """True when the CSV has no usable blend columns yet."""
    if "crowdsap" not in df.columns:
        return True
    return not np.isfinite(pd.to_numeric(df["crowdsap"], errors="coerce")).any()


def refresh_sibling_secondaries(path: Path, lc, feature_cadence_days) -> int:
    """Rewrite one CSV's sibling-masked columns; return the rows changed."""
    df = _read(path)
    if df.empty:
        return 0
    rows = df.to_dict("records")
    before = [{c: row.get(c) for c in SIBLING_MASKED_COLUMNS} for row in rows]
    with contextlib.redirect_stdout(io.StringIO()):
        mask_sibling_secondaries(
            np.asarray(lc.time.value, dtype=float),
            np.asarray(lc.flux.value, dtype=float),
            rows,
            feature_cadence_days=feature_cadence_days,
        )
    changed = 0
    for index, (row, old) in enumerate(zip(rows, before)):
        new = {c: row[c] for c in SIBLING_MASKED_COLUMNS}
        if new == old:
            continue
        changed += 1
        for column, value in new.items():
            if column in df.columns:
                df.at[index, column] = value
    if changed:
        fix_short_transit_depth._atomic_write(df, path)
    return changed


def _insert_after(df, anchor, columns, values):
    """Insert ``columns`` after ``anchor`` (or at the end); skip existing ones."""
    position = df.columns.get_loc(anchor) + 1 if anchor in df.columns else len(df.columns)
    for column in columns:
        if column in df.columns:
            continue
        df.insert(position, column, [v[column] for v in values])
        position += 1


def refresh_eb_phase_curve(path: Path, source, real) -> int:
    """Add the 2026-12-15 columns to one CSV; return its row count.

    ``source`` is the light curve the run searched (cut and flipped for an
    inverted CSV), ``real`` the star's real light curve (for centroids).
    """
    df = _read(path)
    if df.empty:
        return 0
    rows = df.to_dict("records")
    curves = phase_curve_rows(
        np.asarray(source.time.value, dtype=float),
        np.asarray(source.flux.value, dtype=float),
        rows,
    )
    limits = [secondary_limit_features(row) for row in rows]
    if OFFSET_ERROR_COLUMN not in df.columns:
        with contextlib.redirect_stdout(io.StringIO()):
            blend = centroid_features(real, rows)
        _insert_after(df, "centroid_offset_arcsec", (OFFSET_ERROR_COLUMN,), blend)
    _insert_after(
        df,
        "crowdsap",
        SECONDARY_LIMIT_COLUMNS + PHASE_CURVE_COLUMNS,
        [{**a, **b} for a, b in zip(limits, curves)],
    )
    fix_short_transit_depth._atomic_write(df, path)
    return len(df)


def process_fold(fold, options: dict, label: str) -> dict:
    """Refresh every CSV of the stars in one fold; return counts and failures."""
    from .extract_multiple_stars import _single_threaded_math

    with _single_threaded_math():
        return _process_fold(fold, options, label)


def _process_fold(fold, options, label):
    cache = Path(options["cache_dir"]) if options["cache_dir"] else None
    references = [Path(d) for d in options["reference_dirs"]]
    summary = {"depth": 0, "sibling": 0, "centroid": 0, "phase": 0, "files": 0, "failed": []}
    for count, ((prefix, number), names) in enumerate(fold, start=1):
        paths = [Path(n) for n in names if Path(n).stat().st_size >= 5]
        todo = []
        for path in paths:
            df = _read(path)
            if df.empty:
                continue
            steps = set()
            if options["depth_fix"] and path.name not in options["depth_done"]:
                steps.add("depth")
            if (
                options["sibling"]
                and path.name not in options["sibling_done"]
                and len(df) >= 2
            ):
                steps.add("sibling")
            if options["phase"] and path.name not in options["phase_done"]:
                steps.add("phase")
            if options["centroids_all"] or (
                options["centroids"] and needs_centroids(df)
            ):
                steps.add("centroid")
            if steps:
                todo.append((path, steps))
        if not todo:
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                lc = fix_short_transit_depth.load_lightcurve(
                    prefix, number, cache, options["author"]
                )
        except Exception as exc:
            summary["failed"].append(f"{prefix}{number}: {exc!r}")
            print(f"[{label}] {prefix}{number}: FAILED {exc!r}", flush=True)
            continue
        cadence = profile_for_mission(MISSION_BY_PREFIX[prefix]).feature_cadence_days
        notes = []
        for path, steps in todo:
            try:
                source = lc
                if INVERTED_MARKER in path.name and steps & {"depth", "sibling", "phase"}:
                    with contextlib.redirect_stdout(io.StringIO()):
                        source = fix_short_transit_depth.inverted_lightcurve(
                            lc, prefix, number, references
                        )
                # Depth first: it is a difference against the CSV as it is.
                if "depth" in steps:
                    summary["depth"] += fix_short_transit_depth.fix_csv(
                        path, source, cadence
                    )
                    _record(path, DEPTH_DONE)
                if "sibling" in steps:
                    summary["sibling"] += refresh_sibling_secondaries(
                        path, source, cadence
                    )
                    _record(path, SIBLING_DONE)
                if "centroid" in steps:
                    with contextlib.redirect_stdout(io.StringIO()):
                        summary["centroid"] += add_centroid_features.fill_csv(path, lc)
                # Last: it reads the centroid columns the step above wrote.
                if "phase" in steps:
                    summary["phase"] += refresh_eb_phase_curve(path, source, lc)
                    _record(path, PHASE_DONE)
                summary["files"] += 1
                notes.append(f"{path.name}:{'+'.join(sorted(steps))}")
            except Exception as exc:
                summary["failed"].append(f"{path.name}: {exc!r}")
                print(f"[{label}] {path.name}: FAILED {exc!r}", flush=True)
        print(f"[{label}] {count}/{len(fold)} {' '.join(notes)}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="Directory of feature CSVs")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--reference-dir",
        type=Path,
        action="append",
        default=None,
        help="Reference tables the inverted runs cut around (default: data/koi, data/toi)",
    )
    parser.add_argument(
        "--author", default=None, help="Light-curve author of the run, e.g. TESS-SPOC"
    )
    parser.add_argument("--depth-fix", action="store_true")
    parser.add_argument("--sibling-secondaries", action="store_true")
    parser.add_argument("--eb-phase-curve", action="store_true")
    parser.add_argument("--centroids", action="store_true")
    parser.add_argument("--centroids-all", action="store_true")
    args = parser.parse_args(argv)
    if hint := not_unpacked(args.directory):
        parser.error(hint)
    if not args.directory.is_dir():
        parser.error(f"{args.directory} is not a directory")
    if not (
        args.depth_fix
        or args.sibling_secondaries
        or args.centroids
        or args.centroids_all
        or args.eb_phase_curve
    ):
        parser.error(
            "choose at least one of --depth-fix, --sibling-secondaries, "
            "--centroids, --eb-phase-curve"
        )

    cache_dir = args.cache_dir or lightcurve_cache_dir()
    options = {
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "reference_dirs": [
            str(d) for d in (args.reference_dir or [Path("data/koi"), Path("data/toi")])
        ],
        "author": args.author,
        "depth_fix": args.depth_fix,
        "depth_done": _read_list(args.directory, DEPTH_DONE),
        "sibling": args.sibling_secondaries,
        "sibling_done": _read_list(args.directory, SIBLING_DONE),
        "centroids": args.centroids,
        "phase": args.eb_phase_curve,
        "phase_done": _read_list(args.directory, PHASE_DONE),
        "centroids_all": args.centroids_all,
    }
    folds, skipped = split_into_folds(args.directory, max(1, args.workers))
    folds = [fold for fold in folds if fold]
    print(f"{sum(len(f) for f in folds)} stars in {len(folds)} fold(s)", flush=True)
    for name in skipped:
        print(f"Skipping {name}: no KIC/EPIC/TIC id in the file name")

    summaries = []
    with ProcessPoolExecutor(max_workers=len(folds) or 1) as pool:
        futures = [
            pool.submit(process_fold, fold, options, f"fold {i}")
            for i, fold in enumerate(folds, start=1)
        ]
        for future in as_completed(futures):
            summaries.append(future.result())

    failed = [item for s in summaries for item in s["failed"]]
    print(
        f"\nRefreshed {sum(s['files'] for s in summaries)} CSVs: "
        f"{sum(s['depth'] for s in summaries)} depth rows changed, "
        f"{sum(s['sibling'] for s in summaries)} sibling-masked rows changed, "
        f"{sum(s['centroid'] for s in summaries)} centroid rows filled, "
        f"{sum(s['phase'] for s in summaries)} phase-curve rows filled; "
        f"{len(failed)} failures."
    )
    for item in failed:
        print(f"  FAILED {item}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
