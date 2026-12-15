#!/usr/bin/env python3
"""Add the blend columns to every feature CSV in a directory.

Feature CSVs written before these columns existed lack
``centroid_shift_sigma``, ``centroid_offset_arcsec`` and ``crowdsap``. This
script fills them with ``utils.centroid.centroid_features``, the function a new
run uses, at each row's own ephemeris. The centroids are per cadence, so the
star's whole light curve is loaded with the same default product and stitching
as a training run (``download_and_clean_lightcurve(..., all=True)``); cached
files are reused and missing ones are downloaded. QLP light curves carry no
centroids or CROWDSAP and read NaN.

The star comes from the file name (``KIC<id>_...``, ``EPIC<id>_...`` or
``TIC<id>_...``); a normal and an ``_inverted_`` CSV of the same star share the
light curve. An inverted row is a false alarm on the flipped flux, and the real
centroids at its ephemeris are what a false alarm looks like. The columns go
right after ``log_rho_ratio``, where a new run writes them (appended when that
column is missing), and are recomputed in place when present. Every other cell
is kept byte-for-byte. Empty CSVs are skipped.

Usage (from the repo root)::

    python -m shaula.scripts.add_centroid_features data/extracted/tess-train-20261110 --workers 4
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from ..data_store import not_unpacked
from ..utils.centroid import CENTROID_COLUMNS, centroid_features
from .add_stellar_density import MISSION_BY_PREFIX, default_cache_dir, split_into_folds

ANCHOR_COLUMN = "log_rho_ratio"


def fill_csv(path: Path, lc) -> int:
    """Write the blend columns into one CSV; return its row count."""
    df = pd.read_csv(path, float_precision="round_trip")
    values = centroid_features(lc, df.to_dict("records"))
    df = df.drop(columns=[c for c in CENTROID_COLUMNS if c in df.columns])
    position = (
        df.columns.get_loc(ANCHOR_COLUMN) + 1
        if ANCHOR_COLUMN in df.columns
        else len(df.columns)
    )
    for offset, column in enumerate(CENTROID_COLUMNS):
        df.insert(position + offset, column, [v[column] for v in values])
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            df.to_csv(handle, index=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return len(df)


def process_fold(fold, cache_dir: str | None, label: str) -> dict:
    """Fill every CSV of the stars in one fold; return counts and failures."""
    from ..download_and_clean import download_and_clean_lightcurve

    summary = {"files": 0, "rows": 0, "empty": 0, "failed": []}
    for done, ((prefix, number), paths) in enumerate(fold, start=1):
        paths = [Path(p) for p in paths if Path(p).stat().st_size >= 5]
        summary["empty"] += len(fold[done - 1][1]) - len(paths)
        if not paths:
            continue
        try:
            lc = download_and_clean_lightcurve(
                f"{prefix} {number}",
                MISSION_BY_PREFIX[prefix],
                all=True,
                cache_dir=cache_dir,
            )
        except Exception as exc:
            summary["failed"].append(f"{prefix}{number}: {exc!r}")
            print(f"[{label}] {prefix}{number}: FAILED {exc!r}", flush=True)
            continue
        for path in paths:
            try:
                summary["rows"] += fill_csv(path, lc)
                summary["files"] += 1
            except Exception as exc:
                summary["failed"].append(f"{path.name}: {exc!r}")
                print(f"[{label}] {path.name}: FAILED {exc!r}", flush=True)
        print(f"[{label}] {done}/{len(fold)} {prefix}{number}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="Directory of feature CSVs")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Light-curve cache; defaults to SHAULA_LIGHTCURVE_CACHE, then lightkurve's",
    )
    args = parser.parse_args(argv)
    if hint := not_unpacked(args.directory):
        parser.error(hint)
    if not args.directory.is_dir():
        parser.error(f"{args.directory} is not a directory")

    cache_dir = args.cache_dir or default_cache_dir()
    folds, skipped = split_into_folds(args.directory, max(1, args.workers))
    folds = [fold for fold in folds if fold]
    print(f"{sum(len(f) for f in folds)} stars in {len(folds)} fold(s); cache: {cache_dir}")
    for name in skipped:
        print(f"Skipping {name}: no KIC/EPIC/TIC id in the file name")

    cache_arg = str(cache_dir) if cache_dir is not None else None
    if len(folds) == 1:
        summaries = [process_fold(folds[0], cache_arg, "fold 1")]
    else:
        summaries = []
        with ProcessPoolExecutor(max_workers=len(folds)) as pool:
            futures = [
                pool.submit(process_fold, fold, cache_arg, f"fold {i}")
                for i, fold in enumerate(folds, start=1)
            ]
            for future in as_completed(futures):
                summaries.append(future.result())

    failed = [item for s in summaries for item in s["failed"]]
    print(
        f"\nFilled {sum(s['rows'] for s in summaries)} rows in "
        f"{sum(s['files'] for s in summaries)} CSVs "
        f"({sum(s['empty'] for s in summaries)} empty skipped, {len(failed)} failures)."
    )
    for item in failed:
        print(f"  FAILED {item}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
