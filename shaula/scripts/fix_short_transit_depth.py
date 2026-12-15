#!/usr/bin/env python3
"""Re-measure the depth columns of short transits in older feature CSVs.

Until 2026-12-12 ``per_transit_stats_simple`` measured a transit's floor from
every in-transit cadence whenever the central half of T14 held fewer than 3
cadences (T14 under ~3 h at 30 min), including the cadences that straddle
first and fourth contact. Those transits read 10-20% shallow. This script
brings CSVs written before the fix in line with a fresh run, without a new
search:

1. The star's light curve is loaded as ``add_eb_checks`` loads it (cache or
   download, every quarter or sector stitched; ``--author`` for runs made on
   another product, such as ``TESS-SPOC`` FFI light curves). An ``_inverted_``
   CSV gets the same known-signal cut and flip as the run that wrote it.
2. Each row's light curve is detrended around its own ``period_days``,
   ``t0`` and ``duration_days`` with the CSV's other accepted rows gapped,
   binned to the mission profile's feature cadence (TESS), and the depth is
   measured there under both the old and the new rule
   (``extract_feats.measure_short_transit_depth_change``).
3. The difference between the two is added to the CSV's
   ``depth_mean_per_transit`` and ``depth_std_per_transit``, so a row whose
   rule did not change keeps its values byte-for-byte, and the re-detrend's
   own small differences do not leak into the others.
4. ``snr_global``, ``planet_radius_rearth``/``_rjup``, ``rho_star_transit`` and
   ``log_rho_ratio`` are recomputed from the new depth with the formulas the
   pipeline uses, from the light-curve header's stellar values.

Every other column is left as it was. Finished CSVs are listed in
``.short_transit_depth_done`` in the directory as they are written, so an
interrupted run can be restarted. The fix is applied as a difference, so a
CSV must never be fixed twice: keep that file with the CSVs, and use
``--overwrite`` (which deletes it) only on CSVs freshly copied from the
originals. CSV schemas are unchanged.

Usage (from the repo root)::

    python -m shaula.scripts.fix_short_transit_depth data/extracted/tess-recall-20261128 \\
        --reference-dir data/toi --workers 4
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..data_store import not_unpacked
from ..extract_feats import (
    DETECTION_STATUS_ACCEPTED,
    TRANSIT_MASK_WIDTH,
    _periodic_mask,
    measure_short_transit_depth_change,
)
from ..paths import lightcurve_cache_dir
from ..search_profile import profile_for_mission
from ..utils.stellar_density import stellar_density_features
from ..utils.stellar_properties import stellar_parameters
from .add_eb_checks import (
    INVERTED_MARKER,
    MISSION_BY_PREFIX,
    _finite,
    split_into_folds,
)

DONE_LIST = ".short_transit_depth_done"
EARTH_RADII_PER_SOLAR_RADIUS = 109.1
JUPITER_RADII_PER_SOLAR_RADIUS = 9.731


def load_lightcurve(prefix: str, number: int, cache_dir: Path | None, author):
    """The star's cleaned, stitched light curve, from ``author`` when given."""
    from ..download_and_clean import download_and_clean_lightcurve
    from .network import install_default_request_timeout, with_retries

    install_default_request_timeout()
    return with_retries(
        lambda: download_and_clean_lightcurve(
            target=f"{prefix} {number}",
            mission=MISSION_BY_PREFIX[prefix],
            all=True,
            author=author,
            cache_dir=cache_dir,
        )
    )


def inverted_lightcurve(lc, prefix: str, number: int, reference_dirs: list[Path]):
    """The flipped light curve an inverted run searched, known signals cut.

    The first ``<star>-koi.csv`` or ``<star>-toi.csv`` found in
    ``reference_dirs`` is the table the run cut around.
    """
    from .extract_and_compare import invert_lightcurve, remove_known_signals

    for directory in reference_dirs:
        for suffix in ("koi", "toi"):
            reference = directory / f"{prefix}{number}-{suffix}.csv"
            if reference.is_file():
                lc, _ = remove_known_signals(
                    lc, pd.read_csv(reference), MISSION_BY_PREFIX[prefix]
                )
                return invert_lightcurve(lc)
    return invert_lightcurve(lc)


def _gap_masks(time, rows: list[dict]) -> list[np.ndarray]:
    """For each row, the transits of the CSV's other accepted rows."""
    windows = {}
    for index, row in enumerate(rows):
        if row.get("detection_status", DETECTION_STATUS_ACCEPTED) != (
            DETECTION_STATUS_ACCEPTED
        ):
            continue
        period = _finite(row.get("period_days"))
        t0 = _finite(row.get("t0"))
        duration = _finite(row.get("duration_days"))
        if np.isfinite(period) and period > 0 and np.isfinite(t0) and duration > 0:
            windows[index] = _periodic_mask(
                time, period, t0, duration, TRANSIT_MASK_WIDTH
            )
    masks = []
    for index in range(len(rows)):
        gap = np.zeros(np.shape(time), dtype=bool)
        for other, window in windows.items():
            if other != index:
                gap |= window
        masks.append(gap)
    return masks


def updated_columns(row: dict, change: dict, star: dict) -> dict:
    """The new values for one row, or ``{}`` when its rule did not change.

    ``change`` is ``measure_short_transit_depth_change``'s result and
    ``star`` is ``stellar_parameters`` of the light-curve header.
    """
    delta_mean = change["new_mean"] - change["old_mean"]
    delta_std = change["new_std"] - change["old_std"]
    old_depth = _finite(row.get("depth_mean_per_transit"))
    if not (np.isfinite(delta_mean) and np.isfinite(old_depth)) or delta_mean == 0:
        return {}
    depth = old_depth + delta_mean
    values = {"depth_mean_per_transit": depth}
    old_std = _finite(row.get("depth_std_per_transit"))
    if np.isfinite(old_std) and np.isfinite(delta_std):
        values["depth_std_per_transit"] = max(old_std + delta_std, 0.0)

    # snr_global is depth x 1e6 / CDPP(T14); the CDPP did not change.
    old_snr = _finite(row.get("snr_global"))
    if np.isfinite(old_snr) and old_depth != 0:
        values["snr_global"] = old_snr * depth / old_depth

    radius = star.get("radius_rsun", np.nan)
    if "planet_radius_rearth" in row and np.isfinite(radius) and depth >= 0:
        values["planet_radius_rearth"] = (
            radius * EARTH_RADII_PER_SOLAR_RADIUS * np.sqrt(depth)
        )
        values["planet_radius_rjup"] = (
            radius * JUPITER_RADII_PER_SOLAR_RADIUS * np.sqrt(depth)
        )
    if "rho_star_transit" in row:
        values.update(
            stellar_density_features(
                _finite(row.get("period_days")),
                _finite(row.get("duration_days")),
                depth,
                star.get("logg", np.nan),
                radius,
            )
        )
    return values


def fix_csv(path: Path, lc, feature_cadence_days) -> int:
    """Rewrite one CSV's depth columns; return the number of rows changed."""
    # round_trip keeps every untouched value byte-for-byte when rewritten.
    df = pd.read_csv(path, float_precision="round_trip")
    if df.empty:
        return 0
    time = np.asarray(lc.time.value, dtype=float)
    flux = np.asarray(lc.flux.value, dtype=float)
    star = stellar_parameters(lc.meta)
    rows = df.to_dict("records")
    changed = 0
    with contextlib.redirect_stdout(io.StringIO()):
        for index, (row, gap) in enumerate(zip(rows, _gap_masks(time, rows))):
            change = measure_short_transit_depth_change(
                time,
                flux,
                _finite(row.get("period_days")),
                _finite(row.get("t0")),
                _finite(row.get("duration_days")),
                gap_mask=gap,
                feature_cadence_days=feature_cadence_days,
            )
            values = updated_columns(row, change, star)
            for column, value in values.items():
                if column in df.columns:
                    df.at[index, column] = value
            changed += bool(values)
    if changed:
        _atomic_write(df, path)
    return changed


def _atomic_write(df: pd.DataFrame, path: Path) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            df.to_csv(handle, index=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def process_fold(fold, cache_dir, reference_dirs, author, done, label) -> dict:
    """Fix every CSV of the stars in one fold; return counts and failures."""
    from .extract_multiple_stars import _single_threaded_math

    with _single_threaded_math():
        return _process_fold(fold, cache_dir, reference_dirs, author, done, label)


def _process_fold(fold, cache_dir, reference_dirs, author, done, label):
    cache = Path(cache_dir) if cache_dir else None
    references = [Path(d) for d in reference_dirs]
    summary = {"files": [], "rows": 0, "skipped": 0, "failed": []}
    for count, ((prefix, number), names) in enumerate(fold, start=1):
        todo = [
            Path(name)
            for name in names
            if Path(name).stat().st_size >= 5 and Path(name).name not in done
        ]
        summary["skipped"] += len(names) - len(todo)
        if not todo:
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                lc = load_lightcurve(prefix, number, cache, author)
        except Exception as exc:
            summary["failed"].append(f"{prefix}{number}: {exc!r}")
            print(f"[{label}] {prefix}{number}: FAILED {exc!r}", flush=True)
            continue
        cadence = profile_for_mission(MISSION_BY_PREFIX[prefix]).feature_cadence_days
        rows = 0
        for path in todo:
            try:
                if INVERTED_MARKER in path.name:
                    with contextlib.redirect_stdout(io.StringIO()):
                        source = inverted_lightcurve(lc, prefix, number, references)
                else:
                    source = lc
                rows += fix_csv(path, source, cadence)
                # Recorded per CSV, right after it is written: the change is a
                # delta, so a CSV must never be fixed twice.
                with (path.parent / DONE_LIST).open("a") as handle:
                    handle.write(path.name + "\n")
                summary["files"].append(path.name)
            except Exception as exc:
                summary["failed"].append(f"{path.name}: {exc!r}")
                print(f"[{label}] {path.name}: FAILED {exc!r}", flush=True)
        summary["rows"] += rows
        print(
            f"[{label}] {count}/{len(fold)} {prefix}{number}: "
            f"{len(todo)} CSV(s), {rows} row(s) changed",
            flush=True,
        )
    return summary


def _read_done(directory: Path) -> set[str]:
    path = directory / DONE_LIST
    return set(path.read_text().split()) if path.is_file() else set()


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
    parser.add_argument(
        "--reference-dir",
        type=Path,
        action="append",
        default=None,
        help=(
            "Where the inverted runs' reference tables (<star>-koi.csv or "
            "<star>-toi.csv) are; repeatable (default: data/koi and data/toi)"
        ),
    )
    parser.add_argument(
        "--author",
        default=None,
        help="Light-curve author the CSVs were made from, e.g. TESS-SPOC",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=f"Delete {DONE_LIST} first (only on fresh copies of the CSVs)",
    )
    args = parser.parse_args(argv)

    if hint := not_unpacked(args.directory):
        parser.error(hint)
    if not args.directory.is_dir():
        parser.error(f"{args.directory} is not a directory")
    reference_dirs = [
        str(d) for d in (args.reference_dir or [Path("data/koi"), Path("data/toi")])
    ]
    if args.overwrite:
        (args.directory / DONE_LIST).unlink(missing_ok=True)
    done = _read_done(args.directory)
    cache_dir = args.cache_dir or lightcurve_cache_dir()
    folds, skipped = split_into_folds(args.directory, max(1, args.workers))
    folds = [fold for fold in folds if fold]
    print(f"{sum(len(f) for f in folds)} stars in {len(folds)} fold(s)", flush=True)
    for name in skipped:
        print(f"Skipping {name}: no KIC/EPIC/TIC id in the file name")

    cache_arg = str(cache_dir) if cache_dir is not None else None
    summaries = []
    with ProcessPoolExecutor(max_workers=len(folds) or 1) as pool:
        futures = [
            pool.submit(
                process_fold, fold, cache_arg, reference_dirs, args.author, done,
                f"fold {i}",
            )
            for i, fold in enumerate(folds, start=1)
        ]
        for future in as_completed(futures):
            summaries.append(future.result())

    failed = [item for s in summaries for item in s["failed"]]
    print(
        f"\nChanged {sum(s['rows'] for s in summaries)} rows in "
        f"{sum(len(s['files']) for s in summaries)} CSVs "
        f"({sum(s['skipped'] for s in summaries)} empty or already done, "
        f"{len(failed)} failures)."
    )
    for item in failed:
        print(f"  FAILED {item}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
