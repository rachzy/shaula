#!/usr/bin/env python3
"""Add the neighbour blend columns to every feature CSV in one or more directories.

For each star (from the file name, ``KIC<id>_...``/``TIC<id>_...``) the TESS
Input Catalog cone around it is fetched once from MAST and cached as
``<cache>/<STAR>-tic.csv`` (default ``data/neighbours``). Every row then gets
``utils.neighbours.NEIGHBOUR_COLUMNS`` from its own ``depth_mean_per_transit``:
the smallest eclipse depth a catalogued neighbour would need to make the dip,
its separation, and the neighbour count. Columns go right after ``crowdsap``
(appended when it is missing) and are recomputed in place when present; every
other cell is kept byte-for-byte. Empty CSVs are skipped. A star with no TIC
counterpart gets the columns as NaN.

Kepler targets are found in the TIC by their ``KIC`` cross-identification,
or, when the TIC lacks it, as the nearest TIC star (within 2") to the position
of their MAST light-curve products. No query needs MAST's name resolver.

Usage (from the repo root)::

    python -m shaula.scripts.add_neighbour_depth data/extracted data/extracted/tess-train-20261110
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ..data_store import not_unpacked
from ..utils.neighbours import NEIGHBOUR_COLUMNS, NEIGHBOUR_RADIUS_ARCSEC, neighbour_features
from .add_stellar_density import MISSION_BY_PREFIX, star_of

ANCHOR_COLUMN = "crowdsap"
CACHE_COLUMNS = [
    "ID", "ra", "dec", "Tmag", "GAIAmag", "dstArcSec", "disposition", "objType", "GAIA", "KIC",
]
QUERY_RADIUS_ARCSEC = max(NEIGHBOUR_RADIUS_ARCSEC.values())
THREADS = 3
POSITION_MATCH_ARCSEC = 2.0


def cache_path(cache_dir: Path, prefix: str, number: int) -> Path:
    return cache_dir / f"{prefix}{number}-tic.csv"


def fetch_cone(prefix: str, number: int) -> pd.DataFrame:
    """The TIC cone around one star, with ``is_target`` marking the star."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Catalogs

    if prefix == "TIC":
        target = Catalogs.query_criteria(catalog="Tic", ID=int(number))
    elif prefix in ("KIC", "EPIC"):
        target = (
            Catalogs.query_criteria(catalog="Tic", KIC=str(number))
            if prefix == "KIC"
            else []
        )
    else:
        raise ValueError(f"no TIC cross-match for {prefix}")
    if len(target):
        target = target.to_pandas()
        # A KIC can map to a split entry; the one with a Gaia id is the star.
        target = target.sort_values("GAIA", na_position="last").iloc[0]
        centre = SkyCoord(float(target["ra"]), float(target["dec"]), unit="deg")
        target_id = str(target["ID"])
    elif prefix == "TIC":
        raise LookupError(f"{prefix} {number} not in the TIC")
    else:
        # Some KIC stars carry no KIC cross-id in the TIC: take the position
        # from the MAST light-curve products and the nearest TIC star to it.
        centre = _product_position(prefix, number)
        target_id = None
    cone = Catalogs.query_region(centre, radius=QUERY_RADIUS_ARCSEC * u.arcsec, catalog="TIC")
    cone = cone.to_pandas()
    if target_id is None:
        nearest = cone.sort_values("dstArcSec").iloc[0]
        if float(nearest["dstArcSec"]) > POSITION_MATCH_ARCSEC:
            raise LookupError(f"{prefix} {number}: no TIC star within {POSITION_MATCH_ARCSEC}\"")
        target_id = str(nearest["ID"])
    for column in CACHE_COLUMNS:
        if column not in cone.columns:
            cone[column] = pd.NA
    cone = cone[CACHE_COLUMNS].copy()
    cone["is_target"] = cone["ID"].astype(str) == target_id
    if not cone["is_target"].any():
        raise LookupError(f"{prefix} {number}: target missing from its own cone")
    return cone.sort_values("dstArcSec").reset_index(drop=True)


def _product_position(prefix: str, number: int):
    """The target position recorded with its MAST light-curve products."""
    import lightkurve as lk
    from astropy.coordinates import SkyCoord

    mission = MISSION_BY_PREFIX[prefix]
    result = lk.search_lightcurve.__wrapped__(f"{prefix} {number}", mission=mission)
    if len(result) == 0:
        raise LookupError(f"{prefix} {number}: no light curves at MAST")
    table = result.table
    return SkyCoord(float(table["s_ra"][0]), float(table["s_dec"][0]), unit="deg")


def load_or_fetch(cache_dir: Path, prefix: str, number: int) -> pd.DataFrame:
    path = cache_path(cache_dir, prefix, number)
    if path.is_file():
        return pd.read_csv(path)
    error = None
    for attempt in range(4):
        try:
            cone = fetch_cone(prefix, number)
            break
        except LookupError:
            raise
        except Exception as exc:  # network: retry with backoff
            error = exc
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"{prefix} {number}: {error!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    cone.to_csv(path, index=False)
    return cone


def fill_csv(path: Path, cone: pd.DataFrame, mission: str) -> int:
    """Write the neighbour columns into one CSV; return its row count."""
    df = pd.read_csv(path, float_precision="round_trip")
    if df.empty:
        return 0
    target_id = (
        cone.loc[cone["is_target"].astype(bool), "ID"].iloc[0] if cone is not None else None
    )
    values = [
        neighbour_features(depth, target_id, cone, mission)
        for depth in df.get("depth_mean_per_transit", pd.Series([float("nan")] * len(df)))
    ]
    df = df.drop(columns=[c for c in NEIGHBOUR_COLUMNS if c in df.columns])
    position = (
        df.columns.get_loc(ANCHOR_COLUMN) + 1 if ANCHOR_COLUMN in df.columns else len(df.columns)
    )
    for offset, column in enumerate(NEIGHBOUR_COLUMNS):
        series = pd.Series([v[column] for v in values])
        if column == "n_neighbours":
            series = series.astype("Int64")
        df.insert(position + offset, column, series)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            df.to_csv(handle, index=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return len(df)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/neighbours"))
    args = parser.parse_args(argv)

    by_star: dict[tuple[str, int], list[Path]] = {}
    for directory in args.directories:
        if hint := not_unpacked(directory):
            parser.error(hint)
        if not directory.is_dir():
            parser.error(f"{directory} is not a directory")
        for path in sorted(directory.glob("*.csv")):
            star = star_of(path)
            if star is not None and path.stat().st_size >= 5:
                by_star.setdefault(star, []).append(path)
    print(f"{len(by_star)} stars, {sum(map(len, by_star.values()))} CSVs", flush=True)

    def one(item):
        (prefix, number), paths = item
        try:
            try:
                cone = load_or_fetch(args.cache_dir, prefix, number)
                note = None
            except LookupError as exc:
                # No TIC counterpart: the columns are written as NaN, so
                # every CSV carries them.
                cone, note = None, f"{prefix}{number}: NaN, {exc}"
            rows = sum(fill_csv(p, cone, MISSION_BY_PREFIX[prefix]) for p in paths)
            if note:
                print(note, flush=True)
            return None, rows
        except Exception as exc:
            return f"{prefix}{number}: {exc!r}", 0

    failed, rows = [], 0
    with ThreadPoolExecutor(THREADS) as pool:
        for count, (error, n) in enumerate(pool.map(one, sorted(by_star.items())), start=1):
            rows += n
            if error:
                failed.append(error)
                print(f"FAILED {error}", flush=True)
            if count % 100 == 0:
                print(f"{count}/{len(by_star)} stars", flush=True)
    print(f"\nFilled {rows} rows; {len(failed)} stars failed.")
    for item in failed:
        print(f"  FAILED {item}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
