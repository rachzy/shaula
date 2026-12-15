#!/usr/bin/env python3
"""Write one row per star with Gaia DR3 binarity indicators: ``data/stars/gaia_binarity.csv``.

Star values stay out of the per-candidate rows (Henrique, 2026-10-25), so these
live in their own table, which a consumer joins on ``star`` (the ``KIC<id>`` /
``TIC<id>`` prefix of the feature CSV names).

The target's Gaia DR2 ``source_id`` comes from the cached TIC cones that
``add_neighbour_depth`` writes (``data/neighbours/<STAR>-tic.csv``; TIC v8.2 is
DR2-based). DR2 ids are matched to DR3 through ``gaiadr3.dr2_neighbourhood``,
keeping the DR3 source with the smallest magnitude difference, then the
smallest angular distance. Columns:

``gaia_dr3_source_id``
``ruwe``: renormalised unit weight error; above ~1.4 the astrometry does not
    fit a single star, often an unresolved binary.
``non_single_star``: DR3 bit flag (1 astrometric, 2 spectroscopic, 4 eclipsing
    binary solution); 0 for none.
``ipd_frac_multi_peak``: % of scans whose image shows more than one peak, a
    resolved close companion.
``phot_g_mean_mag``

Stars with no Gaia id or no DR3 match get empty values.

Usage (from the repo root)::

    python -m shaula.scripts.gaia_binarity \\
        [--neighbours data/neighbours] [--out data/stars/gaia_binarity.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

CHUNK = 400
COLUMNS = [
    "star",
    "tic_id",
    "gaia_dr2_source_id",
    "gaia_dr3_source_id",
    "ruwe",
    "non_single_star",
    "ipd_frac_multi_peak",
    "phot_g_mean_mag",
]


def targets(neighbour_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(neighbour_dir.glob("*-tic.csv")):
        cone = pd.read_csv(path, dtype={"GAIA": "Int64"})
        target = cone[cone["is_target"].astype(bool)]
        if target.empty:
            continue
        rows.append(
            {
                "star": path.name.removesuffix("-tic.csv"),
                "tic_id": int(target["ID"].iloc[0]),
                "gaia_dr2_source_id": target["GAIA"].iloc[0],
            }
        )
    return pd.DataFrame(rows)


def query_dr3(dr2_ids: list[int]) -> pd.DataFrame:
    from astroquery.gaia import Gaia

    frames = []
    for start in range(0, len(dr2_ids), CHUNK):
        chunk = ",".join(str(i) for i in dr2_ids[start : start + CHUNK])
        job = Gaia.launch_job(
            "SELECT n.dr2_source_id, n.dr3_source_id, n.angular_distance, n.magnitude_difference,"
            " g.ruwe, g.non_single_star, g.ipd_frac_multi_peak, g.phot_g_mean_mag"
            " FROM gaiadr3.dr2_neighbourhood AS n"
            " JOIN gaiadr3.gaia_source AS g ON g.source_id = n.dr3_source_id"
            f" WHERE n.dr2_source_id IN ({chunk})"
        )
        frames.append(job.get_results().to_pandas())
    if not frames:
        return pd.DataFrame()
    found = pd.concat(frames, ignore_index=True)
    found["abs_dmag"] = found["magnitude_difference"].abs()
    found = found.sort_values(["dr2_source_id", "abs_dmag", "angular_distance"])
    return found.drop_duplicates("dr2_source_id")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--neighbours", type=Path, default=Path("data/neighbours"))
    parser.add_argument("--out", type=Path, default=Path("data/stars/gaia_binarity.csv"))
    args = parser.parse_args(argv)

    stars = targets(args.neighbours)
    ids = sorted({int(i) for i in stars["gaia_dr2_source_id"].dropna()})
    print(f"{len(stars)} stars, {len(ids)} with a Gaia DR2 id", flush=True)
    found = query_dr3(ids)
    found = found.rename(
        columns={"dr2_source_id": "gaia_dr2_source_id", "dr3_source_id": "gaia_dr3_source_id"}
    )
    stars["gaia_dr2_source_id"] = stars["gaia_dr2_source_id"].astype("Int64")
    if not found.empty:
        # Int64 before the merge: a float column would round 19-digit ids.
        found["gaia_dr2_source_id"] = found["gaia_dr2_source_id"].astype("Int64")
        found["gaia_dr3_source_id"] = found["gaia_dr3_source_id"].astype("Int64")
        found["non_single_star"] = found["non_single_star"].astype("Int64")
        stars = stars.merge(
            found[[c for c in COLUMNS if c in found.columns and c not in ("star", "tic_id")]],
            on="gaia_dr2_source_id",
            how="left",
        )
    for column in COLUMNS:
        if column not in stars.columns:
            stars[column] = pd.NA
    stars["gaia_dr3_source_id"] = stars["gaia_dr3_source_id"].astype("Int64")
    stars["non_single_star"] = stars["non_single_star"].astype("Int64")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stars[COLUMNS].sort_values("star").to_csv(args.out, index=False)
    matched = stars["ruwe"].notna().sum()
    print(f"Wrote {args.out}: {len(stars)} stars, {matched} with DR3 values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
