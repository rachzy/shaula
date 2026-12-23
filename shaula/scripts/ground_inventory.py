"""Metadata-only inventory of admissible TESS light curves."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from astroquery.mast import Observations

from shaula.holdout import HOLDOUT_PATH, HoldoutGuard
from shaula.scripts.ground_pilot import pool

ROOT = Path("experiments/ground_full_20261223")
BATCH = "ground-tess-20261223"


def sources():
    frame = pool(HoldoutGuard(HOLDOUT_PATH))
    return frame[frame.star.str.startswith("TIC")].sort_values(["star", "source_file", "row"])


def query(task):
    path, ids = task
    if path.exists():
        return
    for attempt in range(4):
        try:
            table = Observations.query_criteria(
                target_name=ids,
                dataproduct_type="timeseries",
                provenance_name=["SPOC", "TESS-SPOC", "QLP"],
            )
            data = table[
                "target_name",
                "obs_collection",
                "provenance_name",
                "t_exptime",
                "obs_id",
                "obsid",
                "sequence_number",
                "dataURL",
            ].to_pandas()
            data.to_csv(path, index=False)
            print(path.name, len(data), flush=True)
            return
        except Exception as e:
            print(path.name, str(e)[:140], flush=True)
            if attempt == 3:
                raise
            time.sleep(3 * (1 + attempt))


def inventory(cache):
    rows = sources()
    print(len(rows), rows.candidate_label.value_counts(), rows.star.nunique(), flush=True)
    ids = rows.star.unique().tolist()
    with ThreadPoolExecutor(13) as pool:
        list(
            pool.map(
                query,
                [
                    (cache / f"{i}.csv", [k[3:] for k in ids[i : i + 60]])
                    for i in range(0, len(ids), 60)
                ],
            )
        )


def select(table, rows):
    d = table[table.dataURL.str.endswith(("_lc.fits", "_llc.fits"), na=False)].copy()
    d["star"] = "TIC" + d.target_name.astype(str)
    d = d[
        d.star.isin(rows.star)
        & (
            ((d.provenance_name == "SPOC") & (d.t_exptime == 120))
            | (d.provenance_name.isin(["TESS-SPOC", "QLP"]) & (d.t_exptime == 200))
        )
    ].copy()
    d["priority"] = d.provenance_name.map({"SPOC": 0, "TESS-SPOC": 1, "QLP": 2})
    d = d[d.priority == d.groupby("star").priority.transform("min")]
    d = d.sort_values(["star", "sequence_number", "obs_id"]).drop_duplicates(
        ["star", "sequence_number"], keep="last"
    )
    return d[["star", "sequence_number", "provenance_name", "t_exptime", "obs_id", "dataURL"]]


def prepare(cache):
    rows = sources()
    table = pd.concat(pd.read_csv(cache / f"{i}.csv") for i in range(0, rows.star.nunique(), 60))
    products = select(table, rows)
    cohort = rows[rows.star.isin(products.star)].reset_index(drop=True)
    print("Before", len(rows), rows.star.nunique(), "After", cohort.star.nunique(), len(cohort))
    print(cohort.candidate_label.value_counts())
    print(products.groupby("provenance_name").star.agg(["nunique", "size"]))
    print(
        cohort.merge(products[["star", "provenance_name"]].drop_duplicates())
        .groupby(["provenance_name", "candidate_label"])
        .size()
    )
    print("Missing depth", sum(~cohort.depth_mean_per_transit.gt(0).fillna(False)))
    print(products.groupby("provenance_name").dataURL.first().to_list())
    print("nulls", cohort[["period_days", "t0", "duration_days"]].isna().sum())
    ROOT.mkdir(parents=True, exist_ok=True)
    products.to_csv(ROOT / "products.csv", index=False)
    cohort.to_csv(ROOT / "sources.csv", index=False)


if __name__ == "__main__":
    import sys

    inventory(Path(sys.argv[1]))
    prepare(Path(sys.argv[1]))
