"""Refresh the TIC crosswalk on request, then audit without changing the store."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from ..data_store import STORE_DIR
from ..holdout import CROSS_IDS, HOLDOUT_PATH, REPO_ROOT, aliases, star_key
from .add_neighbour_depth import POSITION_MATCH_ARCSEC, fetch_cone
from .get_literature_data import TAP_SYNC_URL


def inventory():
    files = pd.read_parquet(STORE_DIR / "files", columns=["path", "batch", "kind"])
    batches = defaultdict(set)
    for row in files.itertuples():
        if row.kind in {"features", "empty"}:
            batches[star_key(Path(row.path).name.split("_")[0])].add(row.batch)
    for row in pd.read_parquet(STORE_DIR / "features", columns=["star", "batch"]).itertuples():
        batches[star_key(row.star)].add(row.batch)
    for path in (STORE_DIR / "references").glob("*.parquet"):
        for star in pd.read_parquet(path, columns=["star"]).star.unique():
            if star_key(star) not in batches:
                batches[star_key(star)].add("reference only")
    return batches


def tic_rows(key, numbers):
    from astroquery.mast import Catalogs

    numbers = sorted(set(numbers))
    for i in range(0, len(numbers), 150):
        values = numbers[i : i + 150]
        if key == "KIC":
            values = list(map(str, values))
        table = Catalogs.query_criteria(catalog="Tic", **{key: values})
        if len(table):
            frame = table.to_pandas().astype(object)
            yield from frame.where(frame.notna(), "").to_dict("records")


def k2_targets():
    from io import BytesIO

    import requests

    query = "select distinct epic_number,tm_name,ra,dec from k2targets"
    response = requests.get(TAP_SYNC_URL, params={"query": query, "format": "csv"}, timeout=180)
    response.raise_for_status()
    return pd.read_csv(BytesIO(response.content), dtype=str)


def epic_map(k2, catalog):
    """Prefer shared 2MASS identifiers. Only fall back when a name is missing."""
    from astropy.coordinates import SkyCoord

    names = defaultdict(set)
    for row in k2.dropna(subset=["tm_name"]).itertuples():
        names[row.tm_name.removeprefix("2MASS J")].add(row.epic_number)
    targets = k2.dropna(subset=["ra", "dec"]).drop_duplicates("epic_number")
    sky = SkyCoord(targets.ra.astype(float), targets.dec.astype(float), unit="deg")
    ids = list(catalog)
    points = SkyCoord(
        [float(catalog[t]["ra"]) for t in ids], [float(catalog[t]["dec"]) for t in ids], unit="deg"
    )
    near, dist, _ = points.match_to_catalog_sky(sky)
    second = points.match_to_catalog_sky(sky, nthneighbor=2)[1]
    result = {}
    for i, tid in enumerate(ids):
        name = catalog[tid]["TWOMASS"]
        other = targets.iloc[near[i]]
        if name and name in names:
            result[tid] = (sorted(names[name], key=int, reverse=True), "2MASS")
        elif (not name or pd.isna(other.tm_name)) and (
            dist[i].arcsec <= POSITION_MATCH_ARCSEC < second[i].arcsec
        ):
            result[tid] = ([other.epic_number], "position")
    return result


def refresh(stars):
    k2 = k2_targets()
    tids = {int(s[3:]) for s in stars if s.startswith("TIC")}
    kids = {int(s[3:]) for s in stars if s.startswith("KIC")}
    for star in stars:
        if star.startswith("EPIC"):
            try:
                cone = fetch_cone("EPIC", int(star[4:]))
            except LookupError:
                continue
            tids.add(int(cone.loc[cone.is_target, "ID"].iloc[0]))
    catalog = {}
    matches = defaultdict(set)
    for row in tic_rows("KIC", kids):
        tic = int(row["ID"])
        matches[int(row["KIC"])].add(tic)
        catalog[tic] = row
    provenance = {}
    for kid in kids - matches.keys():
        try:
            cone = fetch_cone("KIC", kid)
        except LookupError:
            continue
        tic = int(cone.loc[cone.is_target, "ID"].iloc[0])
        matches[kid].add(tic)
        provenance[kid] = "MAST position within 2 arcsec"
        tids.add(tic)
    for row in tic_rows("ID", tids):
        catalog[int(row["ID"])] = row
    duplicates = {
        tid: int(row["duplicate_id"])
        for tid, row in catalog.items()
        if row["disposition"] == "DUPLICATE" and row["duplicate_id"]
    }
    for row in tic_rows("ID", set(duplicates.values()) - catalog.keys()):
        catalog[int(row["ID"])] = row
    epic = epic_map(k2, catalog)
    by_epic = defaultdict(set)
    for tid, (numbers, _) in epic.items():
        for number in numbers:
            by_epic[number].add(duplicates.get(tid, tid))
    rows = []
    for star in sorted(stars):
        if star.startswith("KIC"):
            choices = matches[int(star[3:])]
        elif star.startswith("TIC"):
            choices = {int(star[3:])}
        else:
            choices = by_epic[star[4:]]
        if len(choices) != 1:
            rows.append((star, "", "", "", "", "unresolved: ambiguous or absent TIC"))
            continue
        raw = next(iter(choices))
        tid = duplicates.get(raw, raw)
        record = catalog.get(tid)
        if not record or record["disposition"] in {"ARTIFACT", "DUPLICATE"}:
            rows.append(
                (
                    star,
                    "",
                    "",
                    "",
                    "",
                    "unresolved: " + (record["disposition"] if record else "absent TIC"),
                )
            )
            continue
        source = "MAST TIC"
        if star.startswith("KIC"):
            source = provenance.get(int(star[3:]), source)
        if tid != raw:
            source += " duplicate_id"
        kic = int(record["KIC"]) if record["KIC"] else ""
        if not kic and star.startswith("KIC"):
            kic = int(star[3:])
        numbers, method = epic.get(tid, ([], ""))
        if method:
            source += "; K2 " + method
        if len(numbers) > 2:
            raise ValueError(f"More than two EPIC aliases for {star}")
        rows.append((star, tid, kic, *[*numbers, "", ""][:2], source))
    pd.DataFrame(
        rows, columns=["star", "tic_id", "kic_id", "epic_id", "epic_alt", "source"]
    ).to_csv(CROSS_IDS, index=False)


def report(batches, held):
    groups = aliases()
    cache = pd.read_csv(CROSS_IDS, dtype=str, keep_default_na=False).set_index("star")
    stars = set(batches) | set(held.star)
    missing = stars - set(cache.index)
    if missing or cache.index.has_duplicates:
        raise ValueError(f"Refresh the crosswalk: {len(missing)} missing IDs or duplicate keys")
    unresolved = sorted(stars - groups.keys())
    lines = [
        "# Physical-star audit",
        "",
        "Run `python -m shaula.scripts.audit_cross_ids` for an offline audit or add "
        "`--refresh` to query MAST and the NASA Exoplanet Archive first.",
        "",
        f"The store contains {len(batches)} identifiers including empty and inverted searches. "
        f"The holdout list contains {len(held)} entries. Of {len(stars)} distinct input IDs, "
        f"{len(unresolved)} are unresolved.",
        "",
        "## Training and holdout overlap",
        "",
    ]
    overlap = {
        groups.get(s, frozenset([s]))
        for s in held.star
        if groups.get(s, frozenset([s])) & batches.keys()
    }
    lines.extend([f"{len(overlap)} distinct physical stars across all holdout sets.", ""])
    for name, frame in held.groupby("holdout_set"):
        hits = []
        seen = set()
        for star in sorted(frame.star):
            group = groups.get(star, frozenset([star]))
            for alias in sorted(group & batches.keys()):
                seen.add(group)
                hits.append(f"| {star} | {alias} | {', '.join(sorted(batches[alias]))} |")
        lines.extend([f"### {name} ({len(seen)} physical stars)", ""])
        if hits:
            lines.extend(["| Holdout | Store | Batches |", "|---|---|---|", *hits, ""])
    feature_ids = set(pd.read_parquet(STORE_DIR / "features", columns=["star"]).star)
    duplicates = []
    with_rows = 0
    for group in sorted(set(groups.values()), key=min):
        keys = sorted(group & batches.keys())
        if len(keys) > 1:
            with_rows += len(group & feature_ids) > 1
            labels = []
            for star in keys:
                suffix = "" if star in feature_ids else ", empty"
                labels.append(f"{star} ({', '.join(sorted(batches[star]))}{suffix})")
            duplicates.append("- " + " and ".join(labels))
    lines.extend(
        [
            f"## Multiple training IDs ({len(duplicates)} physical stars)",
            "",
            f"{with_rows} have feature rows under multiple IDs. Empty searches also count "
            "toward store coverage but cannot contribute feature rows to different folds.",
            "",
            *duplicates,
            "",
            "## Unresolved IDs",
            "",
            f"Store IDs {len(set(unresolved) & batches.keys())}, "
            f"holdout IDs {len(set(unresolved) & set(held.star))}.",
            "",
        ]
    )
    for star in unresolved:
        origin = ", ".join(sorted(batches.get(star, ()))) or ", ".join(
            held[held.star == star].holdout_set
        )
        lines.append(f"- {star} ({origin}) — {cache.at[star, 'source']}")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Group folds by connected components of `data/stars/cross_ids.csv`. "
            "Each row joins the input star to its TIC, KIC, EPIC and optional second EPIC. "
            "Read IDs as strings. Duplicate TIC entries follow the catalogue duplicate_id only for "
            "DUPLICATE records. KIC lookups without a direct TIC link use the existing MAST "
            "product-position fallback within two arcseconds. ARTIFACT records are unresolved.",
            "",
            "EPIC coverage is limited to the NASA Exoplanet Archive K2 targets table. "
            "Match by 2MASS ID or, when absent, a unique K2 target within two arcseconds. "
            "Blank fields indicate no known alias. Unresolved stars still match "
            "their exact ID and emit a warning. Counts are lower bounds.",
            "",
            "## Decision on 2026-12-23",
            "",
            "Henrique retained the 15 existing overlaps in training. Fang excludes the "
            "corresponding physical stars from blind and Gate 5 grading. Only the exact "
            "holdout ID, store ID and set combinations in "
            "[the exception list](../data/targets/holdout_seen_overlaps.csv) may pass "
            "training pack. Both samplers still exclude every alias. Regenerating this "
            "audit never grants new exceptions.",
            "",
            "The 22 physical stars with multiple feature-bearing IDs remain unchanged. "
            "Fang groups their aliases in the same fold.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    batches = inventory()
    held = pd.read_csv(HOLDOUT_PATH)
    held.star = held.star.map(star_key)
    if args.refresh:
        refresh(set(batches) | set(held.star))
    (REPO_ROOT / "docs/cross_id_audit.md").write_text(report(batches, held))


if __name__ == "__main__":
    main()
