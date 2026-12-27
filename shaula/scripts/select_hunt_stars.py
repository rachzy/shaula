"""Select and reserve the 20261227 TESS pilot before downloading light curves."""

import argparse
import json
import re
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

from shaula.holdout import HOLDOUT_PATH, HoldoutGuard, star_key

ROOT = Path("data/hunt/hunt-20261227")
CAT = ROOT / "catalogues"
SEED = 20261227


def positions(tic):
    """Propagate J2000 positions, preferring the original TIC coordinates."""
    result = tic.rename(columns={"ID": "tic_id"}).copy()
    for name in ("RA_orig", "Dec_orig", "pmRA", "pmDEC"):
        if name not in result:
            result[name] = np.nan
    original = result.RA_orig.notna() & result.Dec_orig.notna()
    start = SkyCoord(result.ra, result.dec, unit="deg")
    moved = start.spherical_offsets_by(
        result.pmRA.fillna(0).to_numpy() * 15.5 / 3600000 * u.deg,
        result.pmDEC.fillna(0).to_numpy() * 15.5 / 3600000 * u.deg,
    )
    result["ra"] = np.where(original, result.RA_orig, moved.ra.deg)
    result["dec"] = np.where(original, result.Dec_orig, moved.dec.deg)
    if {"RA_orig", "Dec_orig", "pmRA", "pmDEC"} <= set(tic):
        unknown = ~original & (result.pmRA.isna() | result.pmDEC.isna())
        result.loc[unknown, ["ra", "dec"]] = np.nan
    return result


def near(stars, references, radius):
    refs = references.dropna(subset=["ra", "dec"])
    if stars.empty or refs.empty:
        return np.zeros(len(stars), dtype=bool)
    sky = SkyCoord(stars.ra, stars.dec, unit="deg")
    _, sep, _ = sky.match_to_catalog_sky(SkyCoord(refs.ra, refs.dec, unit="deg"))
    return sep.arcsec <= radius + 1e-9


def designation(value):
    return (
        f"TIC{int(value)}"
        if isinstance(value, (float, int)) or str(value).isdigit()
        else star_key(value)
    )


def eligible(tic, n_sectors, known, blocked, *, minimum=5, magnitude=12.0, counts=None):
    """n_sectors is indexed by numeric TIC id. Reference positions are at 2015.5."""
    pool = positions(tic)
    j2000 = tic[["ra", "dec"]]
    pool["tic_id"] = pool.tic_id.astype(int)
    pool["n_sectors"] = pool.tic_id.map(n_sectors)

    def keep(rule, mask):
        nonlocal pool
        pool = pool.loc[mask]
        if counts is not None:
            counts[rule] = len(pool)

    keep(f"At least {minimum} sectors", pool.n_sectors >= minimum)
    keep("Dwarf", pool.lumclass == "DWARF")
    keep("log g >= 4.1", pool.logg >= 4.1)
    keep("Radius <= 1.1", pool.rad <= 1.1)
    keep(f"Tmag <= {magnitude:g}", pool.Tmag <= magnitude)
    keep("Contamination <= 0.1", pool.contratio <= 0.1)
    keep("Position available", pool.ra.notna() & pool.dec.notna())
    keep("No listed ID", ~pool.tic_id.isin(known.tic_id.dropna().astype(int)))
    # VSX has no proper motions. Compare both sides at J2000 instead.
    if "source" in known:
        vsx = known[known.source == "vsx"]
        known = known[known.source != "vsx"]
        keep(
            "No VSX binary within 42 arcsec",
            ~near(j2000.loc[pool.index], vsx[vsx.kind == "binary"], 42),
        )
        keep("No VSX variable within 2 arcsec", ~near(j2000.loc[pool.index], vsx, 2))
    variables = known.kind == "variable"
    keep("No listed signal within 42 arcsec", ~near(pool, known[~variables], 42))
    if variables.any():
        keep("No variable within 2 arcsec", ~near(pool, known[variables], 2))
    guard = HoldoutGuard(extra=blocked.tic_id.dropna().map(designation))
    matched = pool.tic_id.map(designation).isin(guard.blocked)
    if "KIC" in pool:
        kic = "KIC" + pool.KIC.astype("Int64").astype("string")
        matched |= kic.isin(guard.blocked)
    keep("No blocked aliases", ~matched)
    keep("No blocked star within 21 arcsec", ~near(pool, blocked, 21))
    return pool.sort_values("tic_id").reset_index(drop=True)


def draw(pool, n=300, seed=SEED):
    rng = np.random.default_rng(seed)
    sample = pool.sample(n=min(n, len(pool)), random_state=rng, ignore_index=True)
    fake = rng.permutation(["clear"] * 20 + ["weak"] * 10).tolist()
    return pd.DataFrame(
        {
            "order": np.arange(1, len(sample) + 1),
            "target": "TIC " + sample.tic_id.astype(str),
            "mission": "TESS",
            "group": ROOT.name,
            "n_sectors": sample.n_sectors.astype(int),
            "fake": (fake + [""] * len(sample))[: len(sample)],
        }
    )


def sector_counts(folder):
    lists = {}
    for path in sorted(folder.glob("all_targets_S*.csv")):
        sector = int(path.stem.split("_S")[1].split("_")[0])
        table = pd.read_csv(path, comment="#", skipinitialspace=True)
        ids = table["TICID"].astype(int).drop_duplicates()
        if ids.empty or sector in lists:
            raise ValueError(f"Invalid sector list {path}")
        lists[sector] = ids
    return pd.concat(lists.values()).value_counts().sort_index().rename("n_sectors")


def choose_pool(tic, sectors, known, blocked):
    trials = []
    for minimum, magnitude in [(5, 12), (4, 12), (3, 12), (3, 12.5)]:
        counts = {}
        pool = eligible(
            tic, sectors, known, blocked, minimum=minimum, magnitude=magnitude, counts=counts
        )
        trials.append(counts)
        if len(pool) >= 300:
            break
    return pool, trials


def reserve(targets, path):
    held = pd.read_csv(path)
    existing = held.loc[held.holdout_set == ROOT.name, "star"]
    stars = targets.target.map(star_key)
    if not existing.empty:
        if existing.tolist() != stars.tolist():
            raise ValueError("Reservation disagrees with the draw")
        return
    if stars.duplicated().any() or stars.isin(held.star).any():
        raise ValueError("Duplicate reservation")
    with path.open("a") as stream:
        for star in stars:
            stream.write(f"{star},{ROOT.name}\n")


def vsx_kind(types):
    """Count eclipsing classifications even in uncertain or mixed VSX types."""
    eclipsing = re.search(r"(?:^|[|+/ ])E(?:A|B|W|P|C|D)?(?:$|[:|+/ ])", str(types))
    return "binary" if eclipsing else "variable"


def blocked_positions(tic, keys, extra):
    from shaula.holdout import aliases

    groups = aliases()
    ids = {int(k[3:]) for k in keys if k.startswith("TIC")}
    matched = positions(tic[tic.tic_id.isin(ids)])[["tic_id", "ra", "dec"]]
    matched["tic_id"] = matched.tic_id.map(designation)
    result = pd.concat([matched, extra], ignore_index=True)
    resolved = set(result.dropna(subset=["ra", "dec"]).tic_id)
    unresolved = {k for k in keys if not resolved.intersection(groups.get(k, (k,)))}
    if unresolved:
        raise ValueError(f"Missing positions for {sorted(unresolved)}")
    return result


def freeze(pool, root=ROOT):
    """Save one reproducible draw. A restart must read the existing list."""
    if (root / "targets.csv").exists():
        raise FileExistsError("The hunt already has a draw")
    pool.to_csv(root / "pool.csv", index=False)
    targets = draw(pool)
    targets.to_csv(root / "targets.csv", index=False, mode="x")
    return targets


def cached(number, root=ROOT):
    """Reject incomplete cones and empty or misidentified Lesath replies."""
    cone = root / "cones" / f"TIC{number}-tic.csv"
    entry = root / "lesath-cache" / "tic" / f"{number}.json"
    if not cone.exists() or not entry.exists():
        return False
    data = json.loads(entry.read_text())
    table = pd.read_csv(cone)
    return (
        data["ID"] == number
        and len(data["place"]) == 3
        and np.isfinite(data["place"]).all()
        and table.loc[table.is_target, "ID"].tolist() == [number]
    )


def check_coverage(sectors, tic, minimum):
    if not set(sectors[sectors >= minimum].index) <= set(tic.tic_id):
        raise ValueError("Incomplete TIC snapshot")


def select():
    """Run against dated snapshots in catalogues, without live catalogue lookups."""
    sectors = sector_counts(CAT / "mit-20261227")
    tic = pd.read_csv(CAT / "tic-20261227.csv", dtype={"GAIA": str})
    known = pd.read_csv(CAT / "known-20261227.csv")
    blocked = pd.read_csv(CAT / "blocked-20261227.csv")
    if tic.tic_id.duplicated().any() or blocked.empty or known.empty:
        raise ValueError("Check the input catalogues")
    pool, trials = choose_pool(tic, sectors, known, blocked)
    check_coverage(sectors, tic, [5, 4, 3, 3][len(trials) - 1])
    targets = freeze(pool)
    lines = ["# TESS hunt selection, 2026-12-27", "", f"MIT lists cover {len(sectors):,} TIC IDs."]
    for trial in trials:
        lines.extend(["", "| Rule | Stars remaining |", "|---|---:|"])
        lines.extend(f"| {rule} | {count:,} |" for rule, count in trial.items())
    lines.extend(
        [
            "",
            f"Selected {len(targets)} without replacement with seed {SEED}.",
            "The input pool is sorted by TIC ID before sampling. The first 30",
            "positions have a seeded shuffle of 20 clear and 10 weak injections.",
        ]
    )
    (ROOT / "SELECTION.md").write_text("\n".join(lines) + "\n")
    print(trials, len(targets))


def prefetch_cone(number, root=ROOT):
    from shaula.scripts.add_neighbour_depth import load_or_fetch

    cone = load_or_fetch(root / "cones", "TIC", number)
    cone = cone.astype({"ID": "int64"})
    if cone.loc[cone.is_target, "ID"].tolist() != [number]:
        raise ValueError(f"Wrong target in TIC{number} cone")
    return cone


def reserve_cached(root=ROOT, path=HOLDOUT_PATH):
    targets = pd.read_csv(root / "targets.csv")
    missing = [star for star in targets.target if not cached(int(star.split()[1]), root)]
    if missing:
        raise ValueError(f"Incomplete cache for {len(missing)} targets including {missing[0]}")
    reserve(targets, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve", action="store_true", help="Verify caches and reserve the draw")
    if parser.parse_args().reserve:
        reserve_cached()
    else:
        select()
