"""Prepare only the eligible EPW smoke-test cohort and a small TESS control sample."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from shaula import ground
from shaula.download_and_clean import search_default_product
from shaula.ground_simulation import generator, simulate, template
from shaula.holdout import HOLDOUT_PATH, HoldoutGuard
from shaula.scripts.network import install_default_request_timeout
from shaula.utils.ephemeris import MISSION_TIME_OFFSETS

SEED = 20261223
OUT = Path("experiments/ground_pilot_20261223")
MODEL = "20261223T012708Z-a4e58491"


def allowed(keys, guard):
    return bool(keys) and all(k in guard.groups and k not in guard.blocked for k in keys)


def donors(smoke, guard):
    meta = pd.read_csv(smoke / "targets.csv", keep_default_na=False)
    selected = meta[meta.selected & meta.holdout.eq("")]
    return {
        r.identifier: r.in_train.split()
        for r in selected.itertuples()
        if allowed(r.ids.split() + r.in_train.split(), guard)
    }


def pool(guard):
    allowed_ids = sorted(set(guard.groups) - set(guard.blocked))
    columns = [
        "star",
        "source_file",
        "row",
        "period_days",
        "t0",
        "duration_days",
        "depth_mean_per_transit",
        "candidate_label",
        "matched_target",
        "fp_source",
        "batch",
    ]
    return pd.read_parquet(
        "data/store/features",
        columns=columns,
        filters=[
            ("star", "in", allowed_ids),
            ("inverted", "=", False),
            ("candidate_label", "in", ["CONFIRMED", "FALSE-POSITIVE"]),
        ],
    )


def choose(smoke, guard):
    meta = donors(smoke, guard)
    rows = pool(guard)
    idx = pd.read_csv(smoke / "rows/index.csv")
    selected = []
    for r in idx[idx.kind == "target"].itertuples():
        if r.target not in meta:
            continue
        real = pd.read_csv(smoke / "rows" / r.file).iloc[0]
        matches = rows[
            rows.star.isin(meta[r.target])
            & ((rows.period_days / real.period_days - 1).abs() < 0.01)
        ]
        if matches.empty:
            print("No direct match", r.target)
            continue
        pick = matches.sort_values(["candidate_label", "star", "row"]).iloc[0].copy()
        pick["comparison"] = r.target
        selected.append(pick)
    planets = pd.DataFrame(selected)
    print(planets.groupby(["candidate_label", planets.star.str[:3]]).size())
    tess = rows[rows.star.str.startswith("TIC")]
    print("Full eligible TESS", tess.star.nunique(), len(tess))

    controls = []
    used = set().union(*(guard.groups[s] for s in planets.star))
    for source, n in [("toi:fp", 14), ("unmatched", 18)]:
        candidates = tess[tess.fp_source.eq(source) & tess.candidate_label.eq("FALSE-POSITIVE")]
        candidates = candidates[candidates.depth_mean_per_transit.gt(0)]
        if source == "unmatched":
            candidates = candidates[
                candidates.star.isin({r.star for r in controls} | set(planets.star))
            ]
            controls.extend(r for _, r in candidates.sample(n, random_state=SEED).iterrows())
            continue
        for _, item in candidates.sample(frac=1, random_state=SEED).iterrows():
            if item.star in used:
                continue
            used.update(guard.groups[item.star])
            controls.append(item)
            n -= 1
            if not n:
                break
    result = pd.concat([planets, pd.DataFrame(controls)], ignore_index=True)
    result["mission"] = np.where(result.star.str.startswith("TIC"), "TESS", "Kepler")
    return result


def fetch(job):
    star, mission, cache = job
    path = cache / (star + ".npz")
    if path.exists():
        return
    install_default_request_timeout()
    start = time.monotonic()
    try:
        result, author, _ = search_default_product(star[:3] + " " + star[3:], mission)
        if not len(result):
            raise LookupError(star)
        root = Path(result._default_download_dir()) / "mastDownload"
        files = [
            root / r["obs_collection"] / r["obs_id"] / r["productFilename"] for r in result.table
        ]
        cached = sum(p.stat().st_size for p in files if p.exists())
        if any(
            int(str(name).lower().removeprefix("kplr")) != int(star[3:])
            for name in result.table["target_name"]
        ):
            raise ValueError("MAST search returned a different host")
        curves = result.download_all()
        if len(curves) != len(files):
            raise ValueError("incomplete download")
        lc = (
            curves.stitch()
            .remove_nans()
            .normalize()
            .remove_outliers(sigma_upper=5, sigma_lower=np.inf)
        )
        if int(lc.meta["TICID" if mission == "TESS" else "KEPLERID"]) != int(star[3:]):
            raise ValueError("catalogue mismatch")
        np.savez_compressed(
            path,
            time=lc.time.value,
            flux=lc.flux.value,
            stellar=[float(lc.meta.get(k) or np.nan) for k in ["TEFF", "LOGG", "RADIUS"]],
            seconds=time.monotonic() - start,
            author=author,
            cached=cached,
            products=len(files),
            fits_bytes=sum(p.stat().st_size for p in files),
        )
        print("done", star, len(lc.time), flush=True)
    except Exception as exc:
        print("failed", star, repr(exc), flush=True)


def load_templates(smoke, guard):
    """Use only whitelisted AAVSO files read in Fang's training-host smoke run."""
    allowed_targets = donors(smoke, guard)
    root = smoke / "epw"
    entries = json.loads((root / "exoplanet_watch_results.json").read_text())["targets"]
    targets = ground.epw_targets(
        {"targets": [e for e in entries if e["identifier"] in allowed_targets]}
    )
    ephem = {t.identifier: t.ephemeris for t in targets}
    log = pd.read_csv(smoke / "rows/nights.csv", dtype={"night": str})
    counts = (
        log[log.target.isin(allowed_targets) & log.role.eq("qualifying")].groupby("target").size()
    )
    draws = []
    for r in log.itertuples():
        if r.target not in allowed_targets:
            continue
        path = ground.night_path(root, r.target, r.night)
        if hashlib.sha256(path.read_bytes()).hexdigest() != r.sha256:
            raise ValueError(path)
        n = ground.read_epw_night(path, r.night)
        draw = template(r.target, n, ephem[r.target])
        if draw is not None:
            draws.append(draw)
    print(
        "Allowed donors",
        len(allowed_targets),
        "usable nights",
        len(draws),
        "positive counts",
        len(counts),
    )
    return draws, counts.tolist()


def add_depth(sample, *, allow_missing=False):
    refs = pd.read_parquet(
        "data/store/references/toi.parquet", filters=[("star", "in", list(sample.star.unique()))]
    )
    depth = {(r.star, r.target): r.depth_mean_per_transit for r in refs.itertuples()}
    for star in sample.loc[sample.mission == "Kepler", "star"]:
        for r in pd.read_csv(Path("data/koi") / (star + "-koi.csv")).itertuples():
            depth[star, r.target] = r.depth_mean_per_transit
    result = sample.copy()
    result["catalog_depth"] = pd.to_numeric(
        pd.Series([depth.get((r.star, r.matched_target)) for r in sample.itertuples()]),
        errors="coerce",
    )
    result["expected_depth"] = result.catalog_depth.where(
        result.catalog_depth.gt(0), result.depth_mean_per_transit
    )
    if not allow_missing and not result.expected_depth.gt(0).all():
        raise ValueError("Missing pilot depth")
    return result


def process(job):
    rows, cache, templates, counts = job
    start = time.monotonic()
    key = rows.star.iloc[0]
    path = cache / (key + ".npz")
    products = []
    provenance = []
    nights = []
    paired = []
    filename = f"{key}_ground_20261223.csv"
    with np.load(path) as data:
        t = data["time"]
        y = data["flux"]
        star = ground.star_from_priors(*data["stellar"])
        stats = {
            k: data[k].item() for k in ("seconds", "products", "cached", "fits_bytes", "author")
        }
        stats.update(star=key, mission=rows.mission.iloc[0], cache_bytes=path.stat().st_size)
    offset = MISSION_TIME_OFFSETS[rows.mission.iloc[0].lower()] - ground.BJD_OFFSET
    t = t + offset
    if np.any(np.diff(t) < 0):
        order = np.argsort(t, kind="stable")
        t, y = t[order], y[order]
    for row in rows.itertuples():
        rng = generator(SEED, key, row.source_file, row.row, "pilot")
        count = int(rng.choice(counts))
        draws = [templates[i] for i in rng.integers(len(templates), size=count)]
        eph = ground.Ephemeris(
            row.period_days, row.t0 + offset, row.duration_days, row.expected_depth
        )
        quality, results = simulate(t, y, eph, star, draws, rng)
        source = dict(
            star=key,
            mission=row.mission,
            source_file=row.source_file,
            source_row=row.row,
            comparison=row.comparison,
            requested=count,
            observed=len(quality),
        )
        # Diagnostic only. Recreate the real qualifying schedule for each comparison
        # planet. No values from this block enter the pilot training exports.
        if pd.notna(row.comparison):
            own = [d for d in templates if d.donor == row.comparison and d.role == "qualifying"]
            test_rng = generator(SEED, key, row.source_file, row.row, "paired")
            qpair, rpair = simulate(t, y, eph, star, own, test_rng)
            pair = next((r for role, _, r in rpair if role == "qualifying"), {})
            paired.append((row.comparison, pair, qpair))
        labels = {k: getattr(row, k) for k in ["candidate_label", "matched_target", "fp_source"]}
        nights.extend({**source, **q} for q in quality)
        for role, indices, features in results or [("neither", [], None)]:
            use = [quality[i] for i in indices] if indices else quality
            provenance.append(
                {
                    **source,
                    **labels,
                    "role": role,
                    "file": "rows/" + filename if features else "",
                    "output_row": len(products) if features else "",
                    "night_ids": " ".join(q["night"] for q in use),
                    "injected_sigma": " ".join(str(q["donor_scatter"]) for q in use),
                    "cadence_min": " ".join(str(q["window_min"]) for q in use),
                    "native_min": " ".join(str(q["native_min"]) for q in use),
                    "usable_nights": features["n_ground_nights"] if features else 0,
                    "cycles": " ".join(str(q["cycle"]) for q in use),
                }
            )
            if features is not None:
                products.append({**features, **labels})
    if products:
        pd.DataFrame(products).to_csv(OUT / "rows" / filename, index=False)
    stats["simulation_s"] = time.monotonic() - start
    return provenance, nights, stats, paired


def measure(sample, cache, smoke, guard, executor):
    templates, counts = load_templates(smoke, guard)
    jobs = [(rows, cache, templates, counts) for _, rows in sample.groupby("star")]
    results = list(executor.map(process, jobs))
    index = pd.DataFrame([r for records, _, _, _ in results for r in records])
    log = pd.DataFrame([r for _, records, _, _ in results for r in records])
    index.to_csv(OUT / "index.csv", index=False)
    log.to_csv(OUT / "nights.csv", index=False)
    pd.DataFrame([r for _, _, r, _ in results]).to_csv(OUT / "costs.csv", index=False)
    # A header-only file marks a completed star without an eligible output row.
    header = pd.read_csv(OUT / index.file[index.file.ne("")].iloc[0], nrows=0)
    for key in set(sample.star) - set(index.loc[index.file.ne(""), "star"]):
        header.to_csv(OUT / "rows" / f"{key}_ground_20261223.csv", index=False)
    diagnostics([p for *_, items in results for p in items], smoke, log, index)
    print(index.groupby(["candidate_label", "role"]).size())
    print(log[["scatter", "beta", "span_hours", "cadence_min"]].describe())


def diagnostics(paired, smoke, log, index):
    schema = smoke.parents[1] / "models" / MODEL / "feature_schema.yaml"
    feature_part = schema.read_text().split("feature_columns:\n")[1].split("excluded_columns:")[0]
    columns = [s[2:] for s in feature_part.splitlines() if s.startswith("- ")]
    if len(columns) != 42:
        raise ValueError("Unexpected Fang schema")
    real_idx = pd.read_csv(smoke / "rows/index.csv").query("kind=='target'").set_index("target")
    nights = pd.read_csv(smoke / "rows/nights.csv")
    paired_rows = []
    missing = []
    for target, pair, schedule in paired:
        real = pd.read_csv(smoke / "rows" / real_idx.loc[target, "file"]).iloc[0]
        draw = index[index.comparison.eq(target) & index.role.eq("qualifying")]
        simulated = {}
        if not draw.empty:
            src = draw.iloc[0]
            simulated = pd.read_csv(OUT / src.file).iloc[int(src.output_row)]
        record = {"target": target}
        for kind, values, night_data in [
            ("real", real, nights[nights.target == target]),
            ("pilot", simulated, log[log.comparison == target]),
            ("paired", pair, pd.DataFrame(schedule)),
        ]:
            if len(night_data):
                used = night_data[night_data.role.eq("qualifying")]
                record[kind + "_qualifying"] = len(used)
                for col in ["scatter", "beta"]:
                    record[kind + "_" + col] = used[col].median()
            if len(values) == 0:
                continue
            mask = pd.Series(values).reindex(columns).isna()
            record[kind + "_missing"] = int(mask.sum())
            record[kind + "_empty_columns"] = " ".join(mask[mask].index)
            missing.append(dict(target=target, kind=kind, **mask.astype(int).to_dict()))
            for col in [
                "depth_mean_per_transit",
                "MES",
                "max_mes",
                "snr_global",
                "duration_hours",
                "vshape_metric",
                "n_ground_nights",
            ]:
                record[kind + "_" + col] = values[col]
        paired_rows.append(record)
    pd.DataFrame(paired_rows).sort_values("target").to_csv(OUT / "comparison.csv", index=False)
    pd.DataFrame(missing).groupby("kind")[columns].mean().T.to_csv(OUT / "missing_fraction.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smoke", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--workers", type=int, default=13)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
        os.environ[k] = "1"
    guard = HoldoutGuard(HOLDOUT_PATH)
    sample = add_depth(choose(args.smoke, guard))
    if (
        sample.star.nunique() > 49
        or len(sample) > 67
        or sample.comparison.notna().sum() != 35
        or not allowed(set(sample.star), guard)
    ):
        raise ValueError("Pilot cohort violates guard or size limit")
    OUT.mkdir(parents=True, exist_ok=True)
    sample.to_csv(OUT / "sources.csv", index=False)
    if args.select_only:
        return
    args.cache.mkdir(parents=True, exist_ok=True)
    jobs = [(r.star, r.mission, args.cache) for r in sample.drop_duplicates("star").itertuples()]
    with ProcessPoolExecutor(args.workers) as executor:
        for _ in executor.map(fetch, jobs):
            pass
        if not all((args.cache / (star + ".npz")).exists() for star, _, _ in jobs):
            raise RuntimeError("Missing curves. Rerun to retry missing stars.")
        (OUT / "rows").mkdir(exist_ok=True)
        measure(sample, args.cache, args.smoke, guard, executor)


if __name__ == "__main__":
    main()
