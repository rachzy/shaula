"""Produce the five-draw TESS batch from the reviewed MAST inventory."""

import contextlib
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from shaula import ground
from shaula.ground_simulation import generator, observed_epochs, simulate
from shaula.holdout import HOLDOUT_PATH, HoldoutGuard
from shaula.scripts.ground_inventory import BATCH, ROOT, sources
from shaula.scripts.ground_pilot import SEED, add_depth, load_templates
from shaula.utils.ephemeris import MISSION_TIME_OFFSETS

# 200 s FFI sectors, with room for the timestamps' rounding.
MAX_CADENCE_S = 200.5


def take(pool, used, n, rng):
    """Exhaust fresh indices first, without repeats within one draw."""
    fresh = [i for i in range(len(pool)) if i not in used]
    need = min(len(pool), n)
    ids = list(rng.choice(fresh, size=min(need, len(fresh)), replace=False).astype(int))
    if len(ids) < need:
        ids.extend(rng.choice(sorted(used), size=need - len(ids), replace=False))
    used.update(ids)
    return [pool[i] for i in ids]


def usable(features):
    return bool(features and features["n_ground_nights"] > 0 and np.isfinite(features["MES"]))


def drop_reason(features, windows):
    """Why a measured row stays out of the row files; empty when it is written.

    Flagged cadences can leave a window of a 120 s sector with one sample
    every 4 minutes or more, so the sampling is checked per window too.
    """
    if features is None:
        return "neither"
    if not usable(features):
        return "no_usable_measurement"
    if any(not w["native_min"] * 60 <= MAX_CADENCE_S for w in windows):
        return "sparse_cadence"
    return ""


def process(job):
    """One star, with the extractor's progress prints dropped."""
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        return process_star(job)


def process_star(job):
    cache, rows, templates, counts = job
    key = rows.star.iloc[0]
    filename = f"{key}_ground_{SEED}.csv"
    offset = MISSION_TIME_OFFSETS["tess"] - ground.BJD_OFFSET
    with np.load(cache / "curves" / (key + ".npz")) as data:
        t = data["time"] + offset
        y = data["flux"]
        star = ground.star_from_priors(*data["stellar"])
        if (
            data["products"].item() != rows.products.iloc[0]
            or data["author"].item() != rows.author.iloc[0]
        ):
            raise ValueError("cache mismatch " + key)
    if np.any(np.diff(t) < 0):
        order = np.argsort(t, kind="stable")
        t, y = t[order], y[order]
    output, index, nights = [], [], []
    for row in rows.itertuples():
        eph = ground.Ephemeris(
            row.period_days, row.t0 + offset, row.duration_days, row.expected_depth
        )
        epochs = observed_epochs(t, eph)
        used_epochs, used_templates = set(), set()
        labels = {k: getattr(row, k) for k in ("candidate_label", "matched_target", "fp_source")}
        for draw in range(1, 6):
            rng = generator(SEED, key, row.source_file, row.row, f"ground-{draw}")
            requested = int(rng.choice(counts))
            cycles = take(epochs, used_epochs, requested, rng)
            donors = take(templates, used_templates, len(cycles), rng)
            quality, results = simulate(t, y, eph, star, donors, rng, epochs=cycles)
            source = dict(star=key, source_file=row.source_file, source_row=row.row, draw=draw)
            nights.extend({**source, **q} for q in quality)
            for role, indices, features in results or [("neither", [], None)]:
                use = [quality[i] for i in indices] if indices else quality
                reason = drop_reason(features, use)
                keep = not reason
                index.append(
                    dict(
                        **source,
                        **labels,
                        mission="TESS",
                        cadence_s=row.cadence_s,
                        author=row.author,
                        # Blank means unknown: night_quality then assigns zero
                        # expected SNR, so the night can only be noise.
                        expected_depth=row.expected_depth,
                        role=role,
                        requested=requested,
                        available=len(epochs),
                        observed=len(quality),
                        file=BATCH + "/" + filename if keep else "",
                        output_row=len(output) if keep else "",
                        usable_nights=features["n_ground_nights"] if features else 0,
                        drop_reason=reason,
                        night_ids=" ".join(q["night"] for q in use),
                        cycles=" ".join(str(q["cycle"]) for q in use),
                        injected_sigma=" ".join(str(q["donor_scatter"]) for q in use),
                    )
                )
                if keep:
                    output.append({**features, **labels})
    if output:
        pd.DataFrame(output).to_csv(cache / "extracted" / BATCH / filename, index=False)
    return index, nights


def main(cache, smoke):
    products = pd.read_csv(ROOT / "products.csv")
    stats = products.groupby("star").agg(
        products=("dataURL", "size"),
        cadence_s=("t_exptime", "first"),
        author=("provenance_name", "first"),
    )
    sample = sources().merge(stats, on="star").assign(mission="TESS")
    if set(stats.index) != set(sample.star) or not products.t_exptime.isin([120, 200]).all():
        raise ValueError("inventory is no longer eligible")
    sample = add_depth(sample, allow_missing=True)
    sample.to_csv(ROOT / "sources.csv", index=False)
    print("missing depth", sample.expected_depth.isna().sum())
    templates, counts = load_templates(smoke, HoldoutGuard(HOLDOUT_PATH))
    paths = cache / "extracted" / BATCH
    # A star that yields nothing writes no file, so an old one must not survive.
    shutil.rmtree(paths, ignore_errors=True)
    paths.mkdir(parents=True)
    jobs = [(cache, g, templates, counts) for _, g in sample.groupby("star")]
    index, nights = [], []
    with ProcessPoolExecutor(13) as pool:
        for i, (idx, log) in enumerate(pool.map(process, jobs), 1):
            index.extend(idx)
            nights.extend(log)
            if i % 100 == 0:
                print("stars", i, flush=True)
    frame = pd.DataFrame(index)
    frame.to_csv(ROOT / "index.csv", index=False)
    pd.DataFrame(nights).to_parquet(ROOT / "nights.parquet", index=False, compression="zstd")
    print(frame.groupby(["candidate_label", "role", "drop_reason"]).size())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
