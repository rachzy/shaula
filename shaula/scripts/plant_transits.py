"""Inject one transit train into each marked curve, isolated from the real sample."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import pandas as pd
from experiments.mes_accuracy.synth import transit_model

from shaula.cdpp import duration_matched_statistics
from shaula.scripts.run_hunt import ROOT, now, write_search
from shaula.sesmes import fold_statistics

SEED = 20261227


def plant(time, flux, period, t0, depth, duration):
    """Integrate the limb-darkened model over a two-minute exposure."""
    dt = (np.asarray(time) - t0 + period / 2) % period - period / 2
    inside = np.abs(dt) <= duration / 2
    offsets = np.arange(-3, 4) / (7 * 720)
    sample = (dt[inside, None] + offsets).ravel()
    deficit = transit_model(sample, period, 0, depth, duration, supersample=1)
    out = np.array(flux, dtype=float, copy=True)
    out[inside] *= 1 - deficit.reshape(-1, 7).mean(axis=1)
    return out


def generate(time, flux, rho, kind, order):
    """TIC density in solar units. Scale the simulated box response by real event noise."""
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(int(order),)))
    for _ in range(100):
        period = np.exp(rng.uniform(0, np.log(20)))
        epoch = time[0] + rng.uniform(0, period)
        # Circular orbit with impact parameter 0.3, small planet limit.
        a = (6.67430e-11 * 1408 * rho * (86400 * period) ** 2 / (3 * np.pi)) ** (1 / 3)
        duration = period / np.pi * np.arcsin(np.sqrt((1 - 0.3**2) / (a * a - 0.3**2)))
        stats = duration_matched_statistics(time, flux, 24 * duration)
        indices = fold_statistics(stats, period, epoch)["event_indices"]
        if len(indices) >= 3:
            break
    else:
        raise ValueError("No ephemeris with three covered dips")
    weights = stats["D"][indices]
    target = rng.uniform(*(dict(clear=(12, 25), weak=(7.1, 9))[kind]))
    depth = target / np.sqrt(weights.sum())
    left = np.searchsorted(time, time[indices] - duration / 2)
    right = np.searchsorted(time, time[indices] + duration / 2, side="right")
    for _ in range(6):
        template = 1 - plant(time, np.ones_like(time), period, epoch, depth, duration)
        response = np.array([template[start:end].mean() for start, end in zip(left, right)])
        expected = np.dot(response, weights) / np.sqrt(weights.sum())
        if abs(expected - target) < 1e-7:
            break
        depth *= target / expected
    if not (0 < depth < 1 and abs(expected - target) < 1e-5):
        raise ValueError("Cannot calibrate depth")
    return dict(
        period_days=period,
        t0=epoch,
        duration_hours=24 * duration,
        depth=depth,
        expected_mes=expected,
        n_dips=len(indices),
    )


def found_row(rows, original, period, t0, duration):
    def matches(p, t):
        return abs(p - period) <= 0.01 * period and abs(
            (t - t0 + period / 2) % period - period / 2
        ) <= max(duration, 1 / 24)

    if any(matches(r.period_days, r.t0) for r in original.itertuples()):
        return None
    return next((i for i, r in enumerate(rows.itertuples()) if matches(r.period_days, r.t0)), None)


def read_rows(path):
    return (
        pd.read_csv(path, float_precision="round_trip")
        if path.stat().st_size > 1
        else pd.DataFrame()
    )


def process(root, star, kind, order, rho, original):
    folder = root / "fakes"
    curve = pd.read_pickle(root / "lightcurves" / f"{star}.pkl")["curve"].copy()
    time = curve.time.value
    flux = curve.flux.value
    params = generate(time, flux, rho, kind, order)
    p, t, d = params["period_days"], params["t0"], params["duration_hours"] / 24
    curve.flux = plant(time, flux, p, t, params["depth"], d) * curve.flux.unit
    result = write_search(folder, star, curve)
    path = folder / "extracted" / result["file"]
    index = found_row(read_rows(path), read_rows(root / "extracted" / original), p, t, d)
    return dict(
        star=star,
        kind=kind,
        **params,
        found=index is not None,
        found_file=path.name if index is not None else "",
        found_row=index if index is not None else "",
        file=path.name,
    )


def main(root, workers):
    targets = pd.read_csv(root / "targets.csv").dropna(subset=["fake"])
    pool = pd.read_csv(root / "pool.csv").set_index("tic_id")
    records = json.loads((root / "stars.json").read_text())
    folder = root / "fakes"
    folder.mkdir(exist_ok=True)
    path = folder / "planted.csv"
    previous = (
        pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
        if path.exists()
        else pd.DataFrame()
    )
    rows = previous.to_dict("records")
    finished = {row["star"] for row in rows}
    failures = []
    with ProcessPoolExecutor(workers) as executor:
        jobs = {}
        for target in targets.itertuples():
            star = target.target.replace(" ", "")
            if star in finished or records[star]["status"] != "done":
                continue
            rho = pool.loc[int(star[3:]), "rho"]
            job = executor.submit(
                process, root, star, target.fake, target.order, rho, records[star]["file"]
            )
            jobs[job] = star
        while jobs:
            for job in wait(jobs, timeout=120, return_when=FIRST_COMPLETED).done:
                star = jobs.pop(job)
                try:
                    rows.append(job.result())
                except Exception as exc:
                    failures.append(star)
                    print("Injection failed", star, repr(exc), flush=True)
                    continue
                pd.DataFrame(rows).to_csv(path.with_suffix(".tmp"), index=False)
                path.with_suffix(".tmp").replace(path)
            last = max(r.get("downloaded_at", "") for r in records.values())
            line = (
                f"{now().isoformat()} fakes done={len(rows)} downloaded={len(targets)} "
                f"waiting={len(jobs)} failed={len(failures)} "
                f"last_finished_download={last}"
            )
            print(line, flush=True)
            with (root / "run.status").open("a") as f:
                print(line, file=f)
    if failures or len(rows) != len(targets):
        raise RuntimeError(f"Missing fake results: {failures}")
    print(pd.DataFrame(rows).groupby("kind").found.agg(["sum", "size"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=7)
    args = parser.parse_args()
    (ROOT / "fakes.pid").write_text(f"{os.getpid()}\n")
    main(ROOT, args.workers)
