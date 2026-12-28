"""Produce anonymous TESS evidence sheets from the frozen hunt and training CSVs."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from shaula.detrend_and_period import detrend_with_bls_mask

ROOT = Path("data/hunt/hunt-20261227")
MISSING = "not measured"


def observed_dips(row, sectors):
    """Return [BTJD centre, camera] for each event with at least one in-dip cadence."""
    p, t0, half = row["period_days"], row["t0"], row["duration_days"] / 2
    if not (p > 0 and half > 0 and np.isfinite(t0)):
        raise ValueError("Invalid ephemeris")
    events = []
    for sector in sectors:
        time = np.asarray(sector["time"])
        if not len(time):
            continue
        start = math.ceil((time[0] - half - t0) / p)
        stop = math.floor((time[-1] + half - t0) / p)
        centres = t0 + np.arange(start, stop + 1) * p
        left = time.searchsorted(centres - half)
        right = time.searchsorted(centres + half, side="right")
        events.extend((t, sector["camera"]) for t in centres[right > left])
    return np.asarray(sorted(events), dtype=float).reshape(-1, 2)


def shared_dips(
    dips: np.ndarray, others: dict[str, np.ndarray], tolerance_hours: float = 1.0
) -> int:
    """Count distinct other stars with a covered centre on this camera within tolerance."""
    if not dips.size:
        return 0
    # Compare absolute endpoints to avoid cancellation at exactly one hour.
    start = dips[:, None, 0] - tolerance_hours / 24
    stop = dips[:, None, 0] + tolerance_hours / 24
    count = 0
    for events in others.values():
        if not events.size:
            continue
        covered = (start <= events[None, :, 0]) & (events[None, :, 0] <= stop)
        same = dips[:, None, 1] == events[None, :, 1]
        count += int(np.any(same & covered))
    return count


def pilot_events(root):
    """Use all extracted rows, including those subsequently set aside. Never use injections."""
    records = json.loads((root / "stars.json").read_text())
    events = {}
    for star, record in records.items():
        if record["role"] != "hunt" or record["status"] != "done" or not record["rows"]:
            continue
        rows = pd.read_csv(
            root / "extracted" / record["file"],
            float_precision="round_trip",
            usecols=["period_days", "t0", "duration_days"],
        )
        sectors = pd.read_pickle(root / "lightcurves" / f"{star}.pkl")["sectors"]
        events[star] = np.vstack([observed_dips(row, sectors) for _, row in rows.iterrows()])
    return events


def sector_label(index):
    label = ""
    while index >= 0:
        index, r = divmod(index, 26)
        label = chr(65 + r) + label
        index -= 1
    return label


def number(x):
    return math.nan if x is None or pd.isna(x) else float(x)


def measured(value):
    return round(float(value), 8) if math.isfinite(value) else MISSING


def neighbours(cone):
    if cone is None or cone.empty:
        return MISSING
    target = cone.is_target.astype(str).str.lower() == "true"
    if target.sum() != 1:
        return MISSING
    mag = number(cone.loc[target, "Tmag"].iloc[0])
    others = cone.loc[~target].copy()
    others["dstArcSec"] = pd.to_numeric(others.dstArcSec)
    return [
        dict(
            distance_arcsec=measured(number(r.dstArcSec)), delta_tmag=measured(number(r.Tmag) - mag)
        )
        for r in others.sort_values("dstArcSec").itertuples()
    ]


def sheet_data(row, star, cone, shared, n_dips):
    """Whitelist physical measurements only. Never serialize catalogue or request metadata."""
    period = number(row["period_days"])
    hours = 24 * number(row["duration_days"])
    depth = number(row.get("depth_mean_per_transit"))
    radius = number(star.get("rad"))
    rho = number(star.get("rho"))
    k = math.sqrt(depth) if depth > 0 else math.nan
    # Central circular first-to-fourth contact duration, density in solar units.
    a = (
        (6.67430e-11 * 1408 * rho * (86400 * period) ** 2 / (3 * math.pi)) ** (1 / 3)
        if rho > 0
        else math.nan
    )
    expected = 24 * period / math.pi * math.asin((1 + k) / a) if a >= 1 + k else math.nan
    values = dict(
        period_days=period,
        duration_hours=hours,
        depth_ppm=depth * 1e6,
        MES=number(row.get("MES")),
        secondary_depth_ppm=1e6 * number(row.get("secondary_depth")),
        secondary_snr=number(row.get("secondary_depth_snr")),
        secondary_phase=number(row.get("secondary_phase")),
        secondary_peak_snr=number(row.get("secondary_max_snr_any_phase")),
        odd_even_depth_ratio=number(row.get("odd_even_depth_ratio")),
        odd_even_difference_sigma=number(row.get("even_odd_depth_diff_sigma")),
        centroid_shift_sigma=number(row.get("centroid_shift_sigma")),
        centroid_offset_arcsec=number(row.get("centroid_offset_arcsec")),
        centroid_offset_error_arcsec=number(row.get("centroid_offset_err_arcsec")),
        crowdsap=number(row.get("crowdsap")),
        star_radius_solar=radius,
        temperature_kelvin=number(star.get("Teff")),
        implied_radius_earth=109.1 * radius * k,
        expected_duration_hours=expected,
        duration_over_expected=hours / expected,
    )
    return {key: measured(value) for key, value in values.items()} | dict(
        duration_model="Central circular transit at the stellar density",
        radius_model="Undiluted transit on the target",
        neighbours=neighbours(cone),
        observed_dips=n_dips,
        shared_dips=shared,
        shared_dips_definition="Other pilot stars with a covered dip on the same camera within 1 h",
    )


def load_row(req, root, training, controls):
    name = req.original_file
    if Path(name).name != name or not name.startswith(req.star + "_") or req.original_row < 0:
        raise ValueError("Invalid sheet request")
    directory = training if req.star in controls else root / "extracted"
    return pd.read_csv(directory / name, float_precision="round_trip").iloc[req.original_row]


INK = "#18354a"
TEAL = "#007875"
RUST = "#b34623"


def figure(size, title):
    fig = Figure(figsize=size, layout="constrained")
    fig.suptitle(title, fontsize=15, color=INK, weight="bold")
    return fig


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e8ec", linewidth=0.7)
    ax.tick_params(colors=INK, labelsize=8, length=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#afc2cb")
    ax.axhline(0, color=INK, lw=0.65, alpha=0.7)


def binned(x, y, edges):
    indices = np.searchsorted(edges, x, side="right") - 1
    good = (indices >= 0) & (indices < len(edges) - 1) & np.isfinite(y)
    counts = np.bincount(indices[good], minlength=len(edges) - 1)
    sums = np.bincount(indices[good], weights=y[good], minlength=len(edges) - 1)
    return np.divide(sums, counts, out=np.full_like(counts, np.nan, dtype=float), where=counts > 0)


def profile(ax, x, y, span, width, color, n=50):
    style(ax)
    left, right = span
    good = (x >= left) & (x < right) & np.isfinite(y)
    x, y = x[good], y[good]
    ax.axvspan(-width / 2, width / 2, color="#f1dfb3", alpha=0.46, lw=0)
    ax.set_xlim(left, right)
    if not len(y):
        ax.text(0.5, 0.5, "No coverage", ha="center", transform=ax.transAxes)
        return
    ax.scatter(x, y, s=3, c=INK, alpha=0.15, lw=0)
    edges = np.linspace(left, right, n + 1)
    avg = binned(x, y, edges)
    ax.plot((edges[1:] + edges[:-1]) / 2, avg, "o-", color=color, lw=1.35, ms=3)
    lo, hi = np.nanpercentile(y, [0.5, 99.5])
    lo, hi = min(lo, np.nanmin(avg), 0), max(hi, np.nanmax(avg), 0)
    pad = max(0.1, (hi - lo) * 0.08)
    ax.set_ylim(lo - pad, hi + pad)


def folds(path, dt, flux, p, d):
    fig = figure((12, 6.9), "Folded light curves  •  relative flux (ppm)")
    axes = fig.subplots(2, 3).ravel()
    cycle = np.rint(dt / p).astype(int)
    for ax, multiple, title in zip(axes[:3], [1, 0.5, 2], ["P", "P / 2", "2P"], strict=True):
        length = multiple * p
        offset = 0.25 if multiple == 2 else 0.5
        phase = (dt / length + offset) % 1 - offset
        profile(
            ax,
            phase,
            flux,
            (-offset, 1 - offset),
            d / length,
            TEAL,
            min(600, max(100, int(5 * length / d))),
        )
        ax.set_title(f"{title}   ·   {length:.5g} d", color=INK, loc="left", fontsize=11)
        ax.set_xlabel("Orbital phase", fontsize=9)
    halfspan = min(1.8 * d, p / 4) * 24
    for ax, parity, title in zip(axes[3:5], [0, 1], ["Odd dips", "Even dips"], strict=True):
        keep = cycle % 2 == parity
        profile(
            ax, (dt[keep] - cycle[keep] * p) * 24, flux[keep], (-halfspan, halfspan), 24 * d, TEAL
        )
        ax.set_title(title, color=INK, loc="left", fontsize=11)
    bounds = np.asarray([ax.get_ylim() for ax in axes[3:5]])
    for ax in axes[3:5]:
        ax.set_ylim(bounds[:, 0].min(), bounds[:, 1].max())
    profile(axes[5], (dt % p - p / 2) * 24, flux, (-halfspan, halfspan), 24 * d, RUST)
    axes[5].set_title("Opposite phase", color=INK, loc="left", fontsize=11)
    for ax in axes[3:]:
        ax.set_xlabel("Hours from centre", fontsize=9)
    fig.savefig(path, dpi=140)


def individual(path, t, flux, centres, p, d):
    span = 24 * min(1.6 * d, p / 2)
    count = len(centres)

    def window(centre):
        a, b = np.searchsorted(t, [centre - span / 24, centre + span / 24])
        return (t[a:b] - centre) * 24, flux[a:b]

    if count <= 48:
        cols = min(count, 4)
        rows = math.ceil(count / cols)
        fig = figure((3.25 * cols, 2 * rows + 1), "Individual dips  •  relative flux (ppm)")
        axes = fig.subplots(rows, cols, squeeze=False).ravel()
        for i, ax in enumerate(axes):
            if i >= count:
                ax.remove()
                continue
            x, y = window(centres[i])
            profile(ax, x, y, (-span, span), d * 24, TEAL, 25)
            ax.set_title(f"{centres[i] - centres[0]:.3f} d", loc="left", fontsize=10, color=INK)
        bounds = np.array([ax.get_ylim() for ax in axes[:count]])
        for ax in axes[:count]:
            ax.set_ylim(bounds[:, 0].min(), bounds[:, 1].max())
        fig.supxlabel(
            "Hours from centre   ·   panel times in days since the first dip", fontsize=10
        )
    else:
        # A separate heatmap row for every covered dip, with gaps left white.
        fig = figure((10, min(22, 4 + count / 14)), "Individual dips  •  one row per event")
        ax = fig.subplots()
        edges = np.linspace(-span, span, 81)
        matrix = np.vstack([binned(*window(c), edges) for c in centres])
        limit = np.nanpercentile(np.abs(matrix), 99)
        image = ax.imshow(
            matrix,
            extent=(-span, span, count - 0.5, -0.5),
            aspect="auto",
            cmap="RdBu_r",
            interpolation="nearest",
            vmin=-limit,
            vmax=limit,
        )
        ticks = np.arange(0, count, math.ceil(count / 45))
        ax.set_yticks(ticks, [f"{centres[i] - centres[0]:.2f}" for i in ticks])
        ax.set_ylabel("Days since first dip")
        ax.set_xlabel("Hours from centre")
        fig.colorbar(image, ax=ax, label="Relative flux (ppm)")
    fig.savefig(path, dpi=130)


def sector_depths(path, t, flux, sectors, dt, p, d):
    fig = figure((max(7, len(sectors) * 0.33), 3.7), "Depth by observing sector")
    ax = fig.subplots()
    style(ax)
    phase = np.abs((dt + p / 2) % p - p / 2)
    labels = []
    for i, sector in enumerate(sectors):
        labels.append(sector_label(i))
        idx = np.searchsorted(t, sector["time"])
        inside = flux[idx[phase[idx] <= d / 2]]
        outside = flux[idx[(phase[idx] >= d) & (phase[idx] < 2 * d)]]
        inside, outside = inside[np.isfinite(inside)], outside[np.isfinite(outside)]
        if min(len(inside), len(outside)) < 2:
            ax.text(i, 0.05, "-", transform=ax.get_xaxis_transform(), ha="center")
            continue
        depth = outside.mean() - inside.mean()
        error = np.sqrt(inside.var(ddof=1) / len(inside) + outside.var(ddof=1) / len(outside))
        ax.errorbar(i, depth, yerr=error, fmt="o", ms=6, color=TEAL, capsize=4)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylabel("Mean depth (ppm)")
    ax.set_xlabel("Sector in time order   ·   bars show standard errors   ·   dash if not measured")
    fig.savefig(path, dpi=140)


def build_sheet(folder, row, star, cone, saved, others):
    sectors = sorted((s for s in saved["sectors"] if len(s["time"])), key=lambda s: s["time"][0])
    dips = observed_dips(row, sectors)
    if not len(dips):
        raise ValueError("No covered events in the requested light curve")
    count = shared_dips(dips, others) if np.isfinite(dips[:, 1]).all() else MISSING
    data = sheet_data(row, star, cone, count, len(dips))
    curve = saved["curve"]
    t = np.asarray(curve.time.value)
    p, d = row["period_days"], row["duration_days"]
    detrended, *_ = detrend_with_bls_mask(
        t,
        np.asarray(curve.flux.value),
        refine_duration=False,
        candidate_hint=dict(period=p, t0=row["t0"], duration=d),
        dealias=False,
        fixed_ephemeris=True,
    )
    flux = (detrended - 1) * 1e6
    dt = t - dips[0, 0]
    folder.mkdir(parents=True, exist_ok=True)
    folds(folder / "folds.png", dt, flux, p, d)
    individual(folder / "dips.png", t, flux, dips[:, 0], p, d)
    sector_depths(folder / "sectors.png", t, flux, sectors, dt, p, d)
    (folder / "sheet.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return count


def make_sheets(root, requests, folder, training):
    controls = set(pd.read_csv(root / "controls.csv").star)
    stars = pd.read_csv(
        root / "catalogues/tic-20261227.csv", usecols=["tic_id", "rad", "rho", "Teff"]
    ).set_index("tic_id")
    training_cones = pd.read_parquet(
        "data/store/references/neighbours.parquet",
        filters=[("star", "in", list(controls))],
        columns=["star", "Tmag", "is_target", "dstArcSec"],
    )
    if not requests.sheet_id.is_unique:
        raise ValueError("Duplicate sheet IDs")
    events = pilot_events(root)
    for req in requests.itertuples():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", req.sheet_id) or not re.fullmatch(
            r"TIC\d+", req.star
        ):
            raise ValueError("Invalid sheet ID or star")
        row = load_row(req, root, training, controls)
        star = stars.loc[int(req.star[3:])]
        cone = (
            training_cones[training_cones.star == req.star]
            if req.star in controls
            else pd.read_csv(root / "cones" / f"{req.star}-tic.csv")
        )
        saved = pd.read_pickle(root / "lightcurves" / f"{req.star}.pkl")
        others = {key: value for key, value in events.items() if key != req.star}
        count = build_sheet(folder / req.sheet_id, row, star, cone, saved, others)
        print(req.sheet_id, "shared dips", count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=int)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--training", type=Path, required=True, help="Fang training CSVs that hold the controls"
    )
    args = parser.parse_args()
    batch = args.root / "batches" / str(args.batch)
    requests = pd.read_csv(batch / "sheet_requests.csv", dtype={"sheet_id": str})
    make_sheets(args.root, requests, batch / "sheets", args.training)
