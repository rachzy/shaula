"""Ground-based transit light curves (Exoplanet Watch) at a known ephemeris.

Exoplanet Watch (epw.ipac.caltech.edu) publishes amateur observations of
known transiting planets: one night per file, a few hours around a predicted
transit, as a JSON array whose first row is the header (``BJD_TDB``,
``RNFLUX``, ``ERROR``, ``AIRMASS`` and sometimes more). Nights are placed on
predicted transits, so a blind period search returns aliases (WASP-2 b came
out at P/2 on 30 nights) and sparse targets give one event per trial period.
This module therefore never searches: it measures the catalogue ephemeris.

Each night has its own zero point, filter and airmass trend, so it is
normalised on its own out-of-transit points before nights are stitched. Times
are returned as BJD_TDB - 2457000 (the BTJD offset), matching TESS rows.

Night quality (``night_quality``) is the rule Fang's gate 5 test set was
frozen with: full transit coverage, baseline on both sides, and an expected
SNR from the catalogue depth and the night's own scatter. It never looks at a
model score.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .extract_feats import (
    _extract_single_candidate_from_arrays,
    secondary_limit_features,
)
from .search_profile import TESS_PROFILE
from .utils.phase_curve import phase_curve_rows
from .utils.stellar_density import stellar_density_features
from .utils.stellar_properties import SOLAR_LOGG_CGS, orbital_properties

BJD_OFFSET = 2457000.0
REQUIRED_COLUMNS = ("BJD_TDB", "RNFLUX")
# Out-of-transit points are those beyond this many T14 from mid-transit, in
# both the night baseline fit and the night scatter.
BASELINE_EXCLUSION_DURATIONS = 0.6
# Fewer out-of-transit points than this on either side and the night baseline
# is a constant: a slope or airmass term needs both sides to be constrained.
MIN_SIDE_POINTS_FOR_TREND = 5
# Gate 5 night rules (Fang, 2026-12-18).
COVERAGE_GRID_POINTS = 21
MIN_COVERAGE = 0.9
MIN_BASELINE_POINTS = 5
QUALIFYING_EXPECTED_SNR = 7.1
NOISE_EXPECTED_SNR = 3.0


@dataclass(frozen=True)
class Night:
    """One observation: times in BJD_TDB - 2457000, flux normalised near 1."""

    identifier: str
    time: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    airmass: np.ndarray


@dataclass(frozen=True)
class Ephemeris:
    """Catalogue ephemeris; ``t0`` in BJD_TDB - 2457000, depth as a fraction."""

    period: float
    t0: float
    duration_days: float
    depth: float


def read_epw_night(path, identifier: str | None = None) -> Night:
    """Read one Exoplanet Watch night file (``data_<id>_<target>.json``)."""
    path = Path(path)
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or len(rows) < 2 or not isinstance(rows[0], list):
        raise ValueError(f"{path}: not an Exoplanet Watch night (header row + data)")
    header = [str(name).strip() for name in rows[0]]
    missing = [name for name in REQUIRED_COLUMNS if name not in header]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    def column(name):
        if name not in header:
            return np.full(len(rows) - 1, np.nan)
        index = header.index(name)
        values = []
        for row in rows[1:]:
            try:
                values.append(float(row[index]))
            except (IndexError, TypeError, ValueError):
                values.append(np.nan)
        return np.asarray(values, dtype=float)

    time = column("BJD_TDB")
    flux = column("RNFLUX")
    keep = np.isfinite(time) & np.isfinite(flux) & (flux > 0)
    order = np.argsort(time[keep])
    if identifier is None:
        parts = path.stem.split("_")
        identifier = parts[1] if len(parts) > 1 and parts[0] == "data" else path.stem
    return Night(
        identifier=identifier,
        time=time[keep][order] - BJD_OFFSET,
        flux=flux[keep][order],
        error=column("ERROR")[keep][order],
        airmass=column("AIRMASS")[keep][order],
    )


def transit_duration_days(period, rp_rs, a_rs, inc_deg) -> float:
    """Total duration T14 of a circular orbit (Seager & Mallen-Ornelas 2003)."""
    values = [float(v) for v in (period, rp_rs, a_rs, inc_deg)]
    if not all(np.isfinite(values)) or values[0] <= 0 or values[2] <= 0:
        return float("nan")
    period, rp_rs, a_rs, inc_deg = values
    inc = math.radians(inc_deg)
    impact = a_rs * math.cos(inc)
    chord = (1.0 + rp_rs) ** 2 - impact**2
    if chord <= 0:
        return float("nan")
    arg = math.sqrt(chord) / (a_rs * math.sin(inc))
    return period / math.pi * math.asin(min(arg, 1.0))


def _phase_offset(time, ephemeris: Ephemeris) -> np.ndarray:
    """Time from the nearest mid-transit, in days."""
    epochs = np.round((time - ephemeris.t0) / ephemeris.period)
    return time - (ephemeris.t0 + epochs * ephemeris.period)


def _out_of_transit(offset, duration_days) -> np.ndarray:
    return np.abs(offset) >= BASELINE_EXCLUSION_DURATIONS * duration_days


def detrend_night(night: Night, ephemeris: Ephemeris) -> np.ndarray:
    """Night flux divided by a baseline fitted to its out-of-transit points.

    The baseline is a constant, a slope in time and, when the file has
    airmass, a linear airmass term; with too few points on either side of the
    transit only the constant (the out-of-transit median) is used.
    """
    offset = _phase_offset(night.time, ephemeris)
    oot = _out_of_transit(offset, ephemeris.duration_days)
    if np.sum(oot) < 3:
        return night.flux / np.nanmedian(night.flux)
    pre = int(np.sum(oot & (offset < 0)))
    post = int(np.sum(oot & (offset > 0)))
    if min(pre, post) < MIN_SIDE_POINTS_FOR_TREND:
        return night.flux / np.median(night.flux[oot])
    centre = np.median(night.time)
    columns = [np.ones_like(night.time), night.time - centre]
    if np.all(np.isfinite(night.airmass[oot])) and np.ptp(night.airmass[oot]) > 0:
        columns.append(night.airmass - np.median(night.airmass[oot]))
    design = np.column_stack(columns)
    coefficients, *_ = np.linalg.lstsq(design[oot], night.flux[oot], rcond=None)
    model = design @ coefficients
    if not np.all(model > 0):
        return night.flux / np.median(night.flux[oot])
    return night.flux / model


def night_quality(night: Night, ephemeris: Ephemeris) -> dict:
    """Coverage, baseline counts, noise and expected SNR of one night.

    ``coverage`` is the share of 21 instants across T14 that have a cadence
    within one median cadence. Expected SNR is the catalogue depth over the
    night's depth error from ``night_transit_statistics`` (detrended,
    red-noise scaled): what the night could show, never what it shows.
    ``role`` is ``qualifying`` (coverage >= 0.9, 5+ points either side,
    expected SNR >= 7.1), ``noise`` (the same coverage and baseline, expected
    SNR < 3) or ``other``.
    """
    time = night.time
    duration = ephemeris.duration_days
    result = {
        "night": night.identifier,
        "n_points": int(time.size),
        "span_hours": float(np.ptp(time) * 24.0) if time.size else 0.0,
        "cadence_min": float("nan"),
        "coverage": 0.0,
        "n_pre": 0,
        "n_post": 0,
        "n_in": 0,
        "scatter": float("nan"),
        "beta": float("nan"),
        "depth_error": float("nan"),
        "expected_snr": 0.0,
        "role": "other",
    }
    if time.size < 10 or not np.isfinite(duration) or duration <= 0:
        return result
    cadence = float(np.median(np.diff(time)))
    offset = _phase_offset(time, ephemeris)
    grid = np.linspace(-duration / 2.0, duration / 2.0, COVERAGE_GRID_POINTS)
    covered = [np.any(np.abs(offset - instant) < cadence) for instant in grid]
    stats = night_transit_statistics(night, ephemeris)
    error = stats["error"]
    expected = (
        ephemeris.depth / error if np.isfinite(error) and np.isfinite(ephemeris.depth) else 0.0
    )
    result.update(
        cadence_min=cadence * 1440.0,
        coverage=float(np.mean(covered)),
        n_pre=int(np.sum(offset < -duration / 2.0)),
        n_post=int(np.sum(offset > duration / 2.0)),
        n_in=int(np.sum(np.abs(offset) < 0.4 * duration)),
        scatter=stats["scatter"],
        beta=stats["beta"],
        depth_error=error,
        expected_snr=float(expected),
    )
    full = (
        result["coverage"] >= MIN_COVERAGE
        and result["n_pre"] >= MIN_BASELINE_POINTS
        and result["n_post"] >= MIN_BASELINE_POINTS
    )
    if full and expected >= QUALIFYING_EXPECTED_SNR:
        result["role"] = "qualifying"
    elif full and expected < NOISE_EXPECTED_SNR:
        result["role"] = "noise"
    return result


def stitch_nights(nights, ephemeris: Ephemeris):
    """Detrend each night on its own baseline and join them in time order."""
    nights = [night for night in nights if night.time.size]
    if not nights:
        return np.array([]), np.array([])
    time = np.concatenate([night.time for night in nights])
    flux = np.concatenate([detrend_night(night, ephemeris) for night in nights])
    order = np.argsort(time)
    return time[order], flux[order]


def star_from_priors(teff_k=None, logg=None, radius_rsun=None) -> dict:
    """The ``stellar_properties`` star dict from catalogue values (NaN if absent)."""

    def positive(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return float("nan")
        return value if np.isfinite(value) and value > 0 else float("nan")

    teff, gravity, radius = positive(teff_k), positive(logg), positive(radius_rsun)
    return {
        "teff_k": teff,
        "logg": gravity,
        "radius_rsun": radius,
        "mass_msun": float(10.0 ** (gravity - SOLAR_LOGG_CGS) * radius**2),
    }


# Red noise is measured on out-of-transit bins of this many T14 (a quarter of
# the transit), never below the white-noise level.
RED_NOISE_BIN_DURATIONS = 0.25


def _red_noise_beta(offset, flux, oot, duration_days) -> float:
    """Binned out-of-transit scatter over its white-noise expectation (>= 1)."""
    values = flux[oot]
    if values.size < 8:
        return 1.0
    width = RED_NOISE_BIN_DURATIONS * duration_days
    bins = np.floor((offset[oot] - offset[oot].min()) / width).astype(int)
    means, sizes = [], []
    for index in np.unique(bins):
        members = values[bins == index]
        if members.size >= 2:
            means.append(members.mean())
            sizes.append(members.size)
    if len(means) < 3:
        return 1.0
    white = np.std(values) / math.sqrt(float(np.mean(sizes)))
    if not white > 0:
        return 1.0
    return max(1.0, float(np.std(means)) / white)


def night_transit_statistics(night: Night, ephemeris: Ephemeris) -> dict:
    """Depth and its error on one detrended night, from that night alone.

    Depth is the out-of-transit median minus the mean of the central 80% of
    the transit; its error is the out-of-transit scatter (1.4826 x MAD) times
    the red-noise factor, propagated over both samples. A night needs 3
    in-transit and 3 out-of-transit points, else NaN.
    """
    flux = detrend_night(night, ephemeris)
    offset = _phase_offset(night.time, ephemeris)
    duration = ephemeris.duration_days
    in_transit = np.abs(offset) < 0.4 * duration
    oot = _out_of_transit(offset, duration)
    n_in, n_out = int(np.sum(in_transit)), int(np.sum(oot))
    result = {"depth": np.nan, "error": np.nan, "scatter": np.nan, "beta": np.nan}
    if n_in < 3 or n_out < 3:
        return result
    baseline = flux[oot]
    centre = float(np.median(baseline))
    scatter = 1.4826 * float(np.median(np.abs(baseline - centre)))
    beta = _red_noise_beta(offset, flux, oot, duration)
    error = beta * scatter * math.sqrt(1.0 / n_in + 1.0 / n_out)
    result.update(
        depth=centre - float(np.mean(flux[in_transit])),
        error=error if error > 0 else np.nan,
        scatter=scatter,
        beta=beta,
        cadence_days=float(np.median(np.diff(night.time))),
    )
    return result


def night_depth(night: Night, ephemeris: Ephemeris) -> float:
    """Transit depth of one detrended night at native cadence.

    The pipeline's own rule (``per_trans_stat.per_transit_stats_simple``):
    out-of-transit median minus the median of the central half of the
    transit. The baseline is the night's points beyond 0.6 T14, as in the
    night fit. NaN without 3 points in each.

    The feature-cadence measurement is not used on ground rows: a 4-hour
    night binned to 29.4 minutes keeps too few out-of-transit bins, so
    ``per_transit_stats_simple`` falls back to a baseline that includes the
    transit (a 2.4 h transit read 0.53 of its depth on 3.6 h nights, 0.07 on
    3.4 h nights).
    """
    flux = detrend_night(night, ephemeris)
    offset = _phase_offset(night.time, ephemeris)
    duration = ephemeris.duration_days
    oot = _out_of_transit(offset, duration)
    central = np.abs(offset) < duration / 4.0
    if np.sum(oot) < 3 or np.sum(central) < 3:
        return float("nan")
    return float(np.median(flux[oot]) - np.median(flux[central]))


def ground_depth_features(nights, ephemeris: Ephemeris) -> dict:
    """Depth columns from each night's own depth (``night_depth``).

    ``depth_mean_per_transit`` and ``depth_std_per_transit`` are the mean and
    std over nights, ``depth_stability`` their ratio (0 for one night, as in
    ``folded_binned_metrics``), and ``odd_even_depth_ratio`` the mean depth of
    odd epochs over even ones (NaN unless both have a night).
    """
    depths, parity = [], []
    for night in nights:
        depth = night_depth(night, ephemeris)
        if not np.isfinite(depth) or not night.time.size:
            continue
        epoch = np.round((np.median(night.time) - ephemeris.t0) / ephemeris.period)
        depths.append(depth)
        parity.append(int(epoch) % 2)
    nan = float("nan")
    if not depths:
        return {
            "depth_mean_per_transit": nan,
            "depth_std_per_transit": nan,
            "depth_stability": nan,
            "odd_even_depth_ratio": nan,
        }
    depths, parity = np.asarray(depths), np.asarray(parity)
    mean = float(np.mean(depths))
    stability = float(np.std(depths) / mean) if mean != 0 else nan
    if depths.size == 1:
        stability = 0.0
    odd, even = depths[parity == 1], depths[parity == 0]
    ratio = (
        float(np.mean(odd) / np.mean(even))
        if odd.size and even.size and np.mean(even) != 0
        else nan
    )
    return {
        "depth_mean_per_transit": mean,
        "depth_std_per_transit": float(np.std(depths)),
        "depth_stability": stability,
        "odd_even_depth_ratio": ratio,
    }


ACF_LAG_HOURS = (1, 3, 6, 12, 24)


def ground_acf_mask(nights) -> dict:
    """NaN for every ``acf_lag_<h>h`` column longer than half a night.

    The ACF is taken over the stitched series by sample index, so a lag pairs
    points from different nights, days apart, wherever it crosses a night's
    end; past half the median night span most pairs do. On 3.8-hour nights
    only ``acf_lag_1h`` is kept.
    """
    spans = [np.ptp(night.time) * 24.0 for night in nights if night.time.size]
    span = float(np.median(spans)) if spans else 0.0
    return {f"acf_lag_{hours}h": float("nan") for hours in ACF_LAG_HOURS if hours > span / 2.0}


def ground_detection_statistics(nights, ephemeris: Ephemeris, depth_override=None) -> dict:
    """SES, MES, CDPP and SNR columns for ground nights at a known ephemeris.

    The pipeline's noise model (``cdpp.duration_matched_statistics``) needs
    out-of-transit boxes many T14 long; a 4-hour night around a 2-hour transit
    has almost none, so its SES and MES come out NaN. Here each night is one
    event: SES = depth / error (``night_transit_statistics``) and MES is the
    inverse-variance combination, sum(d / e^2) / sqrt(sum(1 / e^2)), the same
    sum N / sqrt(sum D) form as ``compute_SES_MES`` with no phase scan
    (``max_mes`` = ``MES``). CDPP at 3, 6 and 12 h is the median red-noise-
    scaled point scatter averaged down to that window, in ppm. ``snr_global``
    is ``depth_override`` (the row's depth), else the mean night depth, over
    that noise at T14. Training rows
    made from other light curves for a ground model must be measured with this
    same function.
    """
    per_night = [night_transit_statistics(night, ephemeris) for night in nights]
    usable = [s for s in per_night if np.isfinite(s["depth"]) and np.isfinite(s["error"])]
    nan = float("nan")
    columns = {
        "SES_mean": nan,
        "SES_std": nan,
        "MES": nan,
        "max_ses": nan,
        "max_mes": nan,
        "snr_per_transit_mean": nan,
        "snr_per_transit_std": nan,
        "cdpp_3h": nan,
        "cdpp_6h": nan,
        "cdpp_12h": nan,
        "snr_global": nan,
        "n_ground_nights": float(len(usable)),
    }
    if not usable:
        return columns
    depth = np.array([s["depth"] for s in usable])
    error = np.array([s["error"] for s in usable])
    ses = depth / error
    weights = 1.0 / error**2
    mes = float(np.sum(depth * weights) / math.sqrt(np.sum(weights)))
    noise_per_point = np.array([s["scatter"] * s["beta"] for s in usable])
    cadence = np.array([s["cadence_days"] for s in usable])
    for hours in (3, 6, 12):
        points = (hours / 24.0) / cadence
        columns[f"cdpp_{hours}h"] = float(np.median(noise_per_point / np.sqrt(points)) * 1e6)
    t14_points = ephemeris.duration_days / cadence
    cdpp_t14 = float(np.median(noise_per_point / np.sqrt(t14_points)))
    mean_depth = float(np.mean(depth)) if depth_override is None else float(depth_override)
    columns.update(
        SES_mean=float(np.mean(ses)),
        SES_std=float(np.std(ses)),
        MES=mes,
        max_ses=float(np.max(ses)),
        max_mes=mes,
        snr_per_transit_mean=float(np.mean(ses)),
        snr_per_transit_std=float(np.std(ses)),
        snr_global=mean_depth / cdpp_t14 if cdpp_t14 > 0 else nan,
    )
    return columns


def extract_at_ephemeris(nights, ephemeris: Ephemeris, star=None) -> dict:
    """One feature row for ``nights`` measured at ``ephemeris``: no search.

    Nights are detrended on their own baselines and stitched
    (``stitch_nights``), then measured with the TESS profile at the given
    period, epoch and T14, so shape and depth features come from 29.4-minute
    bins like TESS rows. The detection statistics are replaced by
    ``ground_detection_statistics`` and the depth columns by
    ``ground_depth_features`` (each night's depth at native cadence). Columns
    a few hours per night cannot support (secondary eclipse, odd/even
    significance, phase curve, ACF lags as long as a night) are NaN; centroid
    and crowding columns are always NaN. ``star``
    (``star_from_priors``) fills radius, orbit and stellar-density columns.
    """
    nights = list(nights)
    time, flux = stitch_nights(nights, ephemeris)
    feats, _, _ = _extract_single_candidate_from_arrays(
        time,
        flux,
        refine_duration=False,
        candidate_hint={
            "period": ephemeris.period,
            "t0": ephemeris.t0,
            "duration": ephemeris.duration_days,
        },
        dealias=False,
        search_profile=TESS_PROFILE,
        fixed_ephemeris=True,
    )
    row = dict(feats)
    row.update(ground_depth_features(nights, ephemeris))
    row.update(ground_acf_mask(nights))
    row.update(
        ground_detection_statistics(
            nights, ephemeris, depth_override=row["depth_mean_per_transit"]
        )
    )
    row.update(secondary_limit_features(row))
    row.update(phase_curve_rows(time, flux, [row])[0])
    if star is not None:
        depth = row.get("depth_mean_per_transit", np.nan)
        radius = star["radius_rsun"]
        if np.isfinite(radius) and np.isfinite(depth) and depth >= 0:
            row["planet_radius_rearth"] = radius * 109.1 * math.sqrt(depth)
            row["planet_radius_rjup"] = radius * 9.731 * math.sqrt(depth)
        row.update(orbital_properties(row.get("period_days"), star))
        row.update(
            stellar_density_features(
                row.get("period_days"),
                row.get("duration_days"),
                depth,
                star["logg"],
                radius,
            )
        )
    return row


# --- Exoplanet Watch catalogue -------------------------------------------------


def _prior(priors, key) -> float:
    value = priors.get(key)
    if isinstance(value, dict):
        value = value.get("value")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


@dataclass(frozen=True)
class EpwTarget:
    """One planet of the Exoplanet Watch catalogue and its ground nights."""

    identifier: str
    name: str
    host: str
    ephemeris: Ephemeris
    star: dict
    ground_nights: tuple[str, ...]


def epw_targets(catalogue) -> list[EpwTarget]:
    """Targets of ``exoplanet_watch_results.json`` (a path or the parsed dict).

    The ephemeris is Exoplanet Watch's own fitted one when present, else the
    catalogue prior; T14 and depth come from the priors. Only AAVSO (ground)
    nights are listed: the ``EPW``/``TESS`` reductions are TESS data.
    """
    if not isinstance(catalogue, dict):
        catalogue = json.loads(Path(catalogue).read_text())
    targets = []
    for entry in catalogue.get("targets", []):
        priors = entry.get("priors", {})
        fitted = entry.get("ephemeris") or {}
        period = _prior(fitted, "Period")
        tc = _prior(fitted, "Tc")
        if not (np.isfinite(period) and np.isfinite(tc)):
            period, tc = _prior(priors, "Period"), _prior(priors, "Tc")
        rp_rs = _prior(priors, "Rp/R*")
        ephemeris = Ephemeris(
            period=period,
            t0=tc - BJD_OFFSET,
            duration_days=transit_duration_days(
                period, rp_rs, _prior(priors, "a/R*"), _prior(priors, "inc")
            ),
            depth=rp_rs**2 if np.isfinite(rp_rs) else float("nan"),
        )
        nights = tuple(
            str(observation.get("identifier"))
            for observation in entry.get("observations", [])
            if (observation.get("obscode") or {}).get("org") == "AAVSO"
        )
        targets.append(
            EpwTarget(
                identifier=str(entry.get("identifier")),
                name=str(entry.get("name")),
                host=str(entry.get("host")),
                ephemeris=ephemeris,
                star=star_from_priors(
                    _prior(priors, "T*"), _prior(priors, "LOGG"), _prior(priors, "R*")
                ),
                ground_nights=nights,
            )
        )
    return targets


def night_path(data_dir, target_identifier: str, night_identifier: str) -> Path:
    """Where ``fetch_epw`` stores a night: ``<dir>/<target>/data_<id>_<target>.json``."""
    return Path(data_dir) / target_identifier / f"data_{night_identifier}_{target_identifier}.json"
