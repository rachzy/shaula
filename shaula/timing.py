"""How exact a candidate's period and dip time are, fitted on the finished rows.

The candidate rows keep the ephemeris the search settled on, because every
feature was measured with it. This module runs afterwards, reads the rows and
the same light curve, and returns a separate :class:`CandidateTiming` per row.

Method. A trapezoid with a straight local baseline is slid along the light
curve. At each centre time ``c`` it gives the matched-filter sums ``N(c)`` and
``D(c)``, so a dip of depth ``d`` centred there changes the log likelihood by
``d N(c) - d^2 D(c) / 2``. A period and dip time are scored by adding that up
at every predicted dip that has data, which needs no visible single dips and
notices a predicted dip that is not there. The scan covers every period the
best-covered stretch of data allows, so a wrong count of orbits across a long
gap is found and corrected, or reported when the data cannot settle it.

The noise is measured from the light curve itself: the scatter of the slope of
``N`` away from the transits, against what the fit's own curvature predicts.
That is the quantity a timing error comes from, so correlated noise widens the
errors. When single dips scatter more than their errors allow (transit timing
variations, spots), the excess is fitted as slowly changing clock noise and
the errors grow with it.

A solution whose likelihood peak was not fully resolved is never reported, and
a light curve that would need too much memory or time is not fitted: both give
an empty result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter1d
from scipy.signal import fftconvolve

# BJD (TDB) minus the light curve's own time, by mission.
TIME_SYSTEMS = {
    "Kepler": ("BKJD", 2454833.0),
    "K2": ("BKJD", 2454833.0),
    "TESS": ("BTJD", 2457000.0),
}

SEGMENT_GAP_DAYS = 0.5
# Data stretches closer than this are one cluster: orbits inside a cluster can
# be counted without doubt from the search period.
CLUSTER_GAP_DAYS = 20.0
# Centre-time grid, in T14.
GRID_PER_DURATION = 40
# Local baseline: this many T14 either side of the dip's edges.
FLANK_DURATIONS = 1.25
MAX_PERIOD_CHANGE = 0.01
# The same limit when no stretch of data holds two dips.
MAX_ALIAS_CHANGE = 0.2
# Orbit counts this close in log likelihood are a tie, and the row's wins.
ALIAS_TIE = 1.0
# Shortest period weighed as an alternative orbit count (the search's floor),
# and the odds beyond which more alternatives no longer matter.
MIN_ALIAS_PERIOD = 0.5
ALIAS_CERTAIN = 20.0
# Share of a complete dip's information a dip needs to be used at all.
MIN_DIP_COVERAGE = 0.05
# Signal to noise the dips must keep without the strongest one: a period needs
# at least two dips that are really there.
MIN_REST_SNR = 3.0
SHAPE_SCALES = (0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 2.7)
SHAPE_FINE_SCALES = (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15)
SHAPE_INGRESS = (0.1, 0.25, 0.5, 0.75, 1.0)
# Shapes within this log likelihood of the best one, at most this many, are
# averaged over.
SHAPE_MAX_LOSS = 6.0
MAX_SHAPES = 10
# The fitted errors came out too small on simulated dips in real light curves
# (2026-12-26): by 1.2 in general, and by more when a faint signal is spread
# over many dips, as sqrt(1 + 20 sqrt(dips) / SNR^2).
ERROR_CALIBRATION = 1.2
FAINT_CALIBRATION = 20.0
# Excess dip-time scatter is adopted when it improves the log likelihood by
# this much, on at least this many individually timed dips.
SCATTER_MIN_GAIN = 3.0
SCATTER_MIN_DIPS = 5
SCATTER_MIN_DIP_SNR = 4.0
SCATTER_CORRELATION_DAYS = 100.0
# Solutions refined and weighed against each other, at most.
MAX_SOLUTIONS = 20
# Ceilings for one candidate: grid nodes of one filter (about 80 bytes each)
# and estimated seconds on one core. The estimate counts operations, so the
# same light curve always gets the same answer. Antares stops a job after 5
# minutes without news, and news is sent before each candidate.
MAX_FILTER_NODES = 5_000_000
MAX_FIT_SECONDS = 120.0


@dataclass(frozen=True)
class CandidateTiming:
    """Refined ephemeris of one candidate row, with 1-sigma errors.

    Times are in the light curve's own system, named by ``time_system``; add
    ``bjd_offset`` for BJD (TDB). ``epoch`` is a dip near the middle of the
    timing information, not the row's ``t0``. A dip ``n`` orbits from it is at
    ``epoch + n * period_days`` with variance ``epoch_err_days^2 +
    2 n period_epoch_cov_days2 + n^2 period_err_days^2 + dip_scatter_days^2``
    (``error_at``).

    ``n_dips`` counts the dips with data that were used. ``alias_probability``
    is the chance that the orbits were miscounted across a gap, so that
    another, separate period is the true one; ``period_err_days`` does not
    include it. It weighs P/2, P/3 and 2P only where a gap in the data hides the
    difference, so it is no general test for multiples.
    ``dip_scatter_days`` is the extra dip-time scatter that was needed (0 when
    a steady clock fits). Everything is NaN, and ``n_dips`` 0, when the fit was
    not possible.
    """

    period_days: float = math.nan
    period_err_days: float = math.nan
    epoch: float = math.nan
    epoch_err_days: float = math.nan
    period_epoch_cov_days2: float = math.nan
    n_dips: int = 0
    data_start: float = math.nan
    data_end: float = math.nan
    alias_probability: float = math.nan
    dip_scatter_days: float = math.nan
    time_system: str = ""
    bjd_offset: float = math.nan

    def error_at(self, orbits):
        """1-sigma error, in days, of the dip ``orbits`` orbits from ``epoch``."""
        n = np.asarray(orbits, dtype=float)
        variance = (
            self.epoch_err_days**2
            + 2.0 * n * self.period_epoch_cov_days2
            + (n * self.period_err_days) ** 2
            + self.dip_scatter_days**2
        )
        return np.sqrt(np.maximum(variance, 0.0))


def _segments(time):
    breaks = np.flatnonzero(np.diff(time) > SEGMENT_GAP_DAYS) + 1
    return [
        (int(a), int(b))
        for a, b in zip(np.r_[0, breaks], np.r_[breaks, time.size])
        if b - a >= 10
    ]


def _clean(time, flux, gap):
    """Per-segment relative flux and white-noise weights, gapped points out."""
    out = []
    for start, stop in _segments(time):
        t, f, g = time[start:stop], flux[start:stop], gap[start:stop]
        level = np.median(f)
        if not (np.isfinite(level) and level > 0):
            continue
        f = f / level - 1.0
        noise = 1.4826 * np.median(np.abs(np.diff(f) - np.median(np.diff(f)))) / 2**0.5
        if not (np.isfinite(noise) and noise > 0):
            continue
        out.append((t[~g], f[~g], np.full(int((~g).sum()), noise**-2.0)))
    return [part for part in out if part[0].size >= 10]


def _trapezoid(x, duration, ingress_fraction, cadence):
    """Unit-depth dip, averaged over the exposure."""
    half = 0.5 * duration
    ingress = max(ingress_fraction * half, 1e-9)
    smear = np.linspace(-0.5, 0.5, 9)[:, None] * cadence
    return np.clip((half - np.abs(x[None, :] + smear)) / ingress, 0, 1).mean(axis=0)


def _cost(parts, duration, period, centres=0.0):
    """Grid nodes of one filter and estimated seconds of the whole fit.

    ``centres`` is the number of dip centres the fit will score.
    """
    step = duration / GRID_PER_DURATION
    reach = min((0.5 + FLANK_DURATIONS) * duration, 0.47 * period)
    margin = 2 * max(reach / step, 4) + 6
    nodes = sum((t[-1] - t[0]) / step + margin for t, _, _ in parts)
    # Measured 2026-12-26: about 100 filters are built per fit.
    seconds = 100 * (1.5e-7 * nodes + 2e-4 * len(parts))
    seconds += centres * (3e-8 + 1e-9 * len(parts))
    return nodes, seconds


def _too_large(*args):
    nodes, seconds = _cost(*args)
    return nodes > MAX_FILTER_NODES or seconds > MAX_FIT_SECONDS


class _TooLarge(Exception):
    """A filter would pass ``MAX_FILTER_NODES``."""


class _Filter:
    """``N`` and ``D`` of one dip shape at every centre time, per segment."""

    def __init__(self, parts, duration, width, ingress, period, cadence):
        if _cost(parts, duration, period)[0] > MAX_FILTER_NODES:
            raise _TooLarge
        self.step = duration / GRID_PER_DURATION
        reach = min((0.5 + FLANK_DURATIONS) * duration, 0.47 * period)
        k = max(round(reach / self.step), 4)
        x = np.arange(-k, k + 1) * self.step
        shape = _trapezoid(x, width, ingress, cadence)
        u = x / reach
        self.segments = []
        for t, f, w in parts:
            origin = t[0] - (k + 2) * self.step
            size = int(np.ceil((t[-1] - origin) / self.step)) + k + 4
            position = (t - origin) / self.step
            low = np.floor(position).astype(int)
            high = position - low

            def grid(values, low=low, high=high, size=size):
                # Each point is shared between two nodes: its mean time is kept.
                return np.bincount(low, values * (1 - high), size) + np.bincount(
                    low + 1, values * high, size
                )

            gw, gf = grid(w), grid(w * f)

            def slide(series, kernel):
                return fftconvolve(series, kernel[::-1], mode="same")

            ones = np.ones_like(u)
            s0, s1, s2 = slide(gw, ones), slide(gw, u), slide(gw, u * u)
            a0, a1 = slide(gw, shape), slide(gw, shape * u)
            b0, b1 = slide(gf, ones), slide(gf, u)
            aa, ab = slide(gw, shape * shape), slide(gf, shape)
            det = s0 * s2 - s1 * s1
            good = (s0 > 0) & (det > 1e-6 * s0 * s0)
            det = np.where(good, det, 1.0)
            c0 = (s2 * a0 - s1 * a1) / det
            c1 = (s0 * a1 - s1 * a0) / det
            d = np.where(good, aa - c0 * a0 - c1 * a1, 0.0)
            n = np.where(good, -(ab - c0 * b0 - c1 * b1), 0.0)
            full = np.percentile(d, 95)
            self.segments.append(
                {
                    "origin": origin,
                    "end": origin + (size - 1) * self.step,
                    "N": n,
                    "D": d,
                    "full": full,
                }
            )
        self.finish()

    def finish(self):
        for s in self.segments:
            s["Nf"], s["Df"] = spline_filter1d(s["N"]), spline_filter1d(s["D"])

    def rescale_noise(self, shape_curvature, period, epoch, duration):
        """Scale each segment to its measured timing noise (never below white)."""
        factors = []
        for s in self.segments:
            centre = s["origin"] + np.arange(s["N"].size) * self.step
            away = np.abs(_phase(centre, period, epoch)) > 1.25 * duration
            use = away & (s["D"] > 0.8 * s["full"])
            slope = np.gradient(s["N"], self.step)
            if use.sum() < 5 * GRID_PER_DURATION:
                factors.append(np.nan)
                continue
            slope = slope[use] - np.median(slope[use])
            scatter = 1.4826 * np.median(np.abs(slope))
            # Noise bursts count (rms), single wild points do not (the clip).
            scatter = max(scatter, np.std(np.clip(slope, -5 * scatter, 5 * scatter)))
            factors.append(scatter**2 / (shape_curvature * s["full"]))
        factors = np.array(factors)
        typical = np.nanmedian(factors) if np.any(np.isfinite(factors)) else 1.0
        factors = np.maximum(np.where(np.isfinite(factors), factors, typical), 1.0)
        for s, factor in zip(self.segments, factors):
            for key in ("N", "D", "full"):
                s[key] = s[key] / factor
        self.finish()

    def at(self, centres, order=3):
        """``N`` and ``D`` at any array of centre times (0 without data)."""
        n, d = np.zeros(centres.shape), np.zeros(centres.shape)
        for s in self.segments:
            inside = (centres > s["origin"]) & (centres < s["end"])
            if not np.any(inside):
                continue
            where = (centres[inside] - s["origin"]) / self.step
            if order == 1:
                low = where.astype(int)
                high = where - low
                dip_n = s["N"][low] * (1 - high) + s["N"][low + 1] * high
                dip_d = s["D"][low] * (1 - high) + s["D"][low + 1] * high
            else:
                dip_n = map_coordinates(s["Nf"], [where], prefilter=False)
                dip_d = map_coordinates(s["Df"], [where], prefilter=False)
            # A sliver of a dip says nothing and is where interpolation rings.
            covered = dip_d > MIN_DIP_COVERAGE * s["full"]
            # Added, not set: a dip can touch the data on both sides of a gap.
            n[inside] += np.where(covered, dip_n, 0.0)
            d[inside] += np.where(covered, dip_d, 0.0)
        return n, d

    def orbits(self, period, epoch, slack):
        """Orbit numbers whose dip can fall on data."""
        found = []
        for s in self.segments:
            first = np.ceil((s["origin"] - slack - epoch) / period)
            last = np.floor((s["end"] + slack - epoch) / period)
            found.append(np.arange(first, last + 1))
        return np.unique(np.concatenate(found)) if found else np.empty(0)


def _phase(time, period, epoch):
    return (time - epoch + 0.5 * period) % period - 0.5 * period


def _score(filt, orbits, periods, epochs, order=3):
    """Log likelihood gain on a (period, epoch) grid, best depth at each node."""
    total_n = np.zeros((periods.size, epochs.size))
    total_d = np.zeros_like(total_n)
    block = max(1, int(2e6 // max(periods.size * epochs.size, 1)))
    for start in range(0, orbits.size, block):
        some = orbits[start : start + block]
        centres = (
            epochs[None, :, None] + periods[:, None, None] * some[None, None, :]
        )
        n, d = filt.at(centres, order)
        total_n += n.sum(axis=2)
        total_d += d.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(total_d > 0, np.maximum(total_n, 0) ** 2 / (2 * total_d), 0.0)
        depth = np.where(total_d > 0, total_n / total_d, 0.0)
    return gain, depth


def _shape_curvature(duration, width, ingress, cadence):
    """Curvature of the matched filter at its peak, per unit of ``D``."""
    step = width / 400.0
    reach = (0.5 + FLANK_DURATIONS) * duration
    x = np.arange(-reach, reach + step, step)
    shape = _trapezoid(x, width, ingress, cadence)
    slope = np.gradient(shape, step)
    base = np.column_stack([np.ones_like(x), x])

    def project(v):
        return v - base @ np.linalg.lstsq(base, v, rcond=None)[0]

    return float(np.sum(project(slope) ** 2) / np.sum(project(shape) ** 2))


def _best_cluster(filt, orbits, period, epoch):
    """The stretch of data that holds the most timing information."""
    centres = epoch + orbits * period
    _, d = filt.at(centres)
    if not np.any(d > 0):
        return None
    centres, orbits, d = centres[d > 0], orbits[d > 0], d[d > 0]
    cut = np.flatnonzero(np.diff(centres) > max(CLUSTER_GAP_DAYS, 1.5 * period)) + 1
    groups = np.split(np.arange(orbits.size), cut)
    best = max(groups, key=lambda g: d[g].sum() * (1 + np.ptp(orbits[g]) ** 2))
    middle = np.average(orbits[best], weights=d[best])
    return round(middle), float(np.ptp(orbits[best]))


def _climb(filt, orbits, period, middle_time, step_p, step_e):
    """Walk from a scan node to the top of its peak: gain, period, time."""
    x = np.linspace(-1.5, 1.5, 7)
    small = step_p / 100
    for _ in range(30):
        gain, _ = _score(filt, orbits, period + step_p * x, middle_time + step_e * x)
        i, j = np.unravel_index(np.argmax(gain), gain.shape)
        period, middle_time = period + step_p * x[i], middle_time + step_e * x[j]
        if 0 < i < x.size - 1 and 0 < j < x.size - 1:
            step_p, step_e = 0.4 * step_p, 0.4 * step_e
            if step_p < small:
                break
    return float(gain.max()), float(period), float(middle_time)


def _local_posterior(filt, orbits, period, middle_time, sigma_p, sigma_e):
    """Mean and covariance of the likelihood around one solution.

    ``orbits`` are counted from the information-weighted middle of the dips
    (not a whole number), where period and time are nearly independent.
    ``None`` when the grid never settled on the peak: its spread would then
    describe the grid, not the likelihood.
    """
    x = np.linspace(-5, 5, 41)
    for _ in range(40):
        gain, depth = _score(
            filt, orbits, period + sigma_p * x, middle_time + sigma_e * x
        )
        peak = np.unravel_index(np.argmax(gain), gain.shape)
        edge = [i < 2 or i > x.size - 3 for i in peak]
        if any(edge):
            # The peak is outside: follow it, and never narrow the grid here.
            period = period + sigma_p * x[peak[0]]
            middle_time = middle_time + sigma_e * x[peak[1]]
            sigma_p, sigma_e = (
                sigma * (1.5 if out else 1.0)
                for sigma, out in zip((sigma_p, sigma_e), edge)
            )
            continue
        weight = np.exp(gain - gain.max())
        total = weight.sum()
        mp, me = (weight.sum(1) @ x) / total, (weight.sum(0) @ x) / total
        vp = (weight.sum(1) @ (x - mp) ** 2) / total
        ve = (weight.sum(0) @ (x - me) ** 2) / total
        cov = ((x - mp) @ weight @ (x - me)) / total
        period, middle_time = period + mp * sigma_p, middle_time + me * sigma_e
        covariance = np.array(
            [
                [vp * sigma_p**2, cov * sigma_p * sigma_e],
                [cov * sigma_p * sigma_e, ve * sigma_e**2],
            ]
        )
        # One grid step is 0.25; a narrower peak is not resolved yet.
        ratio_p = min(max(math.sqrt(vp), 0.25), 2.0)
        ratio_e = min(max(math.sqrt(ve), 0.25), 2.0)
        settled = all(0.6 < ratio < 1.6 for ratio in (ratio_p, ratio_e))
        if settled and abs(mp) < 0.5 and abs(me) < 0.5:
            log_mass = gain.max() + math.log(total) + math.log(sigma_p * sigma_e)
            return period, middle_time, covariance, float(depth[peak]), float(log_mass)
        sigma_p, sigma_e = sigma_p * ratio_p, sigma_e * ratio_e
    return None


def _shift_origin(covariance, orbits):
    """Covariance of (period, time) for the dip ``orbits`` further on."""
    move = np.array([[1.0, 0.0], [orbits, 1.0]])
    return move @ covariance @ move.T


def _never_below(covariance, floor):
    """Scale ``covariance`` up until no dip's error is smaller than ``floor``'s."""
    if not (np.all(np.isfinite(covariance)) and np.all(np.isfinite(floor))):
        return covariance
    # In units of the floor's own errors, for a well-conditioned comparison.
    unit = np.sqrt(np.diag(floor))
    unit = np.where(unit > 0, unit, 1.0)
    scale = np.outer(unit, unit)
    try:
        ratio = np.linalg.solve(covariance / scale, floor / scale)
        factor = float(np.max(np.linalg.eigvals(ratio).real))
    except np.linalg.LinAlgError:
        return covariance
    return covariance * max(1.0, factor)


def _dip_times(filt, orbits, period, epoch, depth, duration):
    """Individual dip times and errors where a single dip is clear enough."""
    clear = depth * np.sqrt(filt.at(epoch + orbits * period)[1]) >= SCATTER_MIN_DIP_SNR
    orbits = orbits[clear]
    shift, error = np.zeros(orbits.size), np.full(orbits.size, 0.3 * duration)
    x = np.linspace(-5, 5, 61)
    for _ in range(8):
        offsets = shift[:, None] + error[:, None] * x
        n, d = filt.at((epoch + orbits * period)[:, None] + offsets)
        gain = depth * n - 0.5 * depth**2 * d
        gain[np.abs(offsets) > 0.75 * duration] = -np.inf
        weight = np.exp(gain - gain.max(axis=1, keepdims=True))
        weight /= weight.sum(axis=1, keepdims=True)
        mean = weight @ x
        spread = np.sqrt(np.maximum((weight * (x - mean[:, None]) ** 2).sum(1), 0))
        shift, last = shift + mean * error, error
        error = error * np.clip(spread, 0.25, 2.0)
    error = last * spread
    kept = (error < 0.2 * duration) & (error > 0) & (np.abs(shift) < 0.6 * duration)
    return orbits[kept], shift[kept], error[kept]


def _misfit(parts, timed, orbits, period, epoch, depth, shape):
    """How much worse the dip shape fits inside the dips than beside them.

    The ratio of mean squared residuals, never below 1, with each point inside
    weighted by its share of the timing information. On very clean data the
    points show that no trapezoid is exactly right (limb darkening, long
    exposures, spots), and white noise alone would give errors far too small.
    Each clear dip is centred on its own time, so timing variations are not
    taken for a wrong shape.
    """
    duration, width, ingress, cadence = shape
    step = duration / GRID_PER_DURATION
    reach = (0.5 + FLANK_DURATIONS) * duration
    if reach > 0.47 * period:
        reach = 0.47 * period
    k = max(round(reach / step), 4)
    nodes = np.arange(-k, k + 1) * step
    model = _trapezoid(nodes, width, ingress, cadence)
    slope = np.gradient(model, step)
    shifts = dict(zip(timed[0].tolist(), timed[1].tolist()))
    if orbits.size > 400:
        orbits = orbits[np.linspace(0, orbits.size - 1, 400).astype(int)]
    squares, freedom = np.zeros(2), np.zeros(2)
    for t, f, w in parts:
        for orbit in orbits:
            shift = shifts.get(float(orbit))
            centre = epoch + orbit * period + (shift or 0.0)
            a, b = np.searchsorted(t, [centre - reach, centre + reach])
            if b - a < 6:
                continue
            x = t[a:b] - centre
            steep = np.interp(x, nodes, slope) * step
            columns = [np.ones_like(x), x / reach]
            if shift is not None:
                columns.append(steep)
            basis = np.linalg.svd(np.column_stack(columns), full_matrices=False)
            basis = basis[0][:, basis[1] > 1e-6 * basis[1][0]]
            y = f[a:b] + depth * np.interp(x, nodes, model)
            left = w[a:b] * (y - basis @ (basis.T @ y)) ** 2
            free = 1.0 - np.sum(basis**2, axis=1)
            inside = np.abs(x) < 0.5 * (width + cadence)
            # A point counts by what it says about the dip's time, so the steep
            # edges count most: that is where a wrong shape shifts the time.
            for i, share in enumerate((inside * steep**2, ~inside * 1.0)):
                squares[i] += share @ left
                freedom[i] += share @ free
    if not np.all(freedom > 0):
        return 1.0
    inner, outer = squares / freedom
    return max(1.0, float(inner / max(outer, 1.0)))


def _clock_scatter(orbits, shift, error, period):
    """Fit extra, slowly changing clock noise; ``None`` if a steady clock fits."""
    if orbits.size < SCATTER_MIN_DIPS:
        return None
    if orbits.size > 400:
        keep = np.linspace(0, orbits.size - 1, 400).astype(int)
        orbits, shift, error = orbits[keep], shift[keep], error[keep]
    design = np.column_stack([orbits, np.ones(orbits.size)])
    lag = np.abs(orbits[:, None] - orbits[None, :]) * period
    # Half is shared by neighbouring dips, half is independent.
    kernel = 0.5 * np.exp(-lag / SCATTER_CORRELATION_DAYS) + 0.5 * np.eye(orbits.size)

    def solve(scatter):
        c = np.diag(error**2) + scatter**2 * kernel
        low = np.linalg.cholesky(c)
        a, b = np.linalg.solve(low, design), np.linalg.solve(low, shift)
        cov = np.linalg.inv(a.T @ a)
        beta = cov @ (a.T @ b)
        value = -0.5 * np.sum((b - a @ beta) ** 2) - np.log(np.diag(low)).sum()
        value += 0.5 * np.linalg.slogdet(cov)[1]
        return value, beta, cov

    steady = solve(0.0)[0]
    trials = np.median(error) * np.geomspace(0.1, 300, 60)
    fits = [solve(s) for s in trials]
    best = int(np.argmax([f[0] for f in fits]))
    if fits[best][0] - steady < SCATTER_MIN_GAIN:
        return None
    return float(trials[best]), fits[best][1], fits[best][2]


def fit_timing(
    time, flux, period, t0, duration, *, gap_mask=None, mission=""
) -> CandidateTiming:
    """Refine one ephemeris on a normalised light curve and measure its errors.

    ``gap_mask`` marks points to leave out, such as other candidates' dips.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    system, offset = TIME_SYSTEMS.get(mission, ("", math.nan))
    valid = np.isfinite(time) & np.isfinite(flux)
    ends = (
        (float(time[valid].min()), float(time[valid].max()))
        if valid.any()
        else (math.nan, math.nan)
    )
    nothing = CandidateTiming(
        data_start=ends[0], data_end=ends[1], time_system=system, bjd_offset=offset
    )
    if not (
        all(np.isfinite(v) for v in (period, t0, duration))
        and period > 0
        and 0 < duration < 0.5 * period
        and valid.sum() >= 50
    ):
        return nothing
    gap = np.zeros(time.shape, bool) if gap_mask is None else np.asarray(gap_mask, bool)
    try:
        fit = _fit(time[valid], flux[valid], gap[valid], period, t0, duration)
    except _TooLarge:
        fit = None
    return nothing if fit is None else replace(nothing, **fit)


def _fit(time, flux, gap, period, t0, duration):
    """The fitted fields of :class:`CandidateTiming`, or ``None``."""
    order = np.argsort(time, kind="stable")
    time, flux, gap = time[order], flux[order], gap[order]
    cadence = float(np.median(np.diff(time)))
    parts = _clean(time, flux, gap)
    if not parts or _too_large(parts, duration, period):
        return None

    def build(width, ingress, at_period, at_epoch):
        filt = _Filter(parts, duration, width, ingress, at_period, cadence)
        curvature = _shape_curvature(duration, width, ingress, cadence)
        filt.rescale_noise(curvature, at_period, at_epoch, duration)
        return filt, curvature

    filt, curvature = build(duration, 0.4, period, t0)
    orbits = filt.orbits(period, t0, 0.0)
    cluster = _best_cluster(filt, orbits, period, t0)
    if cluster is None:
        return None
    middle, cycles = cluster
    epoch = t0 + middle * period

    # Every period that keeps the best stretch of data in step within T14.
    limit = MAX_PERIOD_CHANGE * period
    if cycles > 0:
        limit = min(limit, 2.0 * duration / cycles)
    else:
        # No two dips close together: the neighbouring orbit counts must be
        # inside the scan, or their period would look certain.
        reach = max(float(np.max(np.abs(orbits - middle))), 1.0)
        limit = min(max(limit, 1.5 * period / reach), MAX_ALIAS_CHANGE * period)
    slack = np.max(np.abs(orbits - middle)) * limit + duration
    orbits = filt.orbits(period, epoch, slack)
    far = max(float(np.max(np.abs(orbits))), 1.0)
    count = int(max(2 * limit * far / (duration / 10), 41)) | 1
    # Two scans, then the refinement of the separate solutions.
    centres = orbits.size * (62.0 * count + 2e5)
    if _too_large(parts, duration, period, centres):
        return None
    periods = period + np.linspace(-limit, limit, count)
    epochs = epoch + np.linspace(-0.75, 0.75, 31) * duration

    def middle_and_errors(filt, curvature, p, e, orbits=orbits):
        n, d = filt.at(e + orbits * p)
        depth = max(n.sum() / max(d.sum(), 1e-300), 1e-12)
        info = depth**2 * curvature * d
        total = info.sum()
        if not total > 0:
            return None
        centre = info @ orbits / total
        spread = max(info @ (orbits - centre) ** 2, 1e-3 * total)
        return centre, min(spread**-0.5, 0.2 * duration), min(
            total**-0.5, 0.2 * duration
        )

    step_p, step_e = periods[1] - periods[0], epochs[1] - epochs[0]

    def climb(filt, curvature, p, e):
        """Top of the peak at a scan node: gain, period, epoch."""
        start = middle_and_errors(filt, curvature, p, e)
        if start is None:
            return None
        centre = start[0]
        top, p, e = _climb(filt, orbits - centre, p, e + centre * p, step_p, step_e)
        return top, p, e - centre * p

    width, ingress = duration, 0.4
    for attempt in range(2):
        gain = np.concatenate(
            [
                _score(filt, orbits, chunk, epochs, order=1)[0]
                for chunk in np.array_split(periods, max(1, count // 200))
            ]
        )
        if not gain.max() > 0:
            return None
        row, column = np.unravel_index(np.argmax(gain), gain.shape)
        best = climb(filt, curvature, float(periods[row]), float(epochs[column]))
        if best is None:
            return None
        _, best_period, best_epoch = best
        scanned = width
        # Fit the dip's shape there, then rebuild the filter around its width.
        for scales in (SHAPE_SCALES, SHAPE_FINE_SCALES):
            # The grid step follows the width, which may just have shrunk.
            if _too_large(parts, width, period, centres):
                return None
            shapes = []
            for scale in scales:
                if scale * width >= 0.45 * period:
                    continue
                for trial in SHAPE_INGRESS:
                    shape = _Filter(
                        parts, width, scale * width, trial, period, cadence
                    )
                    shifts = best_epoch + np.linspace(-0.25, 0.25, 21) * width
                    values = _score(shape, orbits, np.array([best_period]), shifts)[0]
                    shift = float(shifts[int(np.argmax(values))])
                    shapes.append((float(values.max()), scale * width, trial, shift))
            _, width, ingress, best_epoch = max(shapes)
        duration = width
        if _too_large(parts, duration, period, centres):
            return None
        filt, curvature = build(width, ingress, best_period, best_epoch)
        # A scan with a badly wrong width can settle on the wrong period.
        if attempt or 0.75 < width / scanned < 1.33:
            break

    # The data's own verdict on the shape. The filter stays as it is; only the
    # errors and the odds between solutions use the misfit, and only to widen.
    n, d = filt.at(best_epoch + orbits * best_period)
    depth = n.sum() / max(d.sum(), 1e-300)
    if not depth > 0:
        return None
    timed = _dip_times(filt, orbits, best_period, best_epoch, depth, duration)
    shape = (duration, width, ingress, cadence)
    misfit = _misfit(parts, timed, orbits, best_period, best_epoch, depth, shape)

    def odds(difference):
        """A log likelihood difference, less decisive when the shape is wrong."""
        return min(difference / misfit if difference < 0 else difference, 50.0)

    # Every separate solution that could still be the right one. The scan's
    # nodes can miss a sharp peak's top by a good part of its height, so each is
    # climbed before they are compared.
    ridge = gain.max(axis=1)
    peaks = [
        i
        for i in range(count)
        if ridge[i] == ridge[max(0, i - 4) : i + 5].max()
        and ridge[i] > ridge.max() - max(15.0, 0.3 * ridge.max())
    ]
    climbed = []
    for index in sorted(peaks, key=lambda i: -ridge[i])[: 5 * MAX_SOLUTIONS]:
        p, e = float(periods[index]), float(epochs[int(np.argmax(gain[index]))])
        found = climb(filt, curvature, p, e)
        if found is not None:
            climbed.append(found)
    climbed.sort(reverse=True)
    separate = []
    for found in climbed:
        if found[0] < climbed[0][0] - 15.0 * misfit or len(separate) == MAX_SOLUTIONS:
            break
        if all(abs(found[1] - kept[1]) * far > 0.25 * duration for kept in separate):
            separate.append(found)
    solutions = []
    for height, p, e in separate:
        start = middle_and_errors(filt, curvature, p, e)
        if start is None:
            continue
        centre, sigma_p, sigma_e = start
        fit = _local_posterior(
            filt, orbits - centre, p, e + centre * p, sigma_p, sigma_e
        )
        if fit is None:
            # Leaving a likely solution out would make the others look certain.
            if height > separate[0][0] - 10.0 * misfit:
                return None
            continue
        p, e, covariance, depth, log_mass = fit
        if abs(p - period) <= 1.2 * limit and depth > 0:
            # Back to a whole dip: time(m) = e + (m - centre) p.
            whole = round(centre)
            solutions.append(
                (
                    p,
                    e - centre * p,
                    _shift_origin(covariance, whole - centre),
                    depth,
                    log_mass,
                    whole,
                )
            )
    if not solutions:
        return None
    top = max(s[4] for s in solutions)
    solutions.sort(
        key=lambda s: (s[4] < top - ALIAS_TIE, abs(s[0] - period), -s[4])
        if s[4] >= top - ALIAS_TIE
        else (True, -s[4], 0.0)
    )
    best_period, best_epoch, covariance, depth, log_mass, whole = solutions[0]
    others = {}
    for p, _, _, _, mass, _ in solutions[1:]:
        if abs(p - best_period) * far > 0.5 * duration:
            others[round(p / (0.1 * duration / far))] = mass
    other = sum(math.exp(odds(m - log_mass)) for m in others.values())

    # Orbit counts further away. Neighbouring dips with data, ``apart`` orbits
    # from each other, also fit any other whole number of orbits between them,
    # unless a dip is then missing from the data somewhere.
    n, d = filt.at(best_epoch + orbits * best_period)
    height = max(n.sum(), 0.0) ** 2 / (2 * max(d.sum(), 1e-300))
    seen = np.flatnonzero(d > 0.5 * d.max())
    if seen.size > 1:
        nearest = int(np.argmin(np.diff(orbits[seen])))
        start = float(orbits[seen[nearest]])
        apart = round(float(orbits[seen[nearest + 1]]) - start)
        between, anchor = apart * best_period, best_epoch + start * best_period
        most = int(between / max(MIN_ALIAS_PERIOD, 4.0 * duration))
        for cycles in sorted(range(1, most + 1), key=lambda k: abs(k - apart)):
            trial = between / cycles
            if cycles == apart or abs(trial - period) <= limit:
                continue
            if other > ALIAS_CERTAIN:
                break
            numbers = filt.orbits(trial, anchor, duration)
            reach = max(float(np.max(np.abs(numbers))), 1.0)
            # With consecutive dips every other dip follows the pair. Without,
            # the count in a longer gap is free too, within the pair's step.
            wide = 0.0 if apart == 1 else duration / cycles
            steps = int(2 * wide * reach / (duration / 10)) | 1
            offsets = np.linspace(-0.3, 0.3, 7) * duration
            centres += numbers.size * 7.0 * steps
            if _too_large(parts, duration, period, centres):
                return None
            trials = trial + np.linspace(-wide, wide, steps) if steps > 1 else (
                np.array([trial])
            )
            scan = np.concatenate(
                [
                    _score(filt, numbers, chunk, anchor + offsets, order=1)[0]
                    for chunk in np.array_split(trials, max(1, steps // 200))
                ]
            )
            if scan.max() < 0.7 * height - 15.0 * misfit:
                continue
            # Only a count that survives the scan costs a refinement.
            centres += numbers.size * 1e4
            if _too_large(parts, duration, period, centres):
                return None
            row, column = np.unravel_index(np.argmax(scan), scan.shape)
            p, e = float(trials[row]), float(anchor + offsets[column])
            guess = middle_and_errors(filt, curvature, p, e, numbers)
            if guess is None:
                continue
            centre, sigma_p, sigma_e = guess
            top, p, e = _climb(
                filt,
                numbers - centre,
                p,
                e + centre * p,
                duration / 10 / reach,
                0.1 * duration,
            )
            if top < height - 15.0 * misfit:
                continue
            fit = _local_posterior(filt, numbers - centre, p, e, sigma_p, sigma_e)
            # Equal odds per unit of log period, whatever the period.
            mass = (
                log_mass + top - height
                if fit is None
                else fit[4] - math.log(p / best_period)
            )
            other += math.exp(odds(mass - log_mass))

    # The scatter of single dips is judged at this ephemeris and with the plain
    # errors, so that the misfit cannot hide it.
    timed = _dip_times(filt, orbits, best_period, best_epoch, depth, duration)
    extra = _clock_scatter(*timed, best_period)
    first_period, first_epoch = best_period, best_epoch

    # Other shapes that fit about as well give other times: average over them.
    top = max(shapes)[0]
    start = middle_and_errors(filt, curvature, best_period, best_epoch)
    if start is None:
        return None
    centre = start[0]
    likely = sorted(shapes, reverse=True)[1:]
    covariance = _shift_origin(covariance, centre - whole)
    fits = [(log_mass, best_period, best_epoch + centre * best_period, covariance)]
    plain = 1
    for value, shape_width, shape_ingress, _ in likely[:MAX_SHAPES]:
        if value < top - SHAPE_MAX_LOSS * misfit:
            break
        other_filt, other_curvature = build(
            shape_width, shape_ingress, best_period, best_epoch
        )
        start = middle_and_errors(
            other_filt, other_curvature, best_period, best_epoch
        )
        if start is None:
            continue
        fit = _local_posterior(
            other_filt,
            orbits - centre,
            best_period,
            best_epoch + centre * best_period,
            *start[1:],
        )
        if fit is None:
            continue
        p, e, cov, _, mass = fit
        if abs(p - best_period) * far < 0.5 * duration:
            fits.append((mass, p, e, cov))
            plain += value >= top - SHAPE_MAX_LOSS

    def average(fits, misfit):
        share = np.array([f[0] for f in fits])
        share = np.exp((share - share.max()) / misfit)
        share /= share.sum()
        points = np.array([[f[1], f[2]] for f in fits])
        mean = share @ points
        away = points - mean
        within = np.einsum("i,ijk->jk", share, np.array([f[3] for f in fits]))
        return mean, misfit * within + (share[:, None] * away).T @ away

    mean, covariance = average(fits, misfit)
    covariance = _never_below(covariance, average(fits[:plain], 1.0)[1])
    covariance = _shift_origin(covariance, whole - centre)
    best_period, best_epoch = float(mean[0]), float(mean[1] - centre * mean[0])
    n, d = filt.at(best_epoch + orbits * best_period)
    snr2 = max(n.sum(), 0.0) ** 2 / max(d.sum(), 1e-300)
    if not snr2 > 0:
        return None
    faint = FAINT_CALIBRATION * math.sqrt(np.sum(d > 0)) * misfit / snr2
    covariance = covariance * ERROR_CALIBRATION**2 * (1.0 + faint)

    scatter = 0.0
    if extra is not None:
        steady = covariance
        scatter, shift, covariance = extra
        # From orbit 0 to the whole dip the steady fit is already tied to.
        covariance = _shift_origin(covariance, whole)
        # Never surer than the steady clock, which also carries the dip's shape.
        covariance = covariance * max(
            1.0, float(np.max(np.diag(steady) / np.diag(covariance)))
        )
        best_period, best_epoch = first_period + shift[0], first_epoch + shift[1]

    if not (np.all(np.isfinite(covariance)) and covariance[0, 0] > 0):
        return None
    # Move the epoch to the dip where the two errors are least linked.
    move = round(-covariance[0, 1] / covariance[0, 0])
    last = np.array([move, 1.0])
    epoch_variance = float(last @ covariance @ last)
    linked = float(covariance[0, 1] + move * covariance[0, 0])
    n, d = filt.at(best_epoch + orbits * best_period)
    n, d = n[d > 0], d[d > 0]
    if d.size < 2:
        return None
    rest = np.arange(d.size) != np.argmax(n / np.sqrt(d))
    if n[rest].sum() < MIN_REST_SNR * math.sqrt(misfit * d[rest].sum()):
        return None
    return dict(
        period_days=float(best_period),
        period_err_days=float(math.sqrt(covariance[0, 0])),
        epoch=float(best_epoch + (whole + move) * best_period),
        epoch_err_days=math.sqrt(max(epoch_variance, 0.0)),
        period_epoch_cov_days2=linked,
        n_dips=int(d.size),
        alias_probability=float(other / (1.0 + other)),
        dip_scatter_days=scatter,
    )


def timing_for_rows(
    time, flux, rows, mission="", bjd_offset=None, progress=None
) -> list[CandidateTiming]:
    """One :class:`CandidateTiming` per candidate row, in the same order.

    The rows are only read. Other reported candidates' dips are left out.
    Without ``bjd_offset`` the times are in the mission's own system, as in
    every archive download. A given offset must be one of ``TIME_SYSTEMS``;
    any other (NaN for unknown) gives empty results, since a dip time with an
    unknown zero point is no use.

    ``progress(number, total)`` is called before each candidate and may raise to
    cancel. Nothing else raises: the rows are finished by now, and a failed
    extra must not lose them.
    """
    if bjd_offset is None:
        system, offset = TIME_SYSTEMS.get(mission, ("", math.nan))
    else:
        known = {value: name for name, value in TIME_SYSTEMS.values()}
        if bjd_offset not in known:
            return [CandidateTiming() for _ in rows]
        system, offset = known[bjd_offset], float(bjd_offset)
    nothing = CandidateTiming(time_system=system, bjd_offset=offset)
    try:
        from .extract_feats import _float_or_nan, sibling_gap_masks

        time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
        valid = np.isfinite(time) & np.isfinite(flux)
        if valid.any():
            nothing = replace(
                nothing,
                data_start=float(time[valid].min()),
                data_end=float(time[valid].max()),
            )
        gaps = sibling_gap_masks(time, rows)
    except Exception as error:
        print(f"Timing fits failed: {error!r}")
        return [nothing for _ in rows]
    fits = []
    for number, (row, gap) in enumerate(zip(rows, gaps, strict=True), 1):
        if progress is not None:
            # Outside the try: the caller cancels by raising here.
            progress(number, len(rows))
        try:
            ephemeris = [
                _float_or_nan(row.get(key))
                for key in ("period_days", "t0", "duration_days")
            ]
            fit = fit_timing(time, flux, *ephemeris, gap_mask=gap)
            fit = replace(fit, time_system=system, bjd_offset=offset)
        except Exception as error:
            print(f"Timing fit failed for one candidate: {error!r}")
            fit = nothing
        fits.append(fit)
    return fits
