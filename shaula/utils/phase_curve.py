"""Out-of-transit phase curve at a candidate's period: ellipsoidal, beaming, reflection.

A stellar companion on a short orbit raises tides on the star (ellipsoidal
variation, two minima per orbit, at the eclipses), Doppler-boosts its light
(beaming, a maximum a quarter orbit after the transit) and is lit by it
(reflection, a maximum at phase 0.5). A planet's ellipsoidal and beaming
signals are a few ppm at most, except for the most massive hot Jupiters,
while a stellar companion at P < 10 d gives tens to hundreds of ppm (Shporer
2017, PASP 129, 072001).

The fit is one linear least-squares problem per candidate: per segment (split
at gaps over ``SEGMENT_GAP_DAYS``) a Legendre polynomial whose wiggles are no
shorter than ``TREND_MIN_SCALE_PERIODS`` x P, which follows the slow trend
without absorbing harmonics of P, plus the three harmonics, all fitted
together on the out-of-transit flux. The transits, phase 0.5 and the other
candidates' transits are left out. The input must keep P-scale variability:
the normalised light curve (PDCSAP), never the search's flattened flux.

Signs are physical: ``ellipsoidal_amp_ppm`` is A in -A cos(4 pi phi),
``beaming_amp_ppm`` is A in +A sin(2 pi phi) and ``reflection_amp_ppm`` is A
in -A cos(2 pi phi), with phi = 0 at mid-transit. A companion gives positive
values; noise scatters around 0.

Each ``*_snr`` is the amplitude over its error. The white-noise error from the
fit is inflated by the red-noise factor beta of the residuals binned at P / 8
(the timescale of the harmonics), so starspots and residual systematics do not
read as a detection. A rotating spotted star whose rotation period is P or P / 2
still shows a real, significant signal here: these columns separate a phase
curve from flat out-of-transit flux, not a companion from spots.
"""

from __future__ import annotations

import numpy as np

PHASE_CURVE_COLUMNS = (
    "ellipsoidal_amp_ppm",
    "ellipsoidal_snr",
    "beaming_amp_ppm",
    "beaming_snr",
    "reflection_amp_ppm",
    "reflection_snr",
    "ellipsoidal_depth_ratio",
)

SEGMENT_GAP_DAYS = 0.5
# Polynomial wiggles no shorter than this many periods (the ellipsoidal
# signal repeats every P / 2).
TREND_MIN_SCALE_PERIODS = 2.0
MAX_TREND_DEGREE = 12
# Data are binned to at most this, or P / PHASE_BINS_PER_PERIOD if shorter.
MAX_BIN_DAYS = 0.5 / 24.0
PHASE_BINS_PER_PERIOD = 50
# Left out around each transit and phase 0.5, in T14 from mid-event.
ECLIPSE_HALF_WIDTH_DURATIONS = 1.0
# The fit needs this many whole orbits of usable out-of-transit data.
MIN_ORBITS = 2.0
MIN_BINS = 50
SIGMA_CLIP = 5.0


def _nan_result() -> dict:
    return {column: np.nan for column in PHASE_CURVE_COLUMNS}


def _phase_distance(time, period, t0):
    """Signed time from the nearest event of the ephemeris."""
    return (time - t0 + 0.5 * period) % period - 0.5 * period


def _segments(time: np.ndarray) -> np.ndarray:
    breaks = np.flatnonzero(np.diff(time) > SEGMENT_GAP_DAYS) + 1
    labels = np.zeros(time.size, dtype=int)
    for start in breaks:
        labels[start:] += 1
    return labels


def _bin(time, flux, segment, width):
    """Mean-bin inside each segment; returns time, flux, segment, counts."""
    out_t, out_f, out_s, out_n = [], [], [], []
    for label in np.unique(segment):
        sel = segment == label
        t = time[sel]
        f = flux[sel]
        index = np.floor((t - t[0]) / width).astype(int)
        counts = np.bincount(index)
        keep = counts > 0
        out_t.append((np.bincount(index, weights=t)[keep]) / counts[keep])
        out_f.append((np.bincount(index, weights=f)[keep]) / counts[keep])
        out_s.append(np.full(int(keep.sum()), label))
        out_n.append(counts[keep])
    return (
        np.concatenate(out_t),
        np.concatenate(out_f),
        np.concatenate(out_s),
        np.concatenate(out_n).astype(float),
    )


def _design(time, segment, period, t0):
    columns = []
    for label in np.unique(segment):
        sel = segment == label
        t = time[sel]
        span = float(t[-1] - t[0])
        degree = int(span / (TREND_MIN_SCALE_PERIODS * period)) if span > 0 else 0
        degree = min(max(degree, 1 if span > 0 else 0), MAX_TREND_DEGREE)
        x = np.zeros(time.size)
        if span > 0:
            x[sel] = 2.0 * (t - t[0]) / span - 1.0
        for order in range(degree + 1):
            column = np.zeros(time.size)
            column[sel] = np.polynomial.legendre.Legendre.basis(order)(x[sel])
            columns.append(column)
    n_trend = len(columns)
    phase = 2.0 * np.pi * (time - t0) / period
    columns.append(-np.cos(2.0 * phase))  # ellipsoidal
    columns.append(np.sin(phase))  # beaming
    columns.append(-np.cos(phase))  # reflection
    return np.column_stack(columns), n_trend


def _red_noise_beta(time, residual, segment, width):
    """Ratio of binned scatter to the white-noise expectation (>= 1)."""
    _, r, _, n = _bin(time, residual, segment, width)
    full = n >= 0.8 * np.median(n)
    if full.sum() < 10:
        return 1.0
    per_point = np.std(residual)
    expected = per_point / np.sqrt(np.median(n[full]))
    observed = np.std(r[full])
    if not (np.isfinite(observed) and expected > 0):
        return 1.0
    return float(max(1.0, observed / expected))


def phase_curve_features(
    time,
    flux,
    period,
    t0,
    duration_days,
    depth=float("nan"),
    *,
    other_ephemerides=(),
) -> dict:
    """``PHASE_CURVE_COLUMNS`` for one candidate.

    ``flux`` is the normalised light curve (median ~1). ``depth`` (fractional,
    e.g. ``depth_mean_per_transit``) only feeds ``ellipsoidal_depth_ratio``.
    ``other_ephemerides`` are ``(period, t0, duration)`` of the star's other
    candidates, whose transits are left out. NaN everywhere when the period,
    epoch or duration is unusable, or when the out-of-transit data cover fewer
    than ``MIN_ORBITS`` orbits.
    """
    if not all(np.isfinite(v) and v > 0 for v in (period, duration_days)):
        return _nan_result()
    if not np.isfinite(t0) or duration_days >= 0.25 * period:
        return _nan_result()
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    valid = np.isfinite(time) & np.isfinite(flux)
    if valid.sum() < MIN_BINS:
        return _nan_result()
    order = np.argsort(time[valid])
    time = time[valid][order]
    flux = flux[valid][order]

    # Segments come from the full series: the eclipse masks below open gaps
    # of 2 T14, which must not split a sector or quarter.
    segment = _segments(time)
    half = ECLIPSE_HALF_WIDTH_DURATIONS * duration_days
    keep = np.abs(_phase_distance(time, period, t0)) >= half
    keep &= np.abs(_phase_distance(time, period, t0 + 0.5 * period)) >= half
    for other_period, other_t0, other_duration in other_ephemerides:
        if all(np.isfinite(v) for v in (other_period, other_t0, other_duration)) and (
            other_period > 0 and other_duration > 0
        ):
            keep &= (
                np.abs(_phase_distance(time, other_period, other_t0))
                >= ECLIPSE_HALF_WIDTH_DURATIONS * other_duration
            )
    time = time[keep]
    flux = flux[keep]
    segment = segment[keep]
    if time.size < MIN_BINS:
        return _nan_result()

    # Per-segment normalisation: each quarter or sector has its own level.
    for label in np.unique(segment):
        sel = segment == label
        level = np.median(flux[sel])
        if not (np.isfinite(level) and level != 0):
            return _nan_result()
        flux[sel] = flux[sel] / level - 1.0

    # Only segments that hold at least one orbit constrain the harmonics
    # against the trend.
    spans = {
        label: float(np.ptp(time[segment == label])) for label in np.unique(segment)
    }
    usable = np.array([spans[label] >= period for label in segment])
    if not usable.any():
        return _nan_result()
    time = time[usable]
    flux = flux[usable]
    segment = segment[usable]
    covered = sum(span for span in spans.values() if span >= period)
    if covered < MIN_ORBITS * period:
        return _nan_result()

    width = min(MAX_BIN_DAYS, period / PHASE_BINS_PER_PERIOD)
    bt, bf, bs, bn = _bin(time, flux, segment, width)
    if bt.size < MIN_BINS:
        return _nan_result()

    design, n_trend = _design(bt, bs, period, t0)
    weights = np.sqrt(bn)
    keep = np.ones(bt.size, dtype=bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(
            design[keep] * weights[keep, None], bf[keep] * weights[keep], rcond=None
        )
        residual = bf - design @ coef
        scaled = residual * weights
        mad = 1.4826 * np.median(np.abs(scaled[keep] - np.median(scaled[keep])))
        if not (np.isfinite(mad) and mad > 0):
            return _nan_result()
        new_keep = np.abs(scaled) < SIGMA_CLIP * mad
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    if keep.sum() <= design.shape[1] + 5:
        return _nan_result()

    a = design[keep] * weights[keep, None]
    dof = keep.sum() - design.shape[1]
    sigma_unit = np.sqrt(np.sum((residual[keep] * weights[keep]) ** 2) / dof)
    try:
        covariance = np.linalg.inv(a.T @ a) * sigma_unit**2
    except np.linalg.LinAlgError:
        return _nan_result()
    beta = _red_noise_beta(
        bt[keep], residual[keep], bs[keep], max(width, period / 8.0)
    )
    errors = np.sqrt(np.diag(covariance)[n_trend:]) * beta
    amplitudes = coef[n_trend:] * 1e6
    errors = errors * 1e6

    def snr(index):
        return float(amplitudes[index] / errors[index]) if errors[index] > 0 else np.nan

    ratio = (
        float(amplitudes[0] / (depth * 1e6))
        if np.isfinite(depth) and depth > 0
        else float("nan")
    )
    return {
        "ellipsoidal_amp_ppm": float(amplitudes[0]),
        "ellipsoidal_snr": snr(0),
        "beaming_amp_ppm": float(amplitudes[1]),
        "beaming_snr": snr(1),
        "reflection_amp_ppm": float(amplitudes[2]),
        "reflection_snr": snr(2),
        "ellipsoidal_depth_ratio": ratio,
    }


def phase_curve_rows(time, flux, rows) -> list[dict]:
    """``PHASE_CURVE_COLUMNS`` for every candidate row of one light curve."""

    def num(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")

    ephemerides = [
        (num(r.get("period_days")), num(r.get("t0")), num(r.get("duration_days")))
        for r in rows
    ]
    out = []
    for index, row in enumerate(rows):
        period, t0, duration = ephemerides[index]
        others = [e for j, e in enumerate(ephemerides) if j != index]
        out.append(
            phase_curve_features(
                time,
                flux,
                period,
                t0,
                duration,
                num(row.get("depth_mean_per_transit")),
                other_ephemerides=others,
            )
        )
    return out
