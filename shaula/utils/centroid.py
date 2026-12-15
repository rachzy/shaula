"""Blend diagnostics from the light-curve file itself: centroid shift and CROWDSAP.

A transit on the target barely moves the flux-weighted centroid of the
aperture; an eclipse on a neighbour blended into it pulls the centroid toward
the neighbour while the flux dips. SPOC (2-min and TESS-SPOC FFI) and Kepler
light-curve files carry that centroid per cadence (``MOM_CENTR1`` /
``MOM_CENTR2``, ``lc.centroid_col`` / ``lc.centroid_row``) and SPOC's
estimate of the fraction of aperture flux that comes from the target
(``CROWDSAP``), so no pixel files are needed. QLP files carry neither, and
both columns are NaN there.

The shift is measured event by event against a local baseline rather than on
a detrended series: different sectors put the star on different pixels, and
pointing drift moves the centroid by more than a blend does, so a straight
line fitted to the out-of-transit centroids within a few durations of each
event removes both. The in-transit residuals are then pooled. This is the
light-curve centroid test of Kepler DV (Twicken et al. 2018, sec. 4.4), not
its pixel-level difference-image test.
"""

from __future__ import annotations

import numpy as np

CENTROID_COLUMNS = (
    "centroid_shift_sigma",
    "centroid_offset_arcsec",
    "centroid_offset_err_arcsec",
    "crowdsap",
)

# Arcseconds per pixel. Kepler and K2 share the Kepler photometer.
PIXEL_SCALE_ARCSEC = {"Kepler": 3.98, "K2": 3.98, "TESS": 21.0}

# In transit: the central half of T14 either side of mid-transit, so ingress
# and egress (partial dips) do not dilute the shift.
IN_TRANSIT_HALF_WIDTH_DURATIONS = 0.25
# Out of transit: from 1 to 1 + this many T14 either side of mid-transit.
BASELINE_GAP_DURATIONS = 1.0
BASELINE_WINDOW_DURATIONS = 3.0
# Other candidates' transits are left out of both sets, by this half-width.
OTHER_TRANSIT_HALF_WIDTH_DURATIONS = 0.75
# An event counts with at least this many in-transit cadences and this many
# out-of-transit cadences on each side.
MIN_IN_TRANSIT_POINTS = 2
MIN_BASELINE_POINTS_PER_SIDE = 3
# With this many usable events the scatter of per-event shifts also bounds the
# uncertainty, which carries the red noise of pointing jitter that the
# point-to-point scatter misses.
MIN_EVENTS_FOR_EVENT_SCATTER = 3

# A gap longer than this starts a new segment (a TESS orbit or sector, a
# Kepler quarter). The centroid jumps across one, since the star lands on other
# pixels, so an event's cadences must all come from the segment of its
# mid-transit (TOI-2054.01 read a 5.7 pixel "shift" across a sector boundary).
SEGMENT_GAP_DAYS = 0.5
# Consecutive sectors can be under SEGMENT_GAP_DAYS apart, so a centroid jump
# larger than this (pixels) also starts a segment. Pointing jitter and
# momentum dumps move the centroid by hundredths of a pixel.
SEGMENT_JUMP_PIXELS = 0.5
# In-transit and baseline residuals beyond this many robust sigma of the
# event's baseline are dropped as glitches (momentum dumps, cosmic rays).
CLIP_SIGMA = 5.0

MAD_TO_SIGMA = 1.4826


def _robust_std(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float("nan")
    return float(MAD_TO_SIGMA * np.median(np.abs(values - np.median(values))))


def _segments(time: np.ndarray, *centroids: np.ndarray) -> np.ndarray:
    """Segment index per cadence.

    Split at time gaps over ``SEGMENT_GAP_DAYS`` and at centroid jumps over
    ``SEGMENT_JUMP_PIXELS`` between consecutive finite cadences.
    """
    order = np.argsort(time)
    split = np.diff(time[order]) > SEGMENT_GAP_DAYS
    for centroid in centroids:
        values = centroid[order]
        finite = np.flatnonzero(np.isfinite(values))
        jumps = finite[1:][np.abs(np.diff(values[finite])) > SEGMENT_JUMP_PIXELS]
        split[jumps - 1] = True
    breaks = np.concatenate([[0], split]).cumsum()
    segment = np.empty(time.size, dtype=int)
    segment[order] = breaks
    return segment


def _phase_distance(time, period, t0):
    """Signed time from the nearest mid-transit, and that transit's index."""
    epoch = np.round((time - t0) / period)
    return time - (t0 + epoch * period), epoch


def _axis_shift(time, centroid, period, t0, duration, keep, segment):
    """Pooled in-transit centroid shift on one axis and its 1-sigma error.

    Returns ``(shift, error)`` in the centroid's unit (pixels), NaN when
    fewer than one usable event remains.
    """
    dt, epoch = _phase_distance(time, period, t0)
    finite = keep & np.isfinite(centroid) & np.isfinite(time)
    in_half = IN_TRANSIT_HALF_WIDTH_DURATIONS * duration
    gap = BASELINE_GAP_DURATIONS * duration
    outer = gap + BASELINE_WINDOW_DURATIONS * duration

    in_residuals, baseline_residuals, event_shifts = [], [], []
    for index in np.unique(epoch[finite & (np.abs(dt) < outer)]):
        near = finite & (epoch == index) & (np.abs(dt) < outer)
        centre = np.flatnonzero(near)[np.argmin(np.abs(dt[near]))]
        near &= segment == segment[centre]
        inside = near & (np.abs(dt) < in_half)
        before = near & (dt <= -gap) & (dt > -outer)
        after = near & (dt >= gap) & (dt < outer)
        if (
            inside.sum() < MIN_IN_TRANSIT_POINTS
            or before.sum() < MIN_BASELINE_POINTS_PER_SIDE
            or after.sum() < MIN_BASELINE_POINTS_PER_SIDE
        ):
            continue
        baseline = before | after
        slope, intercept = np.polyfit(dt[baseline], centroid[baseline], 1)
        trend = slope * dt + intercept
        residual_base = centroid[baseline] - trend[baseline]
        residual_in = centroid[inside] - trend[inside]
        limit = CLIP_SIGMA * _robust_std(residual_base)
        if np.isfinite(limit) and limit > 0:
            residual_base = residual_base[np.abs(residual_base) <= limit]
            residual_in = residual_in[np.abs(residual_in) <= limit]
        if residual_in.size < MIN_IN_TRANSIT_POINTS:
            continue
        in_residuals.append(residual_in)
        baseline_residuals.append(residual_base)
        event_shifts.append(float(np.mean(residual_in)))

    if not in_residuals:
        return float("nan"), float("nan")
    pooled_in = np.concatenate(in_residuals)
    pooled_baseline = np.concatenate(baseline_residuals)
    shift = float(np.mean(pooled_in))
    scatter = _robust_std(pooled_baseline)
    error = scatter * np.sqrt(1.0 / pooled_in.size + 1.0 / pooled_baseline.size)
    if len(event_shifts) >= MIN_EVENTS_FOR_EVENT_SCATTER:
        event_error = _robust_std(np.asarray(event_shifts)) / np.sqrt(len(event_shifts))
        if np.isfinite(event_error):
            error = max(error, event_error)
    if not np.isfinite(error) or error <= 0:
        return shift, float("nan")
    return shift, float(error)


def centroid_shift_with_errors(
    time,
    centroid_col,
    centroid_row,
    period_days,
    t0,
    duration_days,
    *,
    other_ephemerides=(),
) -> tuple[float, float, float, float, float]:
    """``(dx, ex, dy, ey, combined_sigma)`` in pixels for one candidate.

    ``dx``/``dy`` are the pooled in-transit shifts on each axis and
    ``ex``/``ey`` their 1-sigma errors; ``combined_sigma`` is
    sqrt((dx / ex)^2 + (dy / ey)^2). ``other_ephemerides`` are
    ``(period, t0, duration)`` of the star's other candidates, whose transits
    are left out of both the in-transit and the baseline sets.
    """
    nan5 = (float("nan"),) * 5
    if centroid_col is None or centroid_row is None:
        return nan5
    time = np.asarray(time, dtype=float)
    col = np.asarray(centroid_col, dtype=float)
    row = np.asarray(centroid_row, dtype=float)
    if not (time.shape == col.shape == row.shape) or time.size == 0:
        return nan5
    if not all(np.isfinite(v) and v > 0 for v in (period_days, duration_days)):
        return nan5
    if not np.isfinite(t0):
        return nan5

    keep = np.ones(time.size, dtype=bool)
    for period, epoch0, duration in other_ephemerides:
        if all(np.isfinite(v) for v in (period, epoch0, duration)) and period > 0:
            dt, _ = _phase_distance(time, period, epoch0)
            keep &= np.abs(dt) >= OTHER_TRANSIT_HALF_WIDTH_DURATIONS * duration

    segment = _segments(time, col, row)
    dx, ex = _axis_shift(time, col, period_days, t0, duration_days, keep, segment)
    dy, ey = _axis_shift(time, row, period_days, t0, duration_days, keep, segment)
    if not all(np.isfinite(v) for v in (dx, ex, dy, ey)):
        return dx, ex, dy, ey, float("nan")
    return dx, ex, dy, ey, float(np.hypot(dx / ex, dy / ey))


def centroid_shift(
    time,
    centroid_col,
    centroid_row,
    period_days,
    t0,
    duration_days,
    *,
    other_ephemerides=(),
) -> tuple[float, float, float]:
    """``(shift_col_px, shift_row_px, combined_sigma)`` for one candidate.

    See ``centroid_shift_with_errors``, which also returns the axis errors.
    """
    dx, _, dy, _, sigma = centroid_shift_with_errors(
        time,
        centroid_col,
        centroid_row,
        period_days,
        t0,
        duration_days,
        other_ephemerides=other_ephemerides,
    )
    return dx, dy, sigma


def centroid_offset_error_arcsec(offset_arcsec, dx, ex, dy, ey, mes) -> float:
    """1-sigma error of ``centroid_offset_arcsec``.

    The offset is shift / depth x scale, so its relative error adds the
    shift's and the depth's in quadrature. The shift's error is the axis
    errors projected on the shift direction, sqrt((dx ex)^2 + (dy ey)^2) /
    shift; the depth's relative error is 1 / MES (MES is the depth over its
    error in the same noise model), left out when MES is not finite.
    Significance is offset / error.
    """
    if not all(np.isfinite(v) for v in (offset_arcsec, dx, ex, dy, ey)):
        return float("nan")
    shift = np.hypot(dx, dy)
    if shift <= 0:
        return float("nan")
    shift_rel = np.hypot(dx * ex, dy * ey) / shift**2
    depth_rel = 1.0 / mes if np.isfinite(mes) and mes > 0 else 0.0
    return float(abs(offset_arcsec) * np.hypot(shift_rel, depth_rel))


def centroid_offset_arcsec(
    shift_col_px, shift_row_px, depth, pixel_scale_arcsec, crowdsap=float("nan")
) -> float:
    """Approximate distance from the target to the source of the dip.

    A source at offset r dimming the aperture by a fraction delta moves the
    flux-weighted centroid by about r x delta, so r = shift / delta. delta is
    the dip in the raw aperture flux; PDC flux has the neighbours' share
    (1 - CROWDSAP) removed, which deepens a dip by 1 / CROWDSAP, so the
    measured depth is multiplied back by CROWDSAP when it is known.
    """
    shift = np.hypot(shift_col_px, shift_row_px)
    if not (np.isfinite(shift) and np.isfinite(depth) and 0 < depth < 1):
        return float("nan")
    if not np.isfinite(pixel_scale_arcsec):
        return float("nan")
    aperture_depth = depth * crowdsap if np.isfinite(crowdsap) and 0 < crowdsap <= 1 else depth
    return float(shift / aperture_depth * pixel_scale_arcsec)


def crowdsap_of(meta) -> float:
    """``CROWDSAP`` from light-curve metadata, NaN when absent or unusable."""
    try:
        value = float(meta.get("CROWDSAP"))
    except (TypeError, ValueError):
        return float("nan")
    return value if np.isfinite(value) and value > 0 else float("nan")


def median_crowdsap(light_curves) -> float:
    """Median ``CROWDSAP`` over the quarters or sectors of a collection.

    Each file has its own aperture and its own value; a stitched light curve
    keeps only the last one's header.
    """
    try:
        values = [crowdsap_of(getattr(lc, "meta", {}) or {}) for lc in light_curves]
    except TypeError:  # one light curve, not a collection
        values = [crowdsap_of(getattr(light_curves, "meta", {}) or {})]
    values = [v for v in values if np.isfinite(v)]
    return float(np.median(values)) if values else float("nan")


def pixel_scale_for(meta) -> float:
    """Pixel scale in arcseconds from the header's ``MISSION``/``TELESCOP``."""
    for key in ("MISSION", "TELESCOP"):
        value = meta.get(key)
        if isinstance(value, str):
            for mission, scale in PIXEL_SCALE_ARCSEC.items():
                if value.strip().upper() == mission.upper():
                    return scale
    return float("nan")


def centroid_features(lc, rows) -> list[dict]:
    """The ``CENTROID_COLUMNS`` for each candidate row of one light curve."""
    meta = getattr(lc, "meta", {}) or {}
    crowdsap = crowdsap_of(meta)
    scale = pixel_scale_for(meta)
    columns = getattr(lc, "columns", ())
    has_centroids = "centroid_col" in columns and "centroid_row" in columns
    time = np.asarray(lc.time.value, dtype=float)
    col = _plain(lc["centroid_col"]) if has_centroids else None
    row_px = _plain(lc["centroid_row"]) if has_centroids else None

    ephemerides = [
        (
            _num(r.get("period_days")),
            _num(r.get("t0")),
            _num(r.get("duration_days")),
        )
        for r in rows
    ]
    out = []
    for index, r in enumerate(rows):
        period, t0, duration = ephemerides[index]
        others = [e for j, e in enumerate(ephemerides) if j != index]
        dx, ex, dy, ey, sigma = centroid_shift_with_errors(
            time, col, row_px, period, t0, duration, other_ephemerides=others
        )
        offset = (
            centroid_offset_arcsec(
                dx, dy, _num(r.get("depth_mean_per_transit")), scale, crowdsap
            )
            if np.isfinite(sigma)
            else float("nan")
        )
        out.append(
            {
                "centroid_shift_sigma": sigma,
                "centroid_offset_arcsec": offset,
                "centroid_offset_err_arcsec": centroid_offset_error_arcsec(
                    offset, dx, ex, dy, ey, _num(r.get("MES"))
                ),
                "crowdsap": crowdsap,
            }
        )
    return out


def _plain(column) -> np.ndarray:
    """A float array with masked entries as NaN."""
    mask = None
    if hasattr(column, "unmasked") and hasattr(column, "mask"):  # astropy Masked
        mask = np.asarray(column.mask, dtype=bool)
        column = column.unmasked
    values = getattr(column, "value", column)
    if np.ma.isMaskedArray(values):
        values = np.ma.filled(values.astype(float), np.nan)
    values = np.array(values, dtype=float)
    if mask is not None and mask.shape == values.shape:
        values[mask] = np.nan
    return values


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")
