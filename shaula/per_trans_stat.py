import numpy as np

# 6 - Compute per-transit statistics

def per_transit_stats_simple(
    time,
    flux,
    period,
    t0,
    transit_duration_days,
    window_factor=2.0,
    min_points=3,
    *,
    legacy_short_transit_floor=False,
):
    """Per-epoch depths about ``t0 + n * period``.

    ``legacy_short_transit_floor`` restores the rule CSVs written before
    2026-12-12 used (every in-transit cadence when the central half holds
    fewer than 3), so ``scripts/fix_short_transit_depth`` can measure the
    change on one series. New code leaves it off.
    """
    time = np.asarray(time); flux = np.asarray(flux)
    mask = np.isfinite(time) & np.isfinite(flux)
    if np.sum(mask) < min_points:
        return {'per_transit': [], 'depths': np.array([]), 'npts_in_transit': np.array([])}
    t = time[mask]; f = flux[mask]
    if transit_duration_days is None or transit_duration_days <= 0:
        transit_duration_days = 0.1
    epochs = np.floor((t - t0) / period + 1e-12).astype(int)
    unique_epochs = np.unique(epochs)
    per_transit = []; depths = []; npts_list = []
    half_window = window_factor * transit_duration_days
    steps = np.diff(np.sort(t))
    steps = steps[steps > 0]
    cadence = float(np.median(steps)) if steps.size else 0.0
    for e in unique_epochs:
        center_time = t0 + e * period
        sel = (t >= center_time - half_window) & (t <= center_time + half_window)
        if np.sum(sel) < min_points:
            continue
        t_e = t[sel]; f_e = f[sel]
        in_tr_mask = np.abs(t_e - center_time) < (transit_duration_days / 2.0)
        if np.sum(~in_tr_mask) >= max(3, int(0.3*np.sum(sel))):
            baseline = float(np.nanmedian(f_e[~in_tr_mask]))
        else:
            baseline = float(np.nanmedian(f_e))
        # Estimate the transit floor from multiple samples instead of using the
        # single lowest cadence, which is strongly biased by negative noise and
        # any remaining outlier. Prefer the central half of the transit to avoid
        # diluting the depth with ingress/egress. When the central half holds
        # fewer than 3 cadences (T14 under ~3 h at 30 min), add the cadences
        # whose whole exposure lies inside T14 rather than every in-transit
        # cadence: the cadences straddling first or fourth contact are part
        # out of transit and read 10-20% shallow at T14 1-2 h (Kepler and
        # binned TESS planets both read ~0.8 of the catalogue depth there).
        offset = np.abs(t_e - center_time)
        central_mask = offset < (transit_duration_days / 4.0)
        if np.sum(central_mask) < 3 and legacy_short_transit_floor:
            central_mask = in_tr_mask
        elif np.sum(central_mask) < 3:
            central_mask |= offset + cadence / 2.0 <= transit_duration_days / 2.0
        if np.any(central_mask):
            transit_level = float(np.nanmedian(f_e[central_mask]))
        elif np.any(in_tr_mask):
            in_idx = np.flatnonzero(in_tr_mask)
            transit_level = float(f_e[in_idx[np.argmin(offset[in_idx])]])
        else:
            transit_level = float(np.nanmedian(f_e))
        depth_i = baseline - transit_level
        model = np.full_like(f_e, baseline)
        if np.any(in_tr_mask):
            model[in_tr_mask] = baseline - depth_i
        resid = f_e - model
        mad = np.nanmedian(np.abs(resid - np.nanmedian(resid)))
        sigma = 1.4826 * mad if (mad > 0 and np.isfinite(mad)) else np.nanstd(resid)
        chi2 = float(np.nansum((resid / sigma)**2)) if (np.isfinite(sigma) and sigma > 0) else np.nan
        npts_in_transit = int(np.sum(in_tr_mask))
        if npts_in_transit == 0:
            continue
        per_transit.append(
            {
                'epoch': int(e),
                'center_time': float(center_time),
                'npts': npts_in_transit,
                'baseline': baseline,
                'depth': float(depth_i),
                'resid_rms': float(np.nanstd(resid)),
                'chi2': chi2,
            }
        )
        depths.append(depth_i)
        npts_list.append(npts_in_transit)
    depths = np.array(depths) if len(depths)>0 else np.array([])
    npts_arr = np.array(npts_list) if len(npts_list)>0 else np.array([])
    return {'per_transit': per_transit, 'depths': depths, 'npts_in_transit': npts_arr}
