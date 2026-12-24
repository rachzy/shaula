import os
import time
import numpy as np
from collections import OrderedDict
from scipy.stats import skew, kurtosis

from .detrend_and_period import (
    detrend_with_bls_mask,
    max_physical_duration,
    search_baseline_days,
)
from .search_profile import DEFAULT_PROFILE
from .folded_binned_metrics import folded_binned_metrics, median_cadence_hours
from .cdpp import calculate_cdpp
from .sesmes import (
    EB_CHECK_COLUMNS,
    compute_SES_MES,
    eb_check_features,
    fold_statistics,
    mes_without_strongest_event,
    secondary_eclipse,
)
from .utils.ephemeris import canonical_epoch
from .utils.centroid import CENTROID_COLUMNS, centroid_features
from .utils.phase_curve import PHASE_CURVE_COLUMNS, phase_curve_rows
from .utils.stellar_density import STELLAR_DENSITY_COLUMNS, stellar_density_features
from .utils.stellar_properties import (
    ORBIT_COLUMNS,
    orbital_properties,
    stellar_parameters,
)
from .utils import (
    scaling_and_metrics,
    interp_cdpp,
    compute_odd_even_depth_ratio,
    compute_ingress_egress_asymmetry,
    compute_vshape,
    label_candidate_rows,
    summarize_labels,
)
from .per_trans_stat import per_transit_stats_simple


MES_DETECTION_THRESHOLD = 7.1
PROVISIONAL_MES_THRESHOLD = 4.0
MAX_TRANSIT_CANDIDATES = 12
MAX_PEAKS_TO_VALIDATE = 20
MAX_REFINED_PEAKS_PER_ITERATION = 6
# Relative period change that counts as "the de-aliaser moved this peak".
DEALIAS_RETRY_TOLERANCE = 0.01
TRANSIT_MASK_WIDTH = 1.5
# A sibling whose period is within this fraction of a row's P or P/2 puts its
# events on the row's phase 0.5, so it is not masked from the row's
# secondary search (it may be the row's own secondary eclipse).
SIBLING_SAME_SIGNAL_TOLERANCE = 0.01
SECONDARY_COLUMNS = (
    "secondary_depth",
    "secondary_depth_snr",
    "secondary_depth_snr_log",
    "secondary_depth_snr_capped",
)
# Re-measured with sibling candidates gapped (mask_sibling_secondaries).
SIBLING_MASKED_COLUMNS = SECONDARY_COLUMNS + EB_CHECK_COLUMNS
MAX_CUMULATIVE_MASK_FRACTION = 0.5
MIN_SEARCH_POINTS = 50
MIN_OBSERVED_TRANSIT_EVENTS = 3
PERIOD_DEDUP_TOLERANCE = 0.005
MIN_SEARCH_PERIOD_DAYS = 0.5

# Trial T14 multiples for the MES duration audit, and the MES gain a trial
# needs to replace the refit T14. On a weak synthetic planet around a spotted
# star the refits returned 0.041 d for a 0.18 d transit (MES 24.7 of an ideal
# 59). Only gross factors: on 123 Kepler planets, adding 0.71 and 1.41 moved
# T14 off the catalogue value (median +4.7% vs +6.8%, but |error| 12% vs 10%)
# for a negligible MES change, because the highest-MES box of a limb-darkened
# transit is shorter than T14. See experiments/mes_accuracy/LOG.md.
DURATION_AUDIT_FACTORS = (0.5, 2.0, 2.83, 4.0)
DURATION_AUDIT_MARGIN = 1.1
# A shorter trial is refused when the outer half of the refit box still dips
# by this fraction of the core depth. A V-shaped eclipse fills its whole T14
# (wings at ~1/3 of the core), yet its highest-MES box is about half as long:
# TOI-1939.01 (TIC 325172035) was refit at 4.0 h, the catalogue value, and the
# audit cut it to 2.0 h for 23% more MES, which also left the ingress and
# egress unmasked for the next iteration. A box that really is twice too wide
# has empty wings (ratio ~0).
DURATION_AUDIT_WING_DEPTH_RATIO = 0.2

# Deep, unexplained single events are the raw material of spurious candidates:
# BLS happily threads a box train through a handful of them and reports a high
# MES for a period that no planet has. A cadence enters an event when it drops
# below CORE_SIGMA, and the event then extends outward while flux stays below
# EDGE_SIGMA so ingress/egress come along with the floor.
DEEP_EVENT_CORE_SIGMA = 8.0
DEEP_EVENT_EDGE_SIGMA = 3.0
DEEP_EVENT_MIN_CADENCES = 3
DEEP_EVENT_PAD_CADENCES = 2
# An event this far from an accepted candidate's predicted transit centre is a
# leftover of that candidate (drifted epoch, TTVs) rather than a new signal.
DEEP_EVENT_RESIDUAL_WIDTH = 3.0
# Two events belong to the same putative signal when their floors agree to
# within this relative tolerance.
DEEP_EVENT_DEPTH_GROUP_TOLERANCE = 0.5
DEEP_EVENT_MAX_MASK_FRACTION = 0.1

# A search that locks onto a harmonic reports a period that is wrong by a whole
# factor, and - far worse here - masks the wrong windows: a P/2 alias covers
# every real transit, so the planet can never be recovered afterwards. MES is
# already the right discriminator. Folding a true-period signal at 2P drops half
# its events, and at P/2 pads it with empty windows; either costs a factor
# sqrt(2) in sum(N)/sqrt(sum(D)), so MES peaks at the true period.
# Integer ratios only: Kepler-90d/e sit 2.6% from 3:2, so half-integer trials
# would pit real planets against each other.
HARMONIC_TRIAL_FACTORS = (2.0, 3.0, 0.5, 1.0 / 3.0)
# Comfortably inside the ~1.41 moat above, comfortably outside percent-level
# wobble, so adoption cannot oscillate. The measured Kepler-90b case is 1.57.
HARMONIC_ADOPT_MARGIN = 1.15
# Period ratios compared on event depths (``_event_depth_trials``): every a/b
# up to this integer. MES cannot settle these. A fraction such as 4/5 was never
# tried, and a multiple that skips real dips in noisy data costs little MES
# (TOI-2796.01 at 3P: 33.0 against 34.7, with skipped dips at full depth).
EVENT_DEPTH_MAX_INTEGER = 5
# Significance the shared events, the dips a trial adds, and the missing depth
# of the events a trial drops each need.
EVENT_DEPTH_MIN_SIGMA = 4.0
# Events a trial drops must be shallower than this fraction of the shared
# depth, and the ones it adds deeper than the second fraction. An eclipsing
# binary found at P/2 with a secondary of half the depth passes neither. Added
# events much deeper than the shared ones are another signal: TOI-5168.01 went
# to 9.04 d for one 7,557 ppm artefact among 1,400 ppm transits.
EVENT_DEPTH_FLAT_RATIO = 0.3
EVENT_DEPTH_REAL_RATIO = 0.5
EVENT_DEPTH_MAX_RATIO = 2.0
# Where the noise allows a finer comparison, added events must match the shared
# depth to within this factor or EVENT_DEPTH_MIN_SIGMA: a binary's shallower
# secondary is measurably not another transit of the primary.
EVENT_DEPTH_SAME_RATIO = 1.25
# Trials whose MES agrees this closely fold the same observed events (the
# others fall in gaps), so the data cannot separate them; the shortest wins.
# Dropping one flat event out of 20 already moves MES by more than this.
EVENT_DEPTH_TIE = 0.98
# Shortest period a trial may reach, below the 0.5 d floor of the search. The
# search finds a planet of 0.2 to 0.5 d at a multiple (TOI-6255.01, 0.238 d, at
# 3P, 4P and 5P), and every skipped dip is there to be seen. Lowering the floor
# of the grid instead would cap the searched T14 at 0.9 x the floor.
EVENT_DEPTH_MIN_PERIOD_DAYS = 0.2
# Ratios treated as the same signal by the dedup. Stops at 3 deliberately:
# Kepler-90i/d sit 3.4% from 4:1 and would collide if 4 were included.
HARMONIC_DEDUP_RATIOS = (2, 3)

# Signals below the detection threshold that the search nonetheless located and
# measured. They are reported once the main loop has run out of signal, and
# never mask anything, so a marginal row here cannot degrade another candidate
# the way an accepted false positive does.
RECOVERY_MES_THRESHOLD = 6.0
MAX_RECOVERED_CANDIDATES = 2

# How a row came to be in the output. Only accepted rows are detections; the
# others are emitted solely when the caller asks for false candidates, and none
# of them ever masked a cadence. Strings rather than the numeric convention used
# by the two columns below, because nothing coerces them: the comparison tool
# only touches columns the confirmed CSV also carries.
# A series already within this factor of the feature cadence is left alone
# (30-minute full-frame-image data under the 29.4-minute Kepler cadence).
FEATURE_BIN_TOLERANCE = 0.75
# Bins holding fewer than this fraction of their expected cadences are dropped:
# a bin at the edge of a data gap averages too few points to share the noise
# level of the rest.
FEATURE_BIN_MIN_FILL = 0.5
# A transit shorter than this many feature bins keeps its detection statistics
# (duration audit, SES/MES, the gate, the secondary and odd/even folds) at the
# native cadence. One or two bins cannot hold a box and its flanks: TOI-736.02
# (0.56 h on 29.4-minute bins) read MES NaN with no events and was never
# accepted, and TIC 325172035 raised in the EB checks for the same reason.
SHORT_TRANSIT_FEATURE_BINS = 3.0

DETECTION_STATUS_ACCEPTED = "accepted"
DETECTION_STATUS_PROVISIONAL = "provisional"
DETECTION_STATUS_REJECTED = "rejected"
DETECTION_STATUS_HARMONIC_DUPLICATE = "harmonic_duplicate"


def bin_for_features(time, flux, gap_mask, cadence_days):
    """Mean-bin a detrended series to ``cadence_days`` for feature measurement.

    Returns ``(time, flux, gap_mask)`` or ``None`` when the series is already
    that coarse. A bin averages its ungapped cadences only, and is itself
    gapped when it has none, so cadences claimed by accepted candidates stay
    out of the features exactly as they do unbinned.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    gap_mask = np.asarray(gap_mask, dtype=bool)
    steps = np.diff(time)
    steps = steps[np.isfinite(steps) & (steps > 0)]
    if not steps.size:
        return None
    native = float(np.median(steps))
    if native >= FEATURE_BIN_TOLERANCE * cadence_days:
        return None

    index = np.floor((time - time[0]) / cadence_days).astype(np.int64)
    bins, inverse = np.unique(index, return_inverse=True)
    finite = np.isfinite(flux)
    live = finite & ~gap_mask
    n_finite = np.bincount(inverse, weights=finite)
    n_live = np.bincount(inverse, weights=live)
    sum_finite = np.bincount(inverse, weights=np.where(finite, flux, 0.0))
    sum_live = np.bincount(inverse, weights=np.where(live, flux, 0.0))
    # Bin centres, not mean times: an uneven count of cadences per bin would
    # otherwise jitter the spacing the autocorrelation lags are counted in.
    binned_time = time[0] + (bins + 0.5) * cadence_days
    binned_gap = n_live == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        binned_flux = np.where(binned_gap, sum_finite / n_finite, sum_live / n_live)

    keep = n_finite >= FEATURE_BIN_MIN_FILL * cadence_days / native
    return binned_time[keep], binned_flux[keep], binned_gap[keep]


def _extract_single_candidate_from_arrays(
    tTime,
    flux,
    verbose=False,
    refine_duration=True,
    use_tls=False,
    mask_eclipses=False,
    candidate_hint=None,
    gap_mask=None,
    dealias=True,
    search_profile=None,
    fixed_ephemeris=False,
):
    """Search and measure one candidate on the supplied light curve.

    ``gap_mask`` marks cadences already claimed by accepted candidates. The
    full series is still passed to the noise model alongside the mask, rather
    than sliced down to the surviving cadences, so the removed windows do not
    read as data gaps and fragment its segments.

    ``fixed_ephemeris=True`` measures ``candidate_hint`` exactly as given: the
    detrend does no search or refit (``detrend_with_bls_mask``) and the MES
    duration audit is skipped, so the row's period, epoch and T14 are the
    hint's. For light curves whose ephemeris is already known (``ground``).
    """
    start_time = time.time()
    print("Starting feature extraction from arrays...")
    if search_profile is None:
        search_profile = DEFAULT_PROFILE

    feats = OrderedDict()

    mask0 = np.isfinite(tTime) & np.isfinite(flux)
    if np.sum(mask0) < 3:
        raise ValueError("too few valid points")
    time_arr = np.asarray(tTime)[mask0]
    flux_arr = np.asarray(flux)[mask0]
    if gap_mask is None:
        gap_arr = np.zeros(time_arr.shape, dtype=bool)
    else:
        gap_arr = np.asarray(gap_mask, dtype=bool)[mask0]

    print(f"Data loaded: {len(time_arr):,} valid points")
    if np.any(gap_arr):
        print(f"Gapped by accepted candidates: {int(np.sum(gap_arr)):,} cadences")
    print(f"Time range: {time_arr.min():.2f} to {time_arr.max():.2f} days")
    print(f"Flux range: {flux_arr.min():.6f} to {flux_arr.max():.6f}")

    flux_detr_full, trend_full, mask_transit, bls_info = detrend_with_bls_mask(
        time_arr,
        flux_arr,
        refine_duration=refine_duration,
        use_tls=use_tls,
        mask_eclipses=mask_eclipses,
        candidate_hint=candidate_hint,
        exclude_mask=gap_arr,
        dealias=dealias,
        fixed_ephemeris=fixed_ephemeris,
        min_transit_events=search_profile.min_transit_events,
        period_baseline=search_profile.period_baseline,
    )
    # Fold- and median-based features filter non-finite samples, so blanking
    # the gapped cadences gives them the same view they had when this function
    # received a pre-sliced array. The noise model instead gets the intact
    # series plus gap_arr, which is the whole point of the mask.
    flux_features = flux_detr_full.copy()
    flux_features[gap_arr] = np.nan
    kept = ~gap_arr
    period = float(bls_info.get("best_period", np.nan))
    t0 = float(bls_info.get("t0", np.nan))
    duration_days = float(bls_info.get("best_duration", np.nan))

    # The search and the trend above used every cadence. From here on the
    # features and the detection statistics see the series at the profile's
    # feature cadence, when it has one and the data is finer.
    search_time, search_flux, search_gap = time_arr, flux_detr_full, gap_arr
    rebinned = None
    if search_profile.feature_cadence_days is not None:
        rebinned = bin_for_features(
            time_arr, flux_detr_full, gap_arr, search_profile.feature_cadence_days
        )
    if rebinned is not None:
        time_arr, flux_detr_full, gap_arr = rebinned
        print(
            f"Feature cadence: {search_time.size:,} -> {time_arr.size:,} points "
            f"({search_profile.feature_cadence_days * 1440.0:.1f} min bins)"
        )
        mask_transit = _periodic_mask(time_arr, period, t0, duration_days)
        flux_features = flux_detr_full.copy()
        flux_features[gap_arr] = np.nan
        kept = ~gap_arr

    # The series the detection statistics are built on: the feature series,
    # unless the transit is too short for the feature bins to resolve.
    stat_time, stat_flux, stat_gap = time_arr, flux_detr_full, gap_arr
    native_statistics = (
        rebinned is not None
        and np.isfinite(duration_days)
        and duration_days
        < SHORT_TRANSIT_FEATURE_BINS * search_profile.feature_cadence_days
    )
    if native_statistics:
        stat_time, stat_flux, stat_gap = search_time, search_flux, search_gap
        print(
            f"Short transit (T14 {duration_days * 24.0:.2f} h): detection "
            "statistics at the native cadence"
        )

    audited = duration_days if fixed_ephemeris else _mes_optimal_duration(
        stat_time,
        stat_flux,
        period,
        t0,
        duration_days,
        stat_gap,
        keep_filled_duration=search_profile.keep_filled_duration,
    )
    if audited != duration_days:
        print(
            f"Duration audit: T14 {duration_days:.4f} -> {audited:.4f} days "
            "(higher MES)"
        )
        duration_days = audited
        bls_info["best_duration"] = audited
        mask_transit = _periodic_mask(time_arr, period, t0, audited)
        bls_info["mask_transit"] = _periodic_mask(search_time, period, t0, audited)

    print(
        f"BLS results: P={period:.4f} days, T14={duration_days:.4f} days, t0={t0:.2f}"
    )

    # Kept for the caller's deep-event sweep: it needs a trend-free view of the
    # same cadences to judge which leftover dips are real events.
    bls_info["flux_detrended"] = search_flux

    feats["period_days"] = period
    feats["t0"] = t0
    feats["duration_days"] = duration_days
    feats["duration_hours"] = duration_days * 24.0

    print("Computing scaling metrics...")
    # Compacted, not blanked: scaling_and_metrics imputes NaN to the median,
    # which would pull scale_std and the shape moments toward zero.
    flux_scaled, scaling_metrics = scaling_and_metrics(
        time_arr[kept], flux_detr_full[kept].copy()
    )
    feats["scale_mean"] = scaling_metrics.get("mean", np.nan)
    feats["scale_std"] = scaling_metrics.get("std", np.nan)
    feats["scale_skewness"] = scaling_metrics.get("skewness", np.nan)
    feats["scale_kurtosis"] = scaling_metrics.get("kurtosis", np.nan)
    feats["scale_outlier_resistance"] = scaling_metrics.get(
        "outlier_resistance", np.nan
    )

    binned = folded_binned_metrics(
        time_arr, flux_features, period, t0, lags_hours=(1, 3, 6, 12, 24)
    )
    feats["local_noise"] = binned.get("local_noise", np.nan)
    feats["depth_stability"] = binned.get("depth_stability", np.nan)
    acf_l = binned.get("acf_lags", {})
    feats["acf_lag_1h"] = acf_l.get(1, np.nan)
    feats["acf_lag_3h"] = acf_l.get(3, np.nan)
    feats["acf_lag_6h"] = acf_l.get(6, np.nan)
    feats["acf_lag_12h"] = acf_l.get(12, np.nan)
    feats["acf_lag_24h"] = acf_l.get(24, np.nan)
    feats["cadence_hours"] = binned.get("cadence_hours", np.nan)

    per = per_transit_stats_simple(time_arr, flux_features, period, t0, duration_days)
    depths = per.get("depths", np.array([]))
    npts_in_transit = per.get("npts_in_transit", np.array([]))
    print(f"Per-transit analysis: {len(depths)} transits analyzed")
    feats["depth_mean_per_transit"] = (
        float(np.nanmean(depths)) if depths.size else np.nan
    )
    feats["depth_std_per_transit"] = float(np.nanstd(depths)) if depths.size else np.nan
    feats["npts_transit_median"] = (
        float(np.nanmedian(npts_in_transit)) if npts_in_transit.size else np.nan
    )

    print("Computing CDPP...")
    cdpp = calculate_cdpp(
        flux_detr_full,
        cadence_hours=feats["cadence_hours"],
        time=time_arr,
        exclude_mask=mask_transit,
        gap_mask=gap_arr,
    )
    feats["cdpp_3h"] = cdpp.get("cdpp_3h", np.nan)
    feats["cdpp_6h"] = cdpp.get("cdpp_6h", np.nan)
    feats["cdpp_12h"] = cdpp.get("cdpp_12h", np.nan)

    duration_hours = feats["duration_hours"]
    cdpp_interp = interp_cdpp(cdpp, duration_hours)
    print("Computing SES/MES...")
    if native_statistics:
        stat_cadence_hours = median_cadence_hours(stat_time[~stat_gap])
        stat_mask = _periodic_mask(stat_time, period, t0, duration_days)
    else:
        stat_cadence_hours = feats["cadence_hours"]
        stat_mask = mask_transit
    sesmes = compute_SES_MES(
        stat_time,
        stat_flux,
        period,
        t0,
        duration_days,
        cadence_hours=stat_cadence_hours,
        transit_mask=stat_mask,
        gap_mask=stat_gap,
    )
    SES_arr = sesmes.get("SES", np.array([]))
    bls_info["n_mes_events"] = int(np.sum(np.isfinite(SES_arr)))
    best_offset = sesmes.get("best_phase_offset", np.nan)
    bls_info["mes_without_strongest_event"] = mes_without_strongest_event(
        sesmes.get("statistics"),
        period,
        t0 + (best_offset if np.isfinite(best_offset) else 0.0),
    )
    bls_info["min_mes_without_strongest_event"] = (
        search_profile.min_mes_without_strongest_event
    )
    # Carries no period or epoch of its own, so the caller can re-fold it at
    # trial harmonics without rebuilding the noise model.
    bls_info["sesmes_statistics"] = sesmes.get("statistics")
    MES_val = sesmes.get("MES", np.nan)
    max_ses = sesmes.get("max_ses", np.nan)
    max_mes = sesmes.get("max_mes", np.nan)
    feats["SES_mean"] = float(np.nanmean(SES_arr)) if SES_arr.size else np.nan
    feats["SES_std"] = float(np.nanstd(SES_arr)) if SES_arr.size else np.nan
    feats["MES"] = float(MES_val)
    feats["max_ses"] = float(max_ses)
    feats["max_mes"] = float(max_mes)
    print(
        f"SES/MES computed: MES={MES_val:.2f}, "
        f"max_ses={max_ses:.2f}, max_mes={max_mes:.2f}"
    )

    depth_mean = feats["depth_mean_per_transit"]
    if np.isfinite(depth_mean) and np.isfinite(cdpp_interp) and cdpp_interp > 0:
        feats["snr_global"] = float((depth_mean * 1e6) / cdpp_interp)
    else:
        feats["snr_global"] = np.nan

    if SES_arr.size:
        feats["snr_per_transit_mean"] = float(np.nanmean(SES_arr))
        feats["snr_per_transit_std"] = float(np.nanstd(SES_arr))
    else:
        feats["snr_per_transit_mean"] = np.nan
        feats["snr_per_transit_std"] = np.nan

    resid_global_full = flux_features - np.nanmedian(flux_features)
    feats["resid_rms_global"] = (
        float(np.nanstd(resid_global_full))
        if np.any(np.isfinite(resid_global_full))
        else np.nan
    )

    feats["vshape_metric"] = compute_vshape(
        time_arr,
        flux_features,
        period,
        t0,
        duration_days,
        cadence_days=feats["cadence_hours"] / 24.0,
    )

    # Folded at phase 0.5 with the same duration-matched statistics as MES, so
    # depth, SNR and both derived columns share one definition.
    feats.update(secondary_features(sesmes.get("statistics"), period, t0))

    # Step 4: Add EB/grazing discriminants
    print("Computing EB/grazing discriminants...")
    feats["odd_even_depth_ratio"] = compute_odd_even_depth_ratio(
        time_arr, flux_features, period, t0, duration_days
    )
    feats["ingress_egress_asymmetry"] = compute_ingress_egress_asymmetry(
        time_arr, flux_features, period, t0, duration_days
    )
    # Odd/even significance and an all-phase secondary search, folded from the
    # same statistics as MES and secondary_depth.
    feats.update(
        eb_check_features(sesmes.get("statistics"), period, t0, duration_days)
    )
    print(
        f"EB/Grazing features: odd_even_ratio={feats['odd_even_depth_ratio']:.3f}, "
        f"asymmetry={feats['ingress_egress_asymmetry']:.3f}, "
        f"sec_snr={feats['secondary_depth_snr']:.2f}"
    )

    finite_scaled = np.isfinite(flux_scaled)
    if np.sum(finite_scaled) > 2:
        feats["skewness_flux"] = float(skew(flux_scaled[finite_scaled]))
        feats["kurtosis_flux"] = float(kurtosis(flux_scaled[finite_scaled]))
    else:
        feats["skewness_flux"] = np.nan
        feats["kurtosis_flux"] = np.nan
    feats["outlier_resistance"] = (
        float(
            np.sum(np.abs(flux_scaled[finite_scaled]) > 5) / np.sum(finite_scaled) * 100
        )
        if np.sum(finite_scaled) > 0
        else np.nan
    )

    # Note: For CSV data, we don't have stellar radius information
    feats["planet_radius_rearth"] = np.nan
    feats["planet_radius_rjup"] = np.nan
    for column in ORBIT_COLUMNS + STELLAR_DENSITY_COLUMNS + CENTROID_COLUMNS:
        feats[column] = np.nan
    # Filled once every candidate is known (extract_features_from_arrays).
    for column in SECONDARY_LIMIT_COLUMNS + PHASE_CURVE_COLUMNS:
        feats[column] = np.nan

    # Which bar this row was judged against. Rows recovered below the detection
    # threshold are reported but never mask data, so downstream consumers need
    # to be able to tell them apart. Numeric so the CSV round-trip and the
    # comparison tool's float coercion both stay well behaved.
    feats["mes_threshold_used"] = float(MES_DETECTION_THRESHOLD)
    feats["is_provisional_detection"] = 0.0
    # Overwritten by the caller for anything that does not end up an accepted
    # detection, so the column is present and correct on every emitted row.
    feats["detection_status"] = DETECTION_STATUS_ACCEPTED

    total_time = time.time() - start_time
    print(f"Feature extraction completed in {total_time:.2f} seconds")
    print(f"Total features extracted: {len(feats)}")

    if verbose:
        print("\n=== Extracted features (ordered) ===")
        for k, v in feats.items():
            print(f"{k}: {v}")

    return feats, bls_info, mask_transit


def secondary_features(statistics, period, t0):
    """``SECONDARY_COLUMNS``: the phase-0.5 fold of a candidate's statistics."""
    secondary = secondary_eclipse(statistics, period, t0)
    sec_snr = secondary["snr"]
    finite = np.isfinite(sec_snr)
    return {
        "secondary_depth": secondary["depth"],
        "secondary_depth_snr": sec_snr,
        "secondary_depth_snr_log": (
            float(np.sign(sec_snr) * np.log1p(abs(sec_snr))) if finite else np.nan
        ),
        "secondary_depth_snr_capped": (
            float(np.clip(sec_snr, -100.0, 100.0)) if finite else np.nan
        ),
    }


SECONDARY_LIMIT_COLUMNS = ("secondary_depth_upper_3sigma", "secondary_depth_limit_ratio")
SECONDARY_LIMIT_SIGMA = 3.0


def secondary_limit_features(row):
    """``SECONDARY_LIMIT_COLUMNS`` from a row's phase-0.5 secondary and depth.

    The fold's 1-sigma depth error is 1 / sqrt(sum D) = depth / SNR (depth is
    sum N / sum D and SNR sum N / sqrt(sum D)), so the 3-sigma upper limit on
    the secondary is ``secondary_depth + 3 * secondary_depth / secondary_depth_snr``,
    and the ratio is that over ``depth_mean_per_transit``. A low ratio with
    no secondary means a stellar companion's occultation was ruled out by a
    real measurement, not lost in noise. Pure arithmetic on the row, so old
    CSVs get it without a light curve.
    """
    nan = {column: np.nan for column in SECONDARY_LIMIT_COLUMNS}
    depth = _float_or_nan(row.get("secondary_depth"))
    snr = _float_or_nan(row.get("secondary_depth_snr"))
    primary = _float_or_nan(row.get("depth_mean_per_transit"))
    if not (np.isfinite(depth) and np.isfinite(snr)) or snr == 0:
        return nan
    sigma = abs(depth / snr)
    if not (np.isfinite(sigma) and sigma > 0):
        return nan
    upper = depth + SECONDARY_LIMIT_SIGMA * sigma
    ratio = upper / primary if np.isfinite(primary) and primary > 0 else np.nan
    return {
        "secondary_depth_upper_3sigma": float(upper),
        "secondary_depth_limit_ratio": float(ratio),
    }


def _reported(row):
    """True for a row the search reports as a detection (accepted or provisional)."""
    return row.get("detection_status", DETECTION_STATUS_ACCEPTED) in (
        DETECTION_STATUS_ACCEPTED,
        DETECTION_STATUS_PROVISIONAL,
    )


def _ratio_near(ratio, target, tolerance=SIBLING_SAME_SIGNAL_TOLERANCE):
    return np.isfinite(ratio) and abs(ratio / target - 1.0) <= tolerance


def sibling_gap_masks(time, rows):
    """For each row, the in-transit cadences of the other reported candidates.

    Every other accepted or provisional row's transits are marked, padded to
    ``TRANSIT_MASK_WIDTH`` x T14 as when the search gapped them, except where
    they overlap this row's own transit windows (a sibling at 2P or P/3 must
    not delete this row's events). A sibling at this row's period or at P/2
    is left in: its events fall on this row's phase 0.5, where it may be this
    row's own secondary eclipse, and masking it would hide an EB. Rows with no
    usable ephemeris get an empty mask.
    """
    time = np.asarray(time, dtype=float)
    ephemerides = []
    for row in rows:
        period = _float_or_nan(row.get("period_days"))
        t0 = _float_or_nan(row.get("t0"))
        duration = _float_or_nan(row.get("duration_days"))
        usable = (
            np.isfinite(period) and period > 0 and np.isfinite(t0)
            and np.isfinite(duration) and duration > 0
        )
        ephemerides.append((period, t0, duration) if usable else None)
    windows = {
        index: _periodic_mask(time, *ephemeris, TRANSIT_MASK_WIDTH)
        for index, (row, ephemeris) in enumerate(zip(rows, ephemerides))
        if ephemeris is not None and _reported(row)
    }
    masks = []
    for index, ephemeris in enumerate(ephemerides):
        gap = np.zeros(time.shape, dtype=bool)
        if ephemeris is None:
            masks.append(gap)
            continue
        for other, window in windows.items():
            if other == index:
                continue
            ratio = ephemerides[other][0] / ephemeris[0]
            if _ratio_near(ratio, 1.0) or _ratio_near(ratio, 0.5):
                continue
            gap |= window
        if np.any(gap):
            gap &= ~_periodic_mask(time, *ephemeris, TRANSIT_MASK_WIDTH)
        masks.append(gap)
    return masks


def _float_or_nan(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value if np.isfinite(value) else np.nan


def measure_sibling_masked_secondaries(
    time, flux, period, t0, duration_days, gap_mask=None, feature_cadence_days=None
):
    """``SIBLING_MASKED_COLUMNS`` with the other candidates' transits gapped.

    The phase-0.5 secondary, the all-phase secondary search and the odd/even
    test of a candidate whose ephemeris is known, measured as a fresh run
    measures them (``feature_cadence_days`` bins the detrended series, and a
    transit under ``SHORT_TRANSIT_FEATURE_BINS`` bins keeps the native
    cadence) but with ``gap_mask`` (``sibling_gap_masks``) removed from the
    detrend and the statistics. Without it a second planet at another period
    lands at "any phase" and reads as a secondary eclipse. The light curve is
    detrended around exactly this ephemeris, with no search or refit.
    """
    empty = {
        **secondary_features(None, np.nan, np.nan),
        **eb_check_features(None, period, t0, duration_days),
    }
    if not all(
        np.isfinite(value) and value > 0 for value in (period, duration_days)
    ) or not np.isfinite(t0):
        return empty
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    valid = np.isfinite(time) & np.isfinite(flux)
    if np.sum(valid) < 3:
        return empty
    time_arr = time[valid]
    flux_arr = flux[valid]
    if gap_mask is None:
        gap_arr = np.zeros(time_arr.shape, dtype=bool)
    else:
        gap_arr = np.asarray(gap_mask, dtype=bool)[valid]

    flux_detr, _, _, _ = detrend_with_bls_mask(
        time_arr,
        flux_arr,
        refine_duration=False,
        candidate_hint={"period": period, "t0": t0, "duration": duration_days},
        exclude_mask=gap_arr,
        dealias=False,
        fixed_ephemeris=True,
    )
    if (
        feature_cadence_days is not None
        and duration_days >= SHORT_TRANSIT_FEATURE_BINS * feature_cadence_days
    ):
        rebinned = bin_for_features(time_arr, flux_detr, gap_arr, feature_cadence_days)
        if rebinned is not None:
            time_arr, flux_detr, gap_arr = rebinned
    if np.all(gap_arr):
        return empty
    sesmes = compute_SES_MES(
        time_arr,
        flux_detr,
        period,
        t0,
        duration_days,
        cadence_hours=median_cadence_hours(time_arr[~gap_arr]),
        transit_mask=_periodic_mask(time_arr, period, t0, duration_days),
        gap_mask=gap_arr,
    )
    statistics = sesmes.get("statistics")
    return {
        **secondary_features(statistics, period, t0),
        **eb_check_features(statistics, period, t0, duration_days),
    }


def mask_sibling_secondaries(time, flux, rows, feature_cadence_days=None):
    """Re-measure ``SIBLING_MASKED_COLUMNS`` of every row with its siblings gapped.

    Rows are updated in place and returned. Nothing changes on a star with
    fewer than two reported candidates, or for a row whose siblings are all
    same-signal harmonics (``sibling_gap_masks``).
    """
    if sum(_reported(row) for row in rows) < 2:
        return rows
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    for row, gap in zip(rows, sibling_gap_masks(time, rows)):
        if not np.any(gap):
            continue
        row.update(
            measure_sibling_masked_secondaries(
                time,
                flux,
                _float_or_nan(row.get("period_days")),
                _float_or_nan(row.get("t0")),
                _float_or_nan(row.get("duration_days")),
                gap_mask=gap,
                feature_cadence_days=feature_cadence_days,
            )
        )
    return rows


def measure_eb_checks(time, flux, period, t0, duration_days, gap_mask=None):
    """``EB_CHECK_COLUMNS`` for a candidate whose ephemeris is already known.

    For filling the columns into feature CSVs written before they existed:
    the light curve is detrended around exactly this ephemeris (no search, no
    refit) and the SES/MES statistics are rebuilt the way
    ``_extract_single_candidate_from_arrays`` builds them, so the values come
    from the same functions a fresh run uses. ``gap_mask`` marks the other
    accepted candidates' transits, as in the search. The detrend is rebuilt,
    so the result can differ slightly from what the original run would have
    written.
    """
    empty = eb_check_features(None, period, t0, duration_days)
    if not all(
        np.isfinite(value) and value > 0 for value in (period, duration_days)
    ) or not np.isfinite(t0):
        return empty
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    valid = np.isfinite(time) & np.isfinite(flux)
    if np.sum(valid) < 3:
        return empty
    time_arr = time[valid]
    flux_arr = flux[valid]
    if gap_mask is None:
        gap_arr = np.zeros(time_arr.shape, dtype=bool)
    else:
        gap_arr = np.asarray(gap_mask, dtype=bool)[valid]

    flux_detr, _, mask_transit, _ = detrend_with_bls_mask(
        time_arr,
        flux_arr,
        refine_duration=False,
        candidate_hint={"period": period, "t0": t0, "duration": duration_days},
        exclude_mask=gap_arr,
        dealias=False,
        fixed_ephemeris=True,
    )
    sesmes = compute_SES_MES(
        time_arr,
        flux_detr,
        period,
        t0,
        duration_days,
        cadence_hours=median_cadence_hours(time_arr[~gap_arr]),
        transit_mask=mask_transit,
        gap_mask=gap_arr,
    )
    return eb_check_features(sesmes.get("statistics"), period, t0, duration_days)


def measure_short_transit_depth_change(
    time, flux, period, t0, duration_days, gap_mask=None, feature_cadence_days=None
):
    """Per-transit depth mean and std under the current and the pre-2026-12-12 rule.

    For backfilling CSVs written before ``per_transit_stats_simple`` stopped
    counting the cadences that straddle first and fourth contact: the light
    curve is detrended around exactly this ephemeris, as in
    ``measure_eb_checks``, binned to ``feature_cadence_days`` when given (the
    TESS profile), and both rules are applied to that one series. Returns
    ``{"new_mean", "new_std", "old_mean", "old_std"}`` (NaN when it cannot be
    measured); the difference between them is the rule's effect alone.
    """
    empty = dict.fromkeys(("new_mean", "new_std", "old_mean", "old_std"), np.nan)
    if not all(
        np.isfinite(value) and value > 0 for value in (period, duration_days)
    ) or not np.isfinite(t0):
        return empty
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    valid = np.isfinite(time) & np.isfinite(flux)
    if np.sum(valid) < 3:
        return empty
    time_arr = time[valid]
    flux_arr = flux[valid]
    if gap_mask is None:
        gap_arr = np.zeros(time_arr.shape, dtype=bool)
    else:
        gap_arr = np.asarray(gap_mask, dtype=bool)[valid]

    flux_detr, _, _, _ = detrend_with_bls_mask(
        time_arr,
        flux_arr,
        refine_duration=False,
        candidate_hint={"period": period, "t0": t0, "duration": duration_days},
        exclude_mask=gap_arr,
        dealias=False,
        fixed_ephemeris=True,
    )
    if feature_cadence_days is not None:
        rebinned = bin_for_features(time_arr, flux_detr, gap_arr, feature_cadence_days)
        if rebinned is not None:
            time_arr, flux_detr, gap_arr = rebinned
    flux_features = np.array(flux_detr, dtype=float)
    flux_features[gap_arr] = np.nan

    result = {}
    for prefix, legacy in (("new", False), ("old", True)):
        depths = per_transit_stats_simple(
            time_arr,
            flux_features,
            period,
            t0,
            duration_days,
            legacy_short_transit_floor=legacy,
        ).get("depths", np.array([]))
        result[f"{prefix}_mean"] = float(np.nanmean(depths)) if depths.size else np.nan
        result[f"{prefix}_std"] = float(np.nanstd(depths)) if depths.size else np.nan
    return result


def _mes_optimal_duration(
    time, flux, period, t0, duration_days, gap_mask, *, keep_filled_duration=False
):
    """Return the trial T14 with the highest MES, keeping ties to the input.

    The profile and trapezoid refits in ``detrend_with_bls_mask`` fold the
    un-flattened flux and read widths off a few noisy phase bins, so on a weak
    signal around an active star they can cut T14 by a factor of four. MES
    from the calibrated noise model is the statistic the gate already trusts,
    and maximising it over duration is what Kepler TPS does. A trial must beat
    the incumbent by ``DURATION_AUDIT_MARGIN`` to replace it, so noise alone
    does not move a well-fit T14. With ``keep_filled_duration`` (the TESS
    profile) a shorter trial is not tried when the wings of the box are in
    transit; see ``DURATION_AUDIT_WING_DEPTH_RATIO``.
    """
    if not (
        np.isfinite(period)
        and period > 0
        and np.isfinite(t0)
        and np.isfinite(duration_days)
        and duration_days > 0
    ):
        return duration_days
    positive_steps = np.diff(time)
    positive_steps = positive_steps[positive_steps > 0]
    if positive_steps.size == 0:
        return duration_days
    floor = 2.0 * float(np.median(positive_steps))
    # Same physical cap the BLS refits use: without it the x2-x4 trials widened
    # junk candidates on Kepler-444 to 22-41 h at 62-154 d, beyond what any
    # host allows, and each wide box masks 1.5 x T14 of data per event.
    ceiling = min(0.12 * period, max_physical_duration(period))

    def score(trial):
        result = compute_SES_MES(
            time,
            flux,
            period,
            t0,
            trial,
            transit_mask=_periodic_mask(time, period, t0, trial),
            gap_mask=gap_mask,
        )
        return float(result.get("max_mes", np.nan))

    incumbent = score(duration_days)
    best, best_mes = duration_days, incumbent
    wings_in_transit = keep_filled_duration and _wings_in_transit(
        time, flux, period, t0, duration_days, gap_mask
    )
    for factor in DURATION_AUDIT_FACTORS:
        trial = duration_days * factor
        if trial < floor or trial > ceiling:
            continue
        if factor < 1.0 and wings_in_transit:
            continue
        trial_mes = score(trial)
        if np.isfinite(trial_mes) and trial_mes > best_mes:
            best, best_mes = trial, trial_mes
    if not np.isfinite(incumbent) or best_mes >= DURATION_AUDIT_MARGIN * incumbent:
        return best
    return duration_days


def _wings_in_transit(time, flux, period, t0, duration_days, gap_mask):
    """True when the outer half of the T14 box is itself measurably in transit.

    Compares the median depth of the wings (T14/4 to T14/2 from the centre)
    with the core's, both against the flanks just outside the box. Undecidable
    cases (too few points, no positive core depth) return False, which leaves
    the MES comparison in charge.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    usable = np.isfinite(time) & np.isfinite(flux)
    if gap_mask is not None:
        usable &= ~np.asarray(gap_mask, dtype=bool)
    offset = np.abs(np.mod(time - t0 + 0.5 * period, period) - 0.5 * period)
    core = flux[usable & (offset <= 0.25 * duration_days)]
    wings = flux[
        usable & (offset > 0.25 * duration_days) & (offset <= 0.5 * duration_days)
    ]
    flanks = flux[
        usable & (offset > 0.75 * duration_days) & (offset <= 1.75 * duration_days)
    ]
    if min(core.size, wings.size, flanks.size) < 3:
        return False
    baseline = float(np.median(flanks))
    core_depth = baseline - float(np.median(core))
    wing_depth = baseline - float(np.median(wings))
    if not (np.isfinite(core_depth) and core_depth > 0 and np.isfinite(wing_depth)):
        return False
    return wing_depth >= DURATION_AUDIT_WING_DEPTH_RATIO * core_depth


def _periodic_mask(time, period, t0, duration_days, width_factor=1.0):
    if not (
        np.isfinite(period)
        and period > 0
        and np.isfinite(t0)
        and np.isfinite(duration_days)
        and duration_days > 0
    ):
        return np.zeros(np.asarray(time).shape, dtype=bool)
    phase_days = np.mod(np.asarray(time) - t0 + 0.5 * period, period) - 0.5 * period
    return np.abs(phase_days) <= 0.5 * float(width_factor) * duration_days


def _contiguous_runs(flags, time, max_gap):
    """Return ``(start, stop)`` index pairs for each run of True in ``flags``.

    A run is also broken by a time gap wider than ``max_gap``: consecutive
    array indices can straddle a quarter boundary, and two dips on either side
    of it are separate events, not one long one.
    """
    indices = np.flatnonzero(flags)
    if indices.size == 0:
        return []
    time = np.asarray(time, dtype=float)
    gap = np.diff(time[indices])
    breaks = np.flatnonzero((np.diff(indices) > 1) | (gap > float(max_gap)))
    starts = np.r_[0, breaks + 1]
    stops = np.r_[breaks + 1, indices.size]
    return [
        (int(indices[s]), int(indices[e - 1]) + 1) for s, e in zip(starts, stops)
    ]


def _deep_events(time, flux, active):
    """Locate deep dips among the cadences still available to the search.

    Depths are measured against the robust baseline of the active series, so
    the scale is the same one the detection statistics use. Each event must
    hold at least ``DEEP_EVENT_MIN_CADENCES`` cadences below the core
    threshold, which keeps isolated outliers and cosmic rays out.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    active = np.asarray(active, dtype=bool)
    usable = active & np.isfinite(time) & np.isfinite(flux)
    if np.sum(usable) < 20:
        return []

    values = flux[usable]
    baseline = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - baseline)))
    scatter = 1.4826 * mad
    if not (np.isfinite(baseline) and np.isfinite(scatter) and scatter > 0):
        return []

    steps = np.diff(time[usable])
    steps = steps[np.isfinite(steps) & (steps > 0)]
    cadence = float(np.median(steps)) if steps.size else 0.02
    max_gap = max(3.0 * cadence, 0.1)

    core = usable & (flux < baseline - DEEP_EVENT_CORE_SIGMA * scatter)
    edge = usable & (flux < baseline - DEEP_EVENT_EDGE_SIGMA * scatter)
    if not np.any(core):
        return []

    events = []
    for start, stop in _contiguous_runs(edge, time, max_gap):
        span = slice(start, stop)
        core_in_span = core[span] & usable[span]
        if int(np.sum(core_in_span)) < DEEP_EVENT_MIN_CADENCES:
            continue
        floor = float(np.nanmedian(flux[span][core_in_span]))
        depth = baseline - floor
        if not (np.isfinite(depth) and depth > 0):
            continue
        events.append(
            {
                "start": start,
                "stop": stop,
                "center": float(np.nanmedian(time[span][usable[span]])),
                "depth": depth,
            }
        )
    return events


def _explained_by_accepted(
    center_time, accepted_rows, width_factor=DEEP_EVENT_RESIDUAL_WIDTH
):
    """True if ``center_time`` lands on a transit an accepted candidate predicts."""
    for row in accepted_rows:
        period = float(row.get("period_days", row.get("period", np.nan)))
        t0 = float(row.get("t0", np.nan))
        duration = float(row.get("duration_days", row.get("duration", np.nan)))
        if not (
            np.isfinite(period)
            and period > 0
            and np.isfinite(t0)
            and np.isfinite(duration)
            and duration > 0
        ):
            continue
        phase = np.mod(center_time - t0 + 0.5 * period, period) - 0.5 * period
        if abs(phase) <= 0.5 * float(width_factor) * duration:
            return True
    return False


def _group_events_by_depth(events, tolerance=DEEP_EVENT_DEPTH_GROUP_TOLERANCE):
    """Single-link events whose floors agree to within ``tolerance``."""
    ordered = sorted(events, key=lambda event: event["depth"])
    groups = []
    current = []
    for event in ordered:
        if current:
            previous = current[-1]["depth"]
            reference = max(event["depth"], previous)
            if reference > 0 and abs(event["depth"] - previous) > tolerance * reference:
                groups.append(current)
                current = []
        current.append(event)
    if current:
        groups.append(current)
    return groups


def _unexplained_deep_event_mask(
    time, flux, active, accepted_rows, min_events=MIN_OBSERVED_TRANSIT_EVENTS
):
    """Flag deep dips that no accepted candidate explains and no search can claim.

    Run after an accepted candidate's own windows are removed. Two kinds of
    leftover are withdrawn from the remaining search:

    * events sitting on an accepted candidate's predicted transit, which are
      that candidate's own transits escaping an epoch-drifted mask, and
    * groups of similar-depth events too small to ever be detected on their
      own, since a credible detection needs ``min_events`` transits.

    Anything else is left alone: a group of ``min_events`` or more equal-depth
    dips is a periodic signal a later iteration can still find, and masking it
    would hide a real planet rather than a false alarm.
    """
    time = np.asarray(time, dtype=float)
    active = np.asarray(active, dtype=bool)
    removal = np.zeros(active.shape, dtype=bool)
    events = _deep_events(time, flux, active)
    if not events:
        return removal

    doomed = []
    unclaimed = []
    for event in events:
        if _explained_by_accepted(event["center"], accepted_rows):
            doomed.append(event)
        else:
            unclaimed.append(event)

    residual_count = len(doomed)
    spared = 0
    for group in _group_events_by_depth(unclaimed):
        if len(group) >= int(min_events):
            spared += len(group)
            continue
        doomed.extend(group)

    if not doomed:
        return removal

    for event in doomed:
        start = max(0, event["start"] - DEEP_EVENT_PAD_CADENCES)
        stop = min(removal.size, event["stop"] + DEEP_EVENT_PAD_CADENCES)
        removal[start:stop] = True
    removal &= active

    fraction = float(np.sum(removal)) / float(max(1, active.size))
    if fraction > DEEP_EVENT_MAX_MASK_FRACTION:
        print(
            f"Deep-event sweep would mask {fraction:.1%} of cadences "
            f"(limit {DEEP_EVENT_MAX_MASK_FRACTION:.0%}); skipping"
        )
        return np.zeros(active.shape, dtype=bool)

    print(
        f"Deep-event sweep: {len(doomed)} event(s) removed "
        f"({residual_count} residual of accepted candidates, "
        f"{len(doomed) - residual_count} too few to be detectable), "
        f"{spared} left for later iterations, "
        f"{int(np.sum(removal)):,} cadences"
    )
    return removal


def _same_ephemeris(first, second, period_tolerance=PERIOD_DEDUP_TOLERANCE):
    first_period = float(first.get("period_days", first.get("period", np.nan)))
    second_period = float(second.get("period_days", second.get("period", np.nan)))
    first_t0 = float(first.get("t0", np.nan))
    second_t0 = float(second.get("t0", np.nan))
    first_duration = float(
        first.get("duration_days", first.get("duration", np.nan))
    )
    second_duration = float(
        second.get("duration_days", second.get("duration", np.nan))
    )
    if not (
        np.isfinite(first_period)
        and first_period > 0
        and np.isfinite(second_period)
        and second_period > 0
    ):
        return False
    relative_period_difference = abs(first_period - second_period) / min(
        first_period, second_period
    )
    if relative_period_difference >= period_tolerance:
        return False
    if not (np.isfinite(first_t0) and np.isfinite(second_t0)):
        return True
    reference_period = 0.5 * (first_period + second_period)
    phase_difference = abs(
        np.mod(first_t0 - second_t0 + 0.5 * reference_period, reference_period)
        - 0.5 * reference_period
    )
    duration_tolerance = max(
        value
        for value in (first_duration, second_duration, 0.02)
        if np.isfinite(value) and value > 0
    )
    return phase_difference <= duration_tolerance


def _period_already_accepted(
    candidate, accepted_rows, period_tolerance=PERIOD_DEDUP_TOLERANCE
):
    """True if ``candidate``'s period matches an accepted one, or a harmonic of it.

    Checked on period alone, ignoring phase (unlike ``_same_ephemeris``). A
    deep, many-cycle transit that survives masking imperfectly can resurface
    in a later iteration at numerically the same true period but a drifted
    epoch, since whatever residual structure escapes masking shifts from one
    iteration to the next - a phase-agreement requirement misses these.
    Two unrelated real transiting planets essentially never share a period
    this closely, so period proximity alone is a safe duplicate signal here.

    Integer harmonics count as the same signal, since a candidate at 2x or 1/2x
    an accepted period describes that planet's transits rather than a new one.
    Only ``HARMONIC_DEDUP_RATIOS`` are tested, at the same tight tolerance:
    real systems occupy the near-resonant ratios this could otherwise swallow.
    Kepler-90 alone has b/i at 2.06, i/d at 4.13 and d/e at 1.54, so 3:2 and
    4:1 are deliberately absent and the tolerance must stay small enough to
    leave those pairs untouched.
    """
    candidate_period = float(
        candidate.get("period_days", candidate.get("period", np.nan))
    )
    if not (np.isfinite(candidate_period) and candidate_period > 0):
        return False
    ratios = [1.0]
    for ratio in HARMONIC_DEDUP_RATIOS:
        ratios.extend((float(ratio), 1.0 / float(ratio)))
    for previous in accepted_rows:
        previous_period = float(
            previous.get("period_days", previous.get("period", np.nan))
        )
        if not (np.isfinite(previous_period) and previous_period > 0):
            continue
        for ratio in ratios:
            expected = previous_period * ratio
            if abs(candidate_period - expected) / expected < period_tolerance:
                return True
    return False


def _candidate_passes_mes(
    features,
    diagnostics=None,
    threshold=MES_DETECTION_THRESHOLD,
    min_events=MIN_OBSERVED_TRANSIT_EVENTS,
):
    max_mes = float(features.get("max_mes", np.nan))
    # A transit dims the star. On TIC 29830212 (a 3.7% eclipsing binary) four
    # rows with a per-transit depth down to -7158 ppm were accepted at MES
    # 16-24 from the residuals of the eclipses. A depth that could not be
    # measured (NaN) is not held against the candidate.
    depth = float(features.get("depth_mean_per_transit", np.nan))
    if np.isfinite(depth) and depth <= 0:
        return False
    if diagnostics is None:
        observed_events = min_events
    else:
        observed_events = int(diagnostics.get("n_mes_events", 0))
        # Only where the search profile asks for it (TESS). A value that
        # could not be measured does not fail the candidate.
        floor = diagnostics.get("min_mes_without_strongest_event")
        remaining = diagnostics.get("mes_without_strongest_event", np.nan)
        if floor is not None and np.isfinite(remaining) and remaining < floor:
            return False
    return (
        np.isfinite(max_mes)
        and max_mes >= float(threshold)
        and observed_events >= int(min_events)
    )


def _score_harmonic(statistics, period, epoch, duration_days, reference_time):
    """Best ``(max_mes, epoch, n_events)`` for one trial period."""
    epoch = canonical_epoch(epoch, period, reference_time)
    folded = fold_statistics(statistics, period, epoch, duration_days)
    return float(folded["max_mes"]), epoch, int(folded["max_mes_n_events"])


def _harmonic_trials(
    statistics,
    period,
    epoch,
    duration_days,
    span_days,
    min_events=MIN_OBSERVED_TRANSIT_EVENTS,
):
    """Yield ``(max_mes, period, epoch, n_events)`` for each viable harmonic.

    For an integer multiple the incumbent's transits split into that many
    interleaved sub-trains and only one of them carries the real events, so
    every starting sub-phase is tried. The MES phase scan cannot find these on
    its own: it only spans +-T14/2, never a whole sub-period.
    """
    reference_time = float(statistics["time"][0])
    for factor in HARMONIC_TRIAL_FACTORS:
        trial_period = float(period) * float(factor)
        if trial_period < MIN_SEARCH_PERIOD_DAYS:
            continue
        if trial_period > span_days / float(min_events):
            continue
        if np.floor(span_days / trial_period) < min_events:
            continue
        if factor >= 1.0 and float(factor).is_integer():
            sub_phases = [
                float(epoch) + index * float(period)
                for index in range(int(factor))
            ]
        else:
            # Every transit of the longer period is also a transit of the
            # shorter one, so the epoch carries over untouched.
            sub_phases = [float(epoch)]
        best = None
        for sub_phase in sub_phases:
            score, trial_epoch, n_events = _score_harmonic(
                statistics, trial_period, sub_phase, duration_days, reference_time
            )
            if not np.isfinite(score) or n_events < min_events:
                continue
            if best is None or score > best[0]:
                best = (score, trial_period, trial_epoch, n_events)
        if best is not None:
            yield best


def _group_depth(statistics, indices):
    """Inverse-variance box depth of a set of events, and its uncertainty."""
    denominator = float(np.sum(statistics["D"][indices]))
    if not (np.isfinite(denominator) and denominator > 0):
        return np.nan, np.nan
    return (
        float(np.sum(statistics["N"][indices])) / denominator,
        1.0 / np.sqrt(denominator),
    )


def _carried_by_one_event(statistics, indices, min_rest_mes):
    """True when the strongest event does not belong with the others."""
    if indices.size < 2:
        return True
    ses = statistics["N"][indices] / np.sqrt(statistics["D"][indices])
    strongest = int(np.argmax(ses))
    rest, rest_error = _group_depth(statistics, np.delete(indices, strongest))
    if not np.isfinite(rest) or rest < min_rest_mes * rest_error:
        return True
    depth, error = _group_depth(statistics, indices[[strongest]])
    limit = EVENT_DEPTH_MAX_RATIO * rest
    spread = np.hypot(error, EVENT_DEPTH_MAX_RATIO * rest_error)
    return depth - limit > EVENT_DEPTH_MIN_SIGMA * spread


def _any_flat_event(statistics, indices, depth):
    """True when an event measurably lacks a dip of ``depth``.

    Judged one by one: a second planet's dips on half of a trial's events
    would otherwise hide that the other half are flat.
    """
    depths = statistics["N"][indices] / statistics["D"][indices]
    errors = 1.0 / np.sqrt(statistics["D"][indices])
    return bool(
        np.any(
            (depths < EVENT_DEPTH_REAL_RATIO * depth)
            & (depth - depths >= EVENT_DEPTH_MIN_SIGMA * errors)
        )
    )


def _mostly_displaced(statistics, times, duration_days, depth):
    """True when half of ``times`` have a dip like ``depth`` within one T14.

    Transits moved by timing variations are late or early, not missing. Half,
    because noise puts such a dip near a few of many truly flat events.
    """
    series_time = statistics["time"]
    usable = np.isfinite(statistics["N"]) & (statistics["D"] > 0)
    displaced = 0
    for centre in times:
        first, last = np.searchsorted(
            series_time, (centre - duration_days, centre + duration_days)
        )
        window = np.arange(first, last)[usable[first:last]]
        depths = statistics["N"][window] / statistics["D"][window]
        errors = 1.0 / np.sqrt(statistics["D"][window])
        displaced += bool(
            np.any(
                (depths >= EVENT_DEPTH_REAL_RATIO * depth)
                & (depths >= EVENT_DEPTH_MIN_SIGMA * errors)
            )
            and np.max(depths) <= EVENT_DEPTH_MAX_RATIO * depth
        )
    return 2 * displaced >= len(times)


def _choose_trial(trials):
    """The highest-MES trial, or the shortest period among those tied with it."""
    best = max(trial[0] for trial in trials)
    return min(
        (trial for trial in trials if trial[0] >= EVENT_DEPTH_TIE * best),
        key=lambda trial: trial[1],
    )


def _event_depth_trials(
    statistics, period, epoch, duration_days, min_events, min_rest_mes=4.0
):
    """Small-integer ratios of ``period`` that the event depths prefer.

    A trial period and the incumbent share some events; each may predict others
    of its own. The trial wins when the events only the incumbent predicts are
    flat and the events only the trial predicts dip like the shared ones, with
    at least one such event observed on either side. The comparison needs no
    margin in MES and no limit on the period beyond ``min_events`` observed
    events: TOI-7471.01 was kept at a period with flat events because every
    longer one is beyond half the observed time. A trial must also keep
    ``min_rest_mes`` without its strongest event, and that event must be about
    as deep as the rest. Returns a list of ``(MES, period, epoch, n_events)``.

    Two planets near a resonance are not confused: the events one of them does
    not predict are the other's real transits, or drift off its flat stretches.
    """
    folded = fold_statistics(statistics, period, epoch, duration_days)
    offset = folded["best_phase_offset"]
    if not np.isfinite(offset):
        return []
    epoch = float(epoch) + float(offset)
    own = fold_statistics(statistics, period, epoch, duration_days)
    own_times, own_indices = own["event_times"], own["event_indices"]
    reference_time = float(statistics["time"][0])
    sigma = EVENT_DEPTH_MIN_SIGMA
    trials = []
    for a in range(1, EVENT_DEPTH_MAX_INTEGER + 1):
        for b in range(1, EVENT_DEPTH_MAX_INTEGER + 1):
            if a == b or np.gcd(a, b) != 1:
                continue
            trial_period = float(period) * a / b
            if trial_period < EVENT_DEPTH_MIN_PERIOD_DAYS:
                continue
            # The incumbent's transits split into ``a`` interleaved trains; the
            # trial can start on any of them.
            for step in range(a):
                trial_epoch = canonical_epoch(
                    epoch + step * float(period), trial_period, reference_time
                )
                trial = fold_statistics(
                    statistics, trial_period, trial_epoch, duration_days
                )
                times, indices = trial["event_times"], trial["event_indices"]
                if indices.size < min_events or own_times.size == 0:
                    continue
                near = 0.5 * float(duration_days)
                apart = np.abs(own_times[:, None] - times[None, :])
                skipped = apart.min(axis=1) > near
                dropped = own_indices[skipped]
                added = indices[apart.min(axis=0) > near]
                shared = indices[apart.min(axis=0) <= near]
                if shared.size == 0 or dropped.size + added.size == 0:
                    continue
                depth, error = _group_depth(statistics, shared)
                if not (np.isfinite(depth) and depth >= sigma * error):
                    continue
                if dropped.size:
                    flat, flat_error = _group_depth(statistics, dropped)
                    if not (
                        flat <= EVENT_DEPTH_FLAT_RATIO * depth
                        and depth - flat >= sigma * np.hypot(error, flat_error)
                    ) or _mostly_displaced(
                        statistics, own_times[skipped], duration_days, depth
                    ):
                        continue
                if added.size:
                    dip, dip_error = _group_depth(statistics, added)
                    if not (
                        EVENT_DEPTH_REAL_RATIO * depth
                        <= dip
                        <= EVENT_DEPTH_MAX_RATIO * depth
                        and dip >= sigma * dip_error
                    ) or _any_flat_event(statistics, added, depth):
                        continue
                    alike = max(dip / depth, depth / dip) <= EVENT_DEPTH_SAME_RATIO
                    if not alike and abs(dip - depth) >= sigma * np.hypot(
                        error, dip_error
                    ):
                        continue
                if _carried_by_one_event(statistics, indices, min_rest_mes):
                    continue
                # At the phase the events were checked at, not the best nearby.
                score = float(trial["MES"])
                if np.isfinite(score):
                    trials.append(
                        (score, trial_period, trial_epoch, int(indices.size))
                    )
    return trials


def _reconcile_accepted_harmonic(
    time_values,
    flux_values,
    accepted,
    accepted_info,
    gap_mask,
    accepted_rows,
    *,
    verbose=False,
    refine_duration=True,
    use_tls=False,
    mask_eclipses=False,
    search_profile=None,
    depths_only=False,
):
    """Adopt the harmonic of an accepted candidate with the best MES.

    Runs before the candidate is masked, because the damage a harmonic does is
    done by its mask: a P/2 alias predicts a window over every real transit, so
    once it is applied the planet cannot be recovered by any later iteration.

    ``depths_only`` leaves the MES comparison out, for a candidate that has not
    passed the gate: only its event depths may move it.

    Returns ``(features, info, verdict)`` with verdict in ``kept``, ``adopted``
    or ``duplicate``.
    """
    statistics = accepted_info.get("sesmes_statistics") if accepted_info else None
    if statistics is None or statistics["time"].size == 0:
        return accepted, accepted_info, "kept"

    period = float(accepted.get("period_days", np.nan))
    epoch = float(accepted.get("t0", np.nan))
    duration_days = float(accepted.get("duration_days", np.nan))
    if not (
        np.isfinite(period)
        and period > 0
        and np.isfinite(epoch)
        and np.isfinite(duration_days)
        and duration_days > 0
    ):
        return accepted, accepted_info, "kept"

    # Re-fold the incumbent rather than trusting its stored max_mes, so it and
    # the trials are scored by the same statistics object at the same offset.
    incumbent = float(
        fold_statistics(statistics, period, epoch, duration_days)["max_mes"]
    )
    if not np.isfinite(incumbent):
        return accepted, accepted_info, "kept"

    if search_profile is None:
        search_profile = DEFAULT_PROFILE
    min_events = search_profile.min_transit_events
    span_days = search_baseline_days(time_values, search_profile.period_baseline)
    trials = list(
        _harmonic_trials(
            statistics, period, epoch, duration_days, span_days, min_events
        )
    )
    trials = [
        t
        for t in trials
        if not depths_only and t[0] >= HARMONIC_ADOPT_MARGIN * incumbent
    ]
    if search_profile.settle_period_on_event_depths:
        # The event depths outrank the MES margin where they can decide.
        settled = _event_depth_trials(
            statistics,
            period,
            epoch,
            duration_days,
            min_events,
            search_profile.min_mes_without_strongest_event or 0.0,
        )
        if settled:
            trials = [_choose_trial(settled)]
    if not trials:
        return accepted, accepted_info, "kept"

    score, trial_period, trial_epoch, _events = max(trials, key=lambda t: t[0])
    if score < MES_DETECTION_THRESHOLD:
        return accepted, accepted_info, "kept"

    if _period_already_accepted({"period_days": trial_period}, accepted_rows):
        print(
            f"Harmonic reconciliation: P={period:.6f} d resolves to "
            f"{trial_period:.6f} d, already accepted - dropping as a duplicate"
        )
        return accepted, accepted_info, "duplicate"

    print(
        f"Harmonic reconciliation: P={period:.6f} d (max_mes={incumbent:.2f}) "
        f"-> {trial_period:.6f} d (max_mes={score:.2f}); re-measuring"
    )
    # Every fold-derived feature was measured at the old period and is now
    # wrong, so the row has to be rebuilt rather than patched. De-aliasing is
    # off: it ranks on BLS power, which is what preferred the harmonic here.
    measured_features, measured_info, _ = _extract_single_candidate_from_arrays(
        time_values,
        flux_values,
        verbose=verbose,
        refine_duration=refine_duration,
        use_tls=use_tls,
        mask_eclipses=mask_eclipses,
        candidate_hint={
            "period": trial_period,
            "duration": duration_days,
            "t0": trial_epoch,
        },
        gap_mask=gap_mask,
        dealias=False,
        search_profile=search_profile,
    )
    measured_period = float(measured_features.get("period_days", np.nan))
    drifted = (
        not np.isfinite(measured_period)
        or abs(measured_period - trial_period) / trial_period
        >= PERIOD_DEDUP_TOLERANCE
    )
    if drifted or not _candidate_passes_mes(
        measured_features, measured_info, min_events=min_events
    ):
        print(
            "Harmonic re-measure did not confirm the longer period; "
            "keeping the original candidate"
        )
        return accepted, accepted_info, "kept"
    return measured_features, measured_info, "adopted"


def _latest_measurements(measured_rejects):
    """Collapse repeated measurements of one ephemeris down to the last one.

    Later measurements have more gapping applied, so they are the least
    contaminated by deeper signals still standing in the series.
    """
    latest = []
    for features, info in measured_rejects:
        replaced = False
        for index, (previous_features, _previous_info) in enumerate(latest):
            if _same_ephemeris(features, previous_features):
                latest[index] = (features, info)
                replaced = True
                break
        if not replaced:
            latest.append((features, info))
    return latest


def _collect_false_candidates(measured_rejects, harmonic_duplicates, reported_rows):
    """Every measured peak the search declined, as negative-example rows.

    Only fully measured candidates are eligible: the provisional screen's
    four-key stubs never enter ``measured_rejects``, so each returned row
    carries the complete feature schema and is directly comparable to a
    detection. Nothing here ever masked a cadence.

    ``reported_rows`` is everything already going into the output - accepted
    detections and provisional recoveries - so a peak that describes a planet
    the run already reported is not emitted a second time under a different
    verdict.
    """
    emitted = list(reported_rows)
    collected = []

    def _claim(features, status):
        if _period_already_accepted(features, emitted):
            return
        if any(_same_ephemeris(features, previous) for previous in emitted):
            return
        row = dict(features)
        row["detection_status"] = status
        # It cleared no detection bar and masked nothing, which is exactly what
        # this column has always meant.
        row["is_provisional_detection"] = 1.0
        collected.append(row)
        emitted.append(row)

    for features, _info in _latest_measurements(measured_rejects):
        _claim(features, DETECTION_STATUS_REJECTED)
    for features in harmonic_duplicates:
        _claim(features, DETECTION_STATUS_HARMONIC_DUPLICATE)

    if collected:
        print(
            f"Emitting {len(collected)} false candidate(s) alongside "
            f"{len(reported_rows)} reported detection(s)"
        )
    return collected


def _recover_subthreshold_candidates(
    measured_rejects,
    accepted_rows,
    threshold=RECOVERY_MES_THRESHOLD,
    limit=MAX_RECOVERED_CANDIDATES,
    min_events=MIN_OBSERVED_TRANSIT_EVENTS,
):
    """Report measured peaks that missed the detection gate.

    Called only once the search has stopped for want of signal. Nothing is
    masked afterwards, which is what makes a looser bar safe here: an accepted
    candidate costs an iteration slot and removes cadences from everything
    found after it, while a recovered one costs a row.

    ``measured_rejects`` holds only fully measured candidates. The provisional
    screen's four-key stubs never enter it, so a recovered row always carries
    the complete feature schema.
    """
    latest = _latest_measurements(measured_rejects)

    eligible = []
    for features, info in latest:
        if not _candidate_passes_mes(
            features, info, threshold=threshold, min_events=min_events
        ):
            continue
        if _period_already_accepted(features, accepted_rows):
            continue
        eligible.append((features, info))

    eligible.sort(key=lambda item: float(item[0].get("max_mes", -np.inf)), reverse=True)
    recovered = []
    for features, _info in eligible[: int(limit)]:
        row = dict(features)
        row["mes_threshold_used"] = float(threshold)
        row["is_provisional_detection"] = 1.0
        row["detection_status"] = DETECTION_STATUS_PROVISIONAL
        recovered.append(row)
        print(
            f"Recovered provisional candidate: P={row['period_days']:.6f} d, "
            f"max_mes={float(row.get('max_mes', np.nan)):.2f} "
            f"(below {MES_DETECTION_THRESHOLD:.1f}, reported but not masked)"
        )
    return recovered


SHARED_EVENT_MAX_TRANSITS = 3


def _event_centres(time, period, t0, duration):
    """Predicted transit centres that fall on observed cadences."""
    if not (np.isfinite(period) and np.isfinite(t0) and period > 0):
        return np.empty(0)
    first = np.ceil((time[0] - t0) / period)
    last = np.floor((time[-1] - t0) / period)
    centres = t0 + period * np.arange(first, last + 1)
    if centres.size == 0:
        return centres
    nearest = np.clip(np.searchsorted(time, centres), 1, time.size - 1)
    gap = np.minimum(
        np.abs(time[nearest] - centres), np.abs(time[nearest - 1] - centres)
    )
    reach = max(0.5 * duration, 0.0) if np.isfinite(duration) else 0.0
    return centres[gap <= reach]


def _order_shared_events_by_transits(entries, time, threshold):
    """Try a peak with more transits before a few-transit peak sharing one.

    ``entries`` are dicts with ``period``, ``t0``, ``duration``, ``max_mes``
    and ``n_events``, already in the order they would be tried. A peak with at
    most ``SHARED_EVENT_MAX_TRANSITS`` transits gives way to a later peak that
    passes ``threshold``, has more transits and puts one on the same event.
    Periods in an integer or half-integer ratio are left alone: those are
    aliases of one signal, which ``_reconcile_accepted_harmonic`` settles on
    MES, not two signals. Returns the new order as indices.
    """
    time = np.asarray(time, dtype=float)
    remaining = list(range(len(entries)))
    ordered = []
    while remaining:
        head = entries[remaining[0]]
        promoted = None
        if 0 < head["n_events"] <= SHARED_EVENT_MAX_TRANSITS:
            centres = _event_centres(
                time, head["period"], head["t0"], head["duration"]
            )
            for position in remaining[1:]:
                other = entries[position]
                if not (
                    other["n_events"] > head["n_events"]
                    and np.isfinite(other["max_mes"])
                    and other["max_mes"] >= threshold
                    and np.isfinite(other["period"])
                    and other["period"] > 0
                ):
                    continue
                doubled = 2.0 * head["period"] / other["period"]
                if abs(doubled - round(doubled)) < 0.03:
                    continue
                offset = np.abs(
                    (centres - other["t0"] + 0.5 * other["period"]) % other["period"]
                    - 0.5 * other["period"]
                )
                reach = 0.5 * max(head["duration"], other["duration"])
                if np.any(offset <= reach):
                    promoted = position
                    break
        if promoted is None:
            ordered.append(remaining.pop(0))
        else:
            remaining.remove(promoted)
            remaining.insert(0, promoted)
    return ordered


def _quick_candidate_diagnostics(time, flux, hint, gap_mask=None):
    period = float(hint.get("period", np.nan))
    duration = float(hint.get("duration", np.nan))
    t0 = float(hint.get("t0", np.nan))
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    positive_steps = np.diff(time)
    positive_steps = positive_steps[np.isfinite(positive_steps) & (positive_steps > 0)]
    cadence_hours = (
        float(np.median(positive_steps) * 24.0)
        if positive_steps.size
        else np.nan
    )
    transit_mask = _periodic_mask(time, period, t0, duration)
    result = compute_SES_MES(
        time,
        flux,
        period,
        t0,
        duration,
        cadence_hours=cadence_hours,
        transit_mask=transit_mask,
        gap_mask=gap_mask,
    )
    return {
        "max_mes": float(result.get("max_mes", np.nan)),
        "n_mes_events": int(np.sum(np.isfinite(result.get("SES", [])))),
    }


def extract_features_from_arrays(
    tTime,
    flux,
    verbose=False,
    refine_duration=True,
    use_tls=False,
    mask_eclipses=False,
    include_false_candidates=False,
    label_output_candidates=False,
    confirmed_rows=None,
    *,
    progress=None,
    search_profile=None,
):
    """Iteratively extract MES-qualified transit candidates from one light curve.

    ``search_profile`` (a ``search_profile.SearchProfile``) sets how many
    observed transits a detection needs and which baseline bounds the period
    range. The default is the Kepler rule: three transits, first-to-last span.

    Each iteration computes one global BLS periodogram, ranks independent local
    maxima, and measures them in descending power order until one reaches the
    7.1 MES threshold. Accepted transit windows are padded and removed from the
    next iteration. This is a first masking implementation, not model
    subtraction or a joint multi-planet fit.

    A candidate whose period nearly matches an already-accepted one is treated
    as a duplicate regardless of phase: imperfectly masked deep transits can
    resurface at the same period with a drifted epoch in a later iteration.

    ``include_false_candidates`` additionally returns every peak the search
    measured and declined, so a training set can be built from the negatives
    the run produced rather than from detections alone. They are marked by
    ``detection_status`` and never masked anything, so the detections are
    bit-for-bit what they would have been with the flag off.

    ``label_output_candidates`` stamps ``candidate_label`` on each returned row
    by pairing its period against ``confirmed_rows`` (a DataFrame or a path to
    a confirmed CSV). Without a catalog every row is labelled ``UNKNOWN``.
    """
    if search_profile is None:
        search_profile = DEFAULT_PROFILE
    min_events = search_profile.min_transit_events
    time_values = np.asarray(tTime)
    flux_values = np.asarray(flux)
    finite = np.isfinite(time_values) & np.isfinite(flux_values)
    if np.sum(finite) < 3:
        raise ValueError("too few valid points")
    time_values = time_values[finite]
    flux_values = flux_values[finite]
    active = np.ones(time_values.size, dtype=bool)
    accepted_rows = []
    rejected_ephemerides = []
    # Candidates that cleared the MES gate but resolved onto a planet already
    # reported. They masked nothing, so they are only ever output as negatives.
    harmonic_duplicates = []
    # Only the fully measured rejects, so the recovery pass never has to deal
    # with the provisional screen's four-key stubs.
    measured_rejects = []

    for iteration in range(MAX_TRANSIT_CANDIDATES):
        if np.sum(active) < MIN_SEARCH_POINTS:
            break
        if progress is not None:
            # Local import: api imports this module, so a top-level import
            # would be circular. An exception from the callback is a
            # cancellation request and must propagate.
            from .api import ProgressEvent

            progress(
                ProgressEvent(
                    stage="period_search",
                    message=f"Evaluating candidate {iteration + 1}",
                )
            )
        print(
            f"\n=== Transit search iteration {iteration + 1} "
            f"({np.sum(active):,} active cadences) ==="
        )
        gapped = ~active
        features, bls_info, _ = _extract_single_candidate_from_arrays(
            time_values,
            flux_values,
            verbose=verbose,
            refine_duration=refine_duration,
            use_tls=use_tls,
            mask_eclipses=mask_eclipses,
            gap_mask=gapped,
            search_profile=search_profile,
        )
        ranked_peaks = list(bls_info.get("search_candidates", []))
        # Try the queue in order of quick MES rather than BLS power. BLS power
        # on an active star favours long boxes threaded through leftover
        # variability; the first candidate past the gate wins the iteration,
        # so on Kepler-411 a MES 8.6 artefact at 10.4 d beat planet c (MES
        # 212) and masked 17% of the data. MES is the calibrated statistic.
        quick_cache = {}
        scored = [(float(features.get("max_mes", np.nan)), 0, (features, bls_info, None))]
        for order, peak in enumerate(ranked_peaks[1:MAX_PEAKS_TO_VALIDATE], start=1):
            quick_info = _quick_candidate_diagnostics(
                time_values, flux_values, peak, gap_mask=gapped
            )
            quick_cache[id(peak)] = quick_info
            scored.append((quick_info["max_mes"], order, (None, None, peak)))
        scored.sort(key=lambda item: (-np.nan_to_num(item[0], nan=-np.inf), item[1]))
        if search_profile.prefer_shared_events_to_more_transits:
            described = []
            for quick_mes, _, (first_features, first_info, peak) in scored:
                if peak is None:
                    described.append(
                        {
                            "period": float(first_features.get("period_days", np.nan)),
                            "t0": float(first_features.get("t0", np.nan)),
                            "duration": float(
                                first_features.get("duration_days", np.nan)
                            ),
                            "max_mes": quick_mes,
                            "n_events": int(first_info.get("n_mes_events", 0)),
                        }
                    )
                else:
                    described.append(
                        {
                            "period": float(peak.get("period", np.nan)),
                            "t0": float(peak.get("t0", np.nan)),
                            "duration": float(peak.get("duration", np.nan)),
                            "max_mes": quick_mes,
                            "n_events": quick_cache[id(peak)]["n_mes_events"],
                        }
                    )
            scored = [
                scored[index]
                for index in _order_shared_events_by_transits(
                    described, time_values, MES_DETECTION_THRESHOLD
                )
            ]
        attempts = [entry for _, _, entry in scored]

        accepted = None
        accepted_info = None
        refined_peaks = 1
        for measured_features, measured_info, hint in attempts:
            if measured_features is None:
                hint_ephemeris = {
                    "period_days": hint.get("period", np.nan),
                    "t0": hint.get("t0", np.nan),
                    "duration_days": hint.get("duration", np.nan),
                }
                if _period_already_accepted(hint_ephemeris, accepted_rows) or any(
                    _same_ephemeris(hint_ephemeris, previous)
                    for previous in rejected_ephemerides
                ):
                    continue
                quick_info = quick_cache[id(hint)]
                quick_features = {
                    "period_days": hint.get("period", np.nan),
                    "t0": hint.get("t0", np.nan),
                    "duration_days": hint.get("duration", np.nan),
                    "max_mes": quick_info["max_mes"],
                }
                if not _candidate_passes_mes(
                    quick_features,
                    quick_info,
                    threshold=PROVISIONAL_MES_THRESHOLD,
                    min_events=min_events,
                ):
                    rejected_ephemerides.append(quick_features)
                    print(
                        f"Skipped queued peak P={quick_features['period_days']:.6f} d: "
                        f"provisional max_mes={quick_features['max_mes']:.2f}, "
                        f"events={quick_info['n_mes_events']}"
                    )
                    continue
                if refined_peaks >= MAX_REFINED_PEAKS_PER_ITERATION:
                    print("Reached the queued-peak refinement budget")
                    break
                refined_peaks += 1
                (
                    measured_features,
                    measured_info,
                    _,
                ) = _extract_single_candidate_from_arrays(
                    time_values,
                    flux_values,
                    verbose=verbose,
                    refine_duration=refine_duration,
                    use_tls=use_tls,
                    mask_eclipses=mask_eclipses,
                    candidate_hint=hint,
                    gap_mask=gapped,
                    search_profile=search_profile,
                )
                # The de-aliaser adopts an integer multiple on a 0.98 x BLS-power
                # tie, so a queued planet can come back at 10P with too few events
                # in phase to pass (Kepler-444e: 7.74 d -> 77.5 d, MES 5.7). Its
                # queued period is then never tried. Retry it as queued; harmonics
                # are still settled on MES by _reconcile_accepted_harmonic.
                hint_period = float(hint.get("period", np.nan))
                moved = abs(
                    float(measured_features.get("period_days", np.nan)) / hint_period - 1.0
                ) > DEALIAS_RETRY_TOLERANCE
                if moved and not _candidate_passes_mes(
                    measured_features, measured_info, min_events=min_events
                ):
                    retry_features, retry_info, _ = _extract_single_candidate_from_arrays(
                        time_values,
                        flux_values,
                        verbose=verbose,
                        refine_duration=refine_duration,
                        use_tls=use_tls,
                        mask_eclipses=mask_eclipses,
                        candidate_hint=hint,
                        gap_mask=gapped,
                        search_profile=search_profile,
                        dealias=False,
                    )
                    if _candidate_passes_mes(
                        retry_features, retry_info, min_events=min_events
                    ):
                        measured_features, measured_info = retry_features, retry_info
            if _period_already_accepted(measured_features, accepted_rows) or any(
                _same_ephemeris(measured_features, previous)
                for previous in rejected_ephemerides
            ):
                continue
            if _candidate_passes_mes(
                measured_features, measured_info, min_events=min_events
            ):
                accepted = measured_features
                accepted_info = measured_info
                break
            # A wrong period dilutes MES, so a planet can miss the gate there
            # and pass at its own: TOI-6833.01 read 7.07 at 2/5 of its period.
            if (
                search_profile.settle_period_on_event_depths
                and float(measured_features.get("max_mes", np.nan))
                >= RECOVERY_MES_THRESHOLD
            ):
                settled_features, settled_info, verdict = _reconcile_accepted_harmonic(
                    time_values,
                    flux_values,
                    measured_features,
                    measured_info,
                    gapped,
                    accepted_rows,
                    verbose=verbose,
                    refine_duration=refine_duration,
                    use_tls=use_tls,
                    mask_eclipses=mask_eclipses,
                    search_profile=search_profile,
                    depths_only=True,
                )
                if verdict == "adopted":
                    accepted, accepted_info = settled_features, settled_info
                    break
            rejected_ephemerides.append(measured_features)
            # The statistics object is only useful while its candidate is live,
            # and it is large; keeping one per reject would grow without bound.
            measured_rejects.append(
                (
                    measured_features,
                    {k: v for k, v in measured_info.items() if k != "sesmes_statistics"},
                )
            )
            observed_events = int(measured_info.get("n_mes_events", 0))
            print(
                f"Rejected BLS candidate P={measured_features['period_days']:.6f} d: "
                f"max_mes={measured_features['max_mes']:.2f}, "
                f"events={observed_events}, "
                f"without strongest event="
                f"{float(measured_info.get('mes_without_strongest_event', np.nan)):.2f} "
                f"(requires MES >= {MES_DETECTION_THRESHOLD:.1f} and "
                f">= {min_events} events)"
            )

        if accepted is None:
            print("No remaining independent BLS peak passed the MES threshold")
            # The search stopped for want of signal rather than for want of
            # budget, so this is the point at which sub-threshold peaks are
            # worth reporting. The other loop exits leave signal on the table.
            accepted_rows.extend(
                _recover_subthreshold_candidates(
                    measured_rejects,
                    accepted_rows,
                    threshold=RECOVERY_MES_THRESHOLD,
                    limit=MAX_RECOVERED_CANDIDATES,
                    min_events=min_events,
                )
            )
            break

        # Settle the harmonic before anything is masked: the mask below is
        # built from this ephemeris, and a P/2 alias's mask covers every real
        # transit of the planet it came from.
        accepted, accepted_info, verdict = _reconcile_accepted_harmonic(
            time_values,
            flux_values,
            accepted,
            accepted_info,
            gapped,
            accepted_rows,
            verbose=verbose,
            refine_duration=refine_duration,
            use_tls=use_tls,
            mask_eclipses=mask_eclipses,
            search_profile=search_profile,
        )
        if verdict == "duplicate":
            rejected_ephemerides.append(dict(accepted))
            harmonic_duplicates.append(dict(accepted))
            continue

        accepted_rows.append(accepted)
        print(
            f"Accepted candidate {len(accepted_rows)}: "
            f"P={accepted['period_days']:.6f} d, "
            f"max_mes={accepted['max_mes']:.2f}"
        )
        remove_from_active = _periodic_mask(
            time_values,
            accepted["period_days"],
            accepted["t0"],
            accepted["duration_days"],
            width_factor=TRANSIT_MASK_WIDTH,
        ) & active
        if not np.any(remove_from_active):
            break
        active[remove_from_active] = False

        # The periodic mask only removes what this candidate predicts. Deep
        # dips left behind belong to something else, and BLS will weave a box
        # train through them next iteration if they stay in the search. The
        # sweep needs the detrended series: on raw flux, stellar variability
        # alone would drift below any fixed depth threshold.
        sweep_flux = (
            accepted_info.get("flux_detrended") if accepted_info is not None else None
        )
        if sweep_flux is not None and np.shape(sweep_flux) == time_values.shape:
            active[
                _unexplained_deep_event_mask(
                    time_values,
                    sweep_flux,
                    active,
                    accepted_rows,
                    min_events=min_events,
                )
            ] = False

        masked_fraction = 1.0 - float(np.sum(active)) / float(active.size)
        if masked_fraction >= MAX_CUMULATIVE_MASK_FRACTION:
            print(
                f"Stopping after masking {masked_fraction:.1%} of valid cadences"
            )
            break

    # Deliberately outside the loop: recovery above runs only where the search
    # stopped for want of signal, but the budget exits (candidate cap, mask
    # fraction) leave just as many measured negatives behind.
    if include_false_candidates:
        accepted_rows.extend(
            _collect_false_candidates(
                measured_rejects, harmonic_duplicates, accepted_rows
            )
        )

    rows = sorted(
        accepted_rows,
        key=lambda row: float(row.get("period_days", np.inf)),
    )
    # Each candidate's own pass gapped only the candidates accepted before it,
    # so a later sibling's transits could read as its secondary eclipse.
    mask_sibling_secondaries(
        time_values,
        flux_values,
        rows,
        feature_cadence_days=search_profile.feature_cadence_days,
    )
    for row, curve in zip(rows, phase_curve_rows(time_values, flux_values, rows)):
        row.update(secondary_limit_features(row))
        row.update(curve)
    if label_output_candidates:
        rows = label_candidate_rows(rows, confirmed_rows)
        print(f"Candidate labels: {summarize_labels(rows)}")
    return rows


def extract_all_features_from_csv(
    csv_path,
    verbose=False,
    refine_duration=True,
    use_tls=False,
    mask_eclipses=False,
    include_false_candidates=False,
    label_output_candidates=False,
    confirmed_rows=None,
    include_ml_cutouts=False,
):
    """Extract candidate feature rows from a light-curve CSV."""
    import pandas as pd

    print(f"Loading light curve data from: {csv_path}")

    # Read the CSV file
    df = pd.read_csv(csv_path)
    time = df["time"].values
    flux = df["flux"].values

    print(f"CSV loaded: {len(time):,} data points")
    print(f"File size: {os.path.getsize(csv_path) / 1024 / 1024:.2f} MB")

    if verbose:
        print(f"Loaded light curve data from: {csv_path}")
        print(f"Data points: {len(time)}")

    # Use the same feature extraction logic as extract_all_features_v2
    feature_rows = extract_features_from_arrays(
        time,
        flux,
        verbose=verbose,
        refine_duration=refine_duration,
        use_tls=use_tls,
        mask_eclipses=mask_eclipses,
        include_false_candidates=include_false_candidates,
        label_output_candidates=label_output_candidates,
        confirmed_rows=confirmed_rows,
    )
    return feature_rows


def extract_features_from_lightcurve(
    lc,
    verbose=False,
    refine_duration=True,
    use_tls=False,
    mask_eclipses=False,
    include_false_candidates=False,
    label_output_candidates=False,
    confirmed_rows=None,
    *,
    progress=None,
    search_profile=None,
):
    """Extract candidate feature rows from a LightCurve object."""
    time = lc.time.value
    flux = lc.flux.value

    # Use the internal function for feature extraction
    feature_rows = extract_features_from_arrays(
        time,
        flux,
        verbose=verbose,
        refine_duration=refine_duration,
        use_tls=use_tls,
        mask_eclipses=mask_eclipses,
        include_false_candidates=include_false_candidates,
        label_output_candidates=label_output_candidates,
        confirmed_rows=confirmed_rows,
        progress=progress,
        search_profile=search_profile,
    )

    # Planet radius and orbit from the star's catalogue values, when present.
    star = stellar_parameters(lc.meta)
    stellar_radius = star["radius_rsun"]
    for feats in feature_rows:
        if np.isfinite(stellar_radius):
            depth = feats["depth_mean_per_transit"]
            if np.isfinite(depth) and depth >= 0:
                Rp_over_Rs = np.sqrt(depth)
                feats["planet_radius_rearth"] = stellar_radius * 109.1 * Rp_over_Rs
                feats["planet_radius_rjup"] = stellar_radius * 9.731 * Rp_over_Rs
        feats.update(orbital_properties(feats.get("period_days"), star))
        feats.update(
            stellar_density_features(
                feats.get("period_days"),
                feats.get("duration_days"),
                feats.get("depth_mean_per_transit"),
                star["logg"],
                stellar_radius,
            )
        )

    # Blend diagnostics from the file's own centroid columns and CROWDSAP.
    for feats, blend in zip(feature_rows, centroid_features(lc, feature_rows)):
        feats.update(blend)

    return feature_rows
