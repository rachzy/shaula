# Ground simulation pilot · 23 December 2026

**12 of 67 source signals (17.9%) produced a qualifying row.** The simulation reproduces the main pattern of missing features. It underrepresents strong detections, and only two simulated impostors qualify. This is a pilot for deciding how to proceed. No Fang model was fitted or scored. No full download was started.

## Yield

Source counts are mutually exclusive. A qualifying source can also contribute noise rows. Noise-only means no qualifying night and at least one noise night. Neither means no output. All labels below are the original space labels.

| Source label | Sources | Qualifying | Noise only | Neither | Qualifying fraction |
|---|---:|---:|---:|---:|---:|
| CONFIRMED | 35 | 10 | 12 | 13 | 28.6% |
| FALSE-POSITIVE | 32 | 2 | 17 | 13 | 6.3% |
| Total | 67 | 12 | 29 | 26 | 17.9% |

| Source label | Qualifying nights | Noise nights | Other nights | Stitched rows | Single-night noise rows |
|---|---:|---:|---:|---:|---:|
| CONFIRMED | 18 | 28 | 82 | 10 | 28 |
| FALSE-POSITIVE | 4 | 68 | 67 | 2 | 68 |
| Total | 22 | 96 | 149 | 12 | 96 |

The draw requested 292 windows. The source light curves supplied 267 distinct observed epochs across the signals, with no replacement within a signal. One qualifying impostor was a TOI false positive and one was unmatched. Three signals contributed both roles. Of 49 stars, 35 emitted 108 rows and 14 have header-only CSVs. The four Kepler hosts retained 29.4-minute sampling and none qualified.

**Do not treat a noise row's inherited label as evidence of a detection.** Eight noise windows (seven confirmed sources, one false positive) passed coverage but lacked a usable depth error. The frozen rule assigns zero expected SNR in that case. Their exported `n_ground_nights` is 0 and MES is missing. They remain in the index and outputs. Use `role` and `usable_nights` to distinguish these from measured events. Group rows by physical source star when splitting folds.

## Comparison with EPW

[comparison.csv](comparison.csv) covers all 35 comparison planets. The primary pilot drew nights independently of the label. For a second, **diagnostic-only** comparison, each planet reused the observing conditions of its own real qualifying nights on distinct space transits, with independent noise. These diagnostics add no training rows. The frozen rules yielded 10 qualifying planets in the random draw and 26 in the paired diagnostic. No qualifying row was imputed for the remainder.

Medians are computed within each matched subset. The absolute differences are medians of planet-by-planet differences. Depth is fractional flux loss. The shape metric has particularly sparse support.

| Metric | Real, 10 | Pilot, 10 | Real, 26 | Diagnostic, 26 | Median absolute difference, diagnostic |
|---|---:|---:|---:|---:|---:|
| Missing Fang features of 42 | 16 | 16.5 | 16 | 16 | 0 |
| Depth | 0.01924 | 0.02260 | 0.01510 | 0.01375 | 0.00332 |
| MES | 37.36 | 18.56 | 23.93 | 19.01 | 9.98 |
| Global SNR | 23.29 | 19.85 | 21.57 | 21.38 | 6.34 |
| Duration (hours) | 2.014 | 1.980 | 2.382 | 2.484 | 0.064 |
| Usable nights | 3.5 | 2 | 2.5 | 2 | 0 |
| vshape_metric, available values | 0.075 | 0.000 | 0.075 | 0.238 | 0.225 |

For shape, the first two columns have 5 and 1 finite values, respectively. The diagnostic has 13 real and 12 simulated values with only 10 finite pairs. On those 10 pairs the medians were 0.113 and 0.238. Shape agreement is uncertain. The deficit in stitched nights is one plausible contributor to the lower random-draw MES.

[Missing fractions by feature](missing_fraction.csv) use the RC schema from `20261223T012708Z-a4e58491`. All three sets share 14 always-empty features. These are ACF at 6/12/24 hours, secondary depth, its SNR, log and capped SNR, maximum secondary SNR at any phase, secondary phase and depth ratio, ingress/egress asymmetry, even/odd depth significance, centroid shift and crowding. The other varying masks were local noise, ACF at 1 and 3 hours, shape and odd/even depth ratio. Exact masks matched 3/10 random pairs and 17/26 diagnostic pairs.

### Night noise

These are finite measurements from the frozen night-quality function. Scatter is median fractional out-of-transit MAD scaled by 1.4826. Beta is the mean red-noise factor from the quarter-duration binning test. Median beta was 1 in both populations.

| Population | Finite nights | Scatter | Mean beta |
|---|---:|---:|---:|
| Real EPW smoke sample | 674 | 0.01461 | 1.145 |
| All pilot windows | 205 | 0.01389 | 1.108 |
| Real EPW, 35 planets | 558 | 0.01536 | 1.122 |
| Random draw, 35 planets | 96 | 0.01370 | 1.128 |
| Real qualifying | 148 | 0.00590 | 1.093 |
| Simulated qualifying | 22 | 0.00591 | 1.068 |

The brief's approximate 1.36 factor exceeds the mean measured in the allowed sample. The pilot used empirical correlations and beta, without forcing a 1.36 outcome. Slow cadence, short baselines and the beta floor reduce sensitivity to correlated noise. The comparison does not establish equivalence of noise tails.

## Method and scope

- Base Shaula `635712c5`. All three holdout sets and their physical aliases were excluded, including overlaps retained for training under PR 52. Unresolved IDs were excluded. No frozen Gate 5 data was used. Public EPW catalogue metadata was filtered to Fang's allowed smoke targets before constructing ephemerides. Only smoke AAVSO files with matching SHA-256 were used.
- 31 TESS and 4 Kepler comparison hosts matched by period within 1% on labelled normal passes. The four Kepler cases use their KIC filenames to preserve training groups. Kepler time and epoch both shift by −2167 days to BTJD. The 32 TESS controls include 14 distinct `toi:fp` hosts (2 EB and 5 NEB annotations) and 18 unmatched signals on already selected stars. Both control groups use positive source depths. This small, host-reusing sample is not prevalence-weighted.
- [sources.csv](sources.csv) preserves the ephemerides and expected depths. TOI/KOI reference depths were available for 49 sources. The remaining 18 use the measured depth. Source row numbers and output row numbers are zero-based. All sectors or quarters use the default product. Three-minute cells average finer samples. Coarse products retain their sampling. No gaps were filled.
- The draw samples the positive qualifying-night counts of 35 EPW targets with replacement. It draws windows with replacement from 644 usable nights among 748 smoke nights on 125 allowed targets. Windows must straddle mid-transit, have at least five out-of-transit samples, finite beta and fractional scatter between 0 and 1. Each chosen epoch must have a real point inside transit. Partial windows and gaps go through the unchanged coverage rule.
- Donor out-of-transit points set the zero point and quadratic baseline in scaled time, with a constant fallback for inadequate flanks or unstable fits. Each window receives white noise and an exponentially correlated component with 15-minute timescale. The red variance fraction uses the larger estimate from adjacent residual correlation and beta over ten three-minute samples, clipped to 0–80%. Space noise remains present. The synthetic airmass regressor is one plus squared scaled time. No donor transit flux is injected.
- Seed 20261223 is hashed with star, source file, row and simulation mode. The same cached light curves produced byte-identical per-star files and comparison table on repeat. The pipeline calls `night_quality` and `extract_at_ephemeris` without changing either. [index.csv](index.csv) maps outputs to sources, donor nights, epochs, injected scatter and cadence. [nights.csv](nights.csv) includes rejected windows, noise components and quality diagnostics. An empty filename means neither role.

## Full-run estimate only

The guarded TESS inventory has 1,552 star IDs and 4,096 labelled normal rows. [Measured costs](costs.csv) for 45 pilot TESS hosts total 222 FITS files, 395 MB including 64 MB cached, and 3,653 worker-seconds. All 49 downloads took 403 seconds wall time. Cached simulation and diagnostics took about 4 seconds with 13 processes.

Scaling by TESS host gives **13.6 GB** of FITS, about **0.95 GB** of compressed intermediate arrays and **2.7 hours** at perfect 13-way utilization. Scaling the actual mixed-pilot wall time by host count gives **3.5 hours**. Budget roughly **3–5 hours** before major retries. Sector counts, cache hits, service load and the comparison-host bias dominate uncertainty. Yield should not be extrapolated from this sample. The two qualifying false positives and the shape discrepancy warrant review before scaling.

## Reproduce the pilot

With the same Fang smoke directory and RC schema in the adjacent Fang checkout, use a separate local cache outside version control. The command is limited to the pilot cohort.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run python -m shaula.scripts.ground_pilot \
  ../fang/reports/epw-smoke /private/tmp/groundcache23 --workers 13
```
