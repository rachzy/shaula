# How exact each period and dip time is

`ExtractionResult.timing` holds one `CandidateTiming` per candidate row, in the
same order. `shaula/timing.py` computes it after the rows are finished. The rows
keep `period_days` and `t0` exactly as before, because every feature was
measured with them.

## Fields

| Field | Unit | Meaning |
|---|---|---|
| `period_days` | days | Refitted period. Not the row's `period_days`. |
| `period_err_days` | days | Its 1-sigma error. |
| `epoch` | days, in `time_system` | Middle of one dip near the middle of the data. Not the row's `t0`. |
| `epoch_err_days` | days | Its 1-sigma error. |
| `period_epoch_cov_days2` | days^2 | How the two errors are linked. Small by the choice of `epoch`. |
| `n_dips` | count | Dips with data that were used. 0 means no fit; the numbers are then NaN. |
| `data_start`, `data_end` | days, in `time_system` | First and last point of the light curve. |
| `alias_probability` | 0 to 1 | Chance that the orbits were miscounted across a gap, so another period is the true one. Not part of `period_err_days`. Does not cover multiples of the period (2P, P/2). |
| `dip_scatter_days` | days | Extra scatter of single dips off a steady clock. 0 when a steady clock fits. |
| `time_system` | text | `BTJD` (TESS) or `BKJD` (Kepler, K2). |
| `bjd_offset` | days | Add it to `epoch`, `data_start` or `data_end` for BJD (TDB): 2457000 or 2454833. |

The dip `n` orbits from `epoch` is at `epoch + n * period_days`, with 1-sigma
error `error_at(n)`:

    sqrt(epoch_err_days^2 + 2 n period_epoch_cov_days2
         + n^2 period_err_days^2 + dip_scatter_days^2)

Use the fitted period and epoch together with these errors. The row's
`period_days` with the same errors is too confident: in simulations of strong
one-sector signals it was within 1 sigma 47% of the time, the fit 70%.

### For Lesath

| Lesath's `Candidate` | From Shaula |
|---|---|
| `period_days` | `timing.period_days` |
| `t0` (BJD) | `timing.epoch + timing.bjd_offset` |
| `period_error` | `timing.period_err_days` |
| `t0_error` | `hypot(timing.epoch_err_days, timing.dip_scatter_days)` |

Pass `None` for both errors when `n_dips` is 0, and treat a clearly non-zero
`alias_probability` (say above 0.05) as unknown timing too. Duration and depth
still come from the row.

## Method

See the docstring of `shaula/timing.py`. In short: a dip shape with a straight
local baseline is slid along the light curve, and each trial period and dip time
is scored on every predicted dip that has data. Every period the best-covered
stretch of data allows is tried, which corrects a wrong count of orbits across a
gap (TOI-545, TOI-624). Noise comes from the light curve away from the dips.
Two constants set on simulated dips widen the errors: 1.2 for all, and
`sqrt(1 + 20 sqrt(dips) / SNR^2)` for faint signals.

## Validation (2026-12-26)

**Simulated dips** in real TESS light curves of training stars, found by
Shaula's own single-candidate search, then fitted. Weak means MES up to 15. The
last column is the dip time carried back to a random date in 2014-2020.

A first test of 610 cases missed the target for weak signals over many sectors
(58% and 86%), so the errors for faint signals were widened. This is a fresh set
of 323 cases, made after that change and scored once:

| Signals | Cases | Period within 1 / 2 sigma | Dip time within 1 / 2 sigma | Median period error, row -> fit |
|---|---|---|---|---|
| Strong, many sectors | 51 | 71% / 94% | 73% / 98% | 2.2 -> 1.2 ppm |
| Strong, one sector | 135 | 69% / 90% | 69% / 90% | 85 -> 46 ppm |
| Weak, many sectors | 48 | 81% / 98% | 81% / 98% | 6.8 -> 4.9 ppm |
| Weak, one sector | 89 | 79% / 93% | 79% / 93% | 187 -> 199 ppm |

The target was 60-76% within 1 sigma and at least 90% within 2. Both weak groups
are above the 1-sigma band: their errors are somewhat too large, the safe side.
With the 610 earlier cases refitted by the final method, the four groups give
70-73% and 92-98%, but those cases helped set the constants.
5 of the 323 are off by more than 3 sigma, all one-sector signals. Kepler and K2
light curves get the same fit but were not part of this test.

**Published TOI periods** known to better than 3 ppm (183 training rows whose
light curves were on disk; blind stars excluded under every ID): the median
difference falls from 2.4 to 1.7 ppm, within 5 ppm rises from 72% to 78% and
within 20 ppm from 89% to 92%. The fit agrees within 1 sigma for 54% and 2 sigma
for 83%, using both errors. Published errors are often too small for bright
hot Jupiters, so this proves little. For the 12 weak rows the median goes from
12.6 to 15.3 ppm, with 7 of 12 closer: no clear gain for weak signals.

**Rows unchanged:** every candidate row was byte-identical between `origin/main`
and this code on five TESS and four Kepler stars.

**Time:** median 3.9 s per star, 25 s at the 90th percentile and 142 s at most,
with several jobs running at once. Extraction takes minutes.

## Why some periods were far off

Of the training rows with a published period good to 3 ppm and a light curve on
disk, 21 of 183 were more than 20 ppm off:

- **Unused sectors (the main cause).** When a star has any 2-minute TESS data,
  Shaula uses only those sectors and leaves out its full-frame-image sectors.
  All 10 rows with one sector were far off, against 6% of the rest. The archive
  had sectors Shaula did not use for all 16 far-off stars it answered for
  (5 lookups timed out).
- **Orbits miscounted across a long gap:** TOI-545 (2,593 -> 1.4 ppm) and
  TOI-624 (1,498 -> 0.9 ppm). The old refinement only looked 0.1% either side.
- **Real timing variations:** TOI-1130 c, 58 ppm. The errors do not cover this:
  a slow drift longer than the data cannot be seen in it.
- **A different signal:** TOI-2664 (MES 5.3, 9,514 ppm).
- **Unexplained:** TOI-6355, 976 ppm. The light curve rejects the TOI period.

## What the gRPC message would need

In `shaula.proto`, a `CandidateTiming` message with the fields above (doubles,
`int32 n_dips`, `string time_system`) and `repeated CandidateTiming timing = 6;`
in `FeatureSet`, in the order of `features`. NaN must be mapped as for features,
or the message left empty when `n_dips` is 0.
