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
| `n_dips` | count | Dips with data that were used. 0 means no fit; the fitted numbers are then NaN (see "When there is no timing"). |
| `data_start`, `data_end` | days, in `time_system` | First and last point of the light curve. |
| `alias_probability` | 0 to 1 | Chance that the orbits were miscounted across a gap, so another period is the true one. Not part of `period_err_days`. Includes P/2, P/3 and 2P only where the data have a gap that hides the difference; it is no general test for multiples. |
| `dip_scatter_days` | days | Extra scatter of single dips off a steady clock. 0 when a steady clock fits. |
| `time_system` | text | `BTJD` or `BKJD`. For downloads: `BTJD` for TESS, `BKJD` for Kepler and K2. For an uploaded file: what the file says, which may differ from its mission's usual one. Empty when the file does not say. |
| `bjd_offset` | days | Add it to `epoch`, `data_start` or `data_end` for BJD (TDB): 2457000 (`BTJD`) or 2454833 (`BKJD`). NaN when `time_system` is empty. |

The dip `n` orbits from `epoch` is at `epoch + n * period_days`, with 1-sigma
error `error_at(n)`:

    sqrt(epoch_err_days^2 + 2 n period_epoch_cov_days2
         + n^2 period_err_days^2 + dip_scatter_days^2)

Use the fitted period and epoch together with these errors. The row's
`period_days` with the same errors is too confident: in simulations of strong
one-sector signals it was within 1 sigma 45% of the time, the fit 72%.

### When there is no timing

`n_dips` is 0 and the fitted numbers are NaN. The candidate rows are unaffected
and the list keeps one entry per row. This happens when:

- the row's ephemeris is unusable, or fewer than two dips have data;
- the fit did not settle on one clear peak, so its errors would mean nothing;
- the light curve would need too much memory or time (more than 5 million grid
  steps, or an estimated 2 minutes for one candidate). The estimate counts
  operations before the work is done, so the answer never depends on how busy
  the computer is;
- anything else goes wrong in the fit of that candidate;
- an uploaded file does not clearly state its time zero. Then `time_system` is
  empty and `bjd_offset`, `data_start` and `data_end` are NaN too.

`extract()` sends a `period_search` progress event before each candidate's fit
("Timing candidate 2 of 5"), so a caller that stops silent jobs sees it working.

An uploaded file's zero is read from the unit of its TIME column
(`BJD - 2457000`) and from `BJDREFI` + `BJDREFF`. Only the two offsets above are
accepted. It counts as unclear when neither is given, when they disagree, when
the times are not barycentric TDB, or when the dates fall outside 2000-2050
(full BJD in a file that claims an offset). Plain `d` with no reference is
unclear, whatever the mission.

On 420 training stars, 194 of 195 confirmed planets among the accepted rows got a
fit. Of all 950 accepted rows 122 did not, nearly all of them false positives.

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

On very clean data a trapezoid is visibly not the real, rounded dip. The errors
are then widened by how much worse the shape fits inside the dips than beside
them. This is measured on each light curve, not a set constant, and it can only
widen: the scatter of single dips is judged before it is applied.

Every separate solution is refined to the top of its peak before they are
compared. Then every other whole number of orbits between two neighbouring dips
is tried, down to a period of 0.5 days, and weighed the same way. Two dips 30
days apart in 12-day windows fit 30, 15, 10 and 7.5 days equally well, so each
of those gets an `alias_probability` of 0.75. For two lone dips 500 days apart
it is above 0.9; the count stops there.

## Validation (2026-12-26)

**Simulated dips** in real TESS light curves of training stars, found by
Shaula's own single-candidate search, then fitted. Weak means MES up to 15. The
last column is the dip time carried back to a random date in 2014-2020.

A first test of 610 cases missed the target for weak signals over many sectors
(58% and 86%), so the errors for faint signals were widened, and a second set of
323 cases then passed. An independent review found that very strong signals
could still get errors far too small. After those fixes the method was frozen
and scored once on this fresh set of 603 cases, which now includes very strong
signals (MES above 150). "Strong" is MES 15 to 150.

| Signals | Cases | Period within 1 / 2 sigma | Dip time within 1 / 2 sigma | Median period error, row -> fit |
|---|---|---|---|---|
| Very strong, many sectors | 55 | 89% / 96% | 91% / 98% | 0.85 -> 0.11 ppm |
| Very strong, one sector | 157 | 85% / 97% | 85% / 97% | 53 -> 9.3 ppm |
| Strong, many sectors | 80 | 86% / 100% | 80% / 99% | 1.4 -> 0.9 ppm |
| Strong, one sector | 189 | 72% / 96% | 71% / 96% | 85 -> 47 ppm |
| Weak, many sectors | 36 | 78% / 97% | 81% / 97% | 8.1 -> 5.3 ppm |
| Weak, one sector | 86 | 77% / 93% | 77% / 92% | 204 -> 211 ppm |

The target was 60-76% within 1 sigma and at least 90% within 2. No group is too
confident. All but "strong, one sector" are above the 1-sigma band: their errors
are too large, the safe side. Two weak one-sector cases got no fit and count as
misses. Eight periods are off by more than 3 sigma, six of them from one sector;
the worst by 6.7.

**Changed since this table was scored.** A second review then led to three more
fixes: the misfit can no longer hide the scatter of single dips, all orbit counts
between neighbouring dips are weighed, and the limits are checked earlier. The
603 cases were scored before those fixes. No new set was made; refitting the
same cases with the final code barely changes them:

| Signals | Cases | Period within 1 / 2 sigma | Dip time within 1 / 2 sigma | Median period error |
|---|---|---|---|---|
| Very strong, many sectors | 55 | 91% / 96% | 91% / 98% | 0.10 ppm |
| Very strong, one sector | 157 | 83% / 97% | 84% / 97% | 9.7 ppm |
| Strong, many sectors | 80 | 89% / 100% | 81% / 98% | 0.9 ppm |
| Strong, one sector | 189 | 72% / 96% | 71% / 96% | 46 ppm |
| Weak, many sectors | 36 | 78% / 97% | 81% / 97% | 5.4 ppm |
| Weak, one sector | 86 | 76% / 93% | 76% / 92% | 211 ppm |

What did change is `alias_probability`: 22 of the 603, each with two to four
dips, are now above 0.05, where none was before.

**For weak one-sector signals the fitted period is no better than the row's: a
tie** (204 and 211 ppm). The fit is still reported, because the errors belong to
it.

**Known limit.** Extremely clean dips (100 sigma per point) in 30-minute data can
still be off by more than the errors say when the period is close to a whole
number of samples: the samples then creep across the dip's edge and a slightly
wrong shape looks like a slightly wrong period. In one such made-up setting the
errors were about 1.7 times too small. With other periods and dip lengths 95%
were within 2 sigma. Kepler and K2 get the same fit but were not part of the
main test; 24 made-up, very clean Kepler-like light curves were all within 1
sigma.

**Published TOI periods** known to better than 3 ppm (183 training rows whose
light curves were on disk; blind stars excluded under every ID): the median
difference falls from 2.4 to 1.7 ppm, within 5 ppm rises from 72% to 79% and
within 20 ppm from 89% to 92%. The fit agrees within 1 sigma for 58% and 2 sigma
for 83%, using both errors, which is below the simulated rates. Published errors
are often too small for bright hot Jupiters, so this neither proves nor rules
out errors that are too small. For the 12 weak rows the median goes from 12.6 to
17.0 ppm, with 7 of 12 closer: a tie at best, not an improvement.

**Blind stars:** none of the stars above is held out under any ID. Repeat with
`python -m shaula.scripts.check_holdout_free RESULTS.csv...`, which prints counts
and never a name.

**Rows unchanged:** every candidate row was byte-identical between `origin/main`
and this code on five TESS and four Kepler stars.

**Time:** median 2 s per star, 16 s at the 90th percentile and 80 s at most, with
several jobs running at once. The largest estimate for one real candidate was
79 s, two thirds of the ceiling. Extraction takes minutes.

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
