# Simulated ground rows, full TESS run · 23 December 2026

**1,286 stars, 24,159 rows.** 318 distinct signals have a qualifying row: 185 `CONFIRMED` (409 rows) and
133 `FALSE-POSITIVE` (293 rows). Noise rows dominate (23,457). The method is the
[pilot](../ground_pilot_20261223/README.md)'s, with three approved changes: fine-cadence TESS only, five draws per
signal, and no unusable rows in the row files. No Fang model was fitted or scored.

## Files

- `store/`: the row files, one per star (`TIC<id>_ground_20261223.csv`), packed as batch `ground-tess-20261223`.
  `pack` refuses to put ground files in `data/store`. Restore them with
  `uv run shaula-data --extracted <dir> --store experiments/ground_full_20261223/store unpack`.
- `index.csv`: one line per result, written or not. `file` is relative to `<dir>`; `output_row` is the zero-based
  row in that file. Both are blank for rows not written, and `drop_reason` says why. `draw` is 1 to 5.
  `role` is `qualifying`, `noise` or `neither` (no night in that draw had either role).
- `nights.parquet`: every simulated window, including rejected ones.
- `sources.csv`, `products.csv`: source signals and the exact MAST light curves.

## Cohort

1,552 admissible TESS stars with 4,096 labelled normal-pass rows became 1,542 stars with 4,073 rows.

| Product | Cadence | `CONFIRMED` | `FALSE-POSITIVE` |
|---|---:|---:|---:|
| SPOC | 120 s | 895 | 2,924 |
| TESS-SPOC | 200 s | 1 | 89 |
| QLP | 200 s | 6 | 158 |
| Total | | 902 | 3,171 |

A star uses one product: SPOC 120 s if any sector has it, else TESS-SPOC 200 s, else QLP 200 s. Each file's
measured cadence was checked on reading.

## Yield

| Source | Signals | Qualifying signals | Qualifying rows | Noise signals | Noise rows |
|---|---:|---:|---:|---:|---:|
| `CONFIRMED` | 902 | 185 | 409 | 691 | 6,662 |
| `FALSE-POSITIVE` | 3,171 | 133 | 293 | 1,600 | 16,795 |
| of which `toi:fp` | 511 | 84 | 186 | 399 | 4,085 |
| of which `unmatched` | 2,618 | 42 | 94 | 1,178 | 12,416 |
| of which `toi:fa` | 42 | 7 | 13 | 23 | 294 |

Signals by number of draws that gave a row:

| Role | Label | 1 | 2 | 3 | 4 | 5 |
|---|---|---:|---:|---:|---:|---:|
| Qualifying | `CONFIRMED` | 68 | 54 | 31 | 20 | 12 |
| Qualifying | `FALSE-POSITIVE` | 58 | 26 | 23 | 16 | 10 |
| Either | `CONFIRMED` | 85 | 100 | 122 | 169 | 242 |
| Either | `FALSE-POSITIVE` | 216 | 144 | 200 | 353 | 713 |

All five draws were simulated for every signal but one, which has no cadence in transit. A draw takes unused
transits and donor nights first. Every window is on a different transit for 499 `CONFIRMED` and 1,101
`FALSE-POSITIVE` signals; the others have too few observed transits, so some repeat with new noise.

Listed but not written: 11,515 `neither`, 545 `no_usable_measurement` (no usable night or no MES), and
7 `sparse_cadence` (flagged cadences left more than 200 s between samples in the window).

## Against the real EPW rows

Medians; the real columns are Fang's 35 training-host planets and their noise nights.

| Qualifying rows | Real | `CONFIRMED` | `FALSE-POSITIVE` |
|---|---:|---:|---:|
| MES | 20.3 | 12.3 | 8.6 |
| MES below 3 | 0% | 5.4% | 25.9% |
| Global SNR | 20.7 | 17.7 | 13.4 |
| Usable nights | 2 | 1 | 1 |
| Depth | 0.0141 | 0.0168 | 0.0147 |
| Duration (hours) | 2.42 | 2.30 | 2.10 |
| `vshape_metric` (finite share) | 0.075 (37%) | 0.150 (20%) | 0.063 (14%) |

24 of the 31 TESS comparison planets have a qualifying row. Paired, real against simulated: MES 25.5 and 14.7,
nights 2.5 and 1.5, depth 0.0170 and 0.0151, duration 2.38 and 2.44 h, `vshape_metric` 0.11 and 0.34.
Qualifying-night scatter is 0.0059 real and 0.0079 simulated; mean beta 1.09 and 1.05. Noise nights are quieter than
the real ones: scatter 0.033 real and 0.014 simulated.

## Cautions

- **Cadence differs by label.** 200 s data is 0.8% of `CONFIRMED` signals and 7.8% of `FALSE-POSITIVE` ones; among
  qualifying rows it is 2.4% (10 of 409) and 24.9% (73 of 293). `cadence_hours` is 0.4904 for both cadences, so no
  column states it, but keeping `cadence_s == 120` in `index.csv` removes the difference: 399 and 220 qualifying rows.
- **Missing radius differs by label.** `planet_radius_rearth` is empty in 4.4% of `CONFIRMED` and 25.6% of
  `FALSE-POSITIVE` qualifying rows, and never in the real ones. The causes are negative depths and stars without a
  catalogue radius. `log_rho_ratio` behaves the same way (5.1% and 32.4%). `ingress_egress_asymmetry` is filled in
  9.8% and 16.7%, never in the real rows.
- `role` says what a night could show, from the expected depth. It does not say the signal was seen: 11 `CONFIRMED`
  and 41 `FALSE-POSITIVE` qualifying rows have a zero or negative depth.
- Noise rows have a symmetric tail (619 above MES 7.1, 555 below -7.1) from the baseline fit extrapolating
  across the transit. 8 of the 113 real noise rows are above 7.1.
- 25 `unmatched` signals have no depth. The frozen rule gives them zero expected SNR, so they can only be noise;
  `expected_depth` is blank on those index lines (368 rows).
- Rows from one star are not independent. Split folds by star.

## Method notes

Sources and donors exclude all three holdout sets and their aliases, including the pairs approved in
`holdout_seen_overlaps.csv`. Donor noise comes from 644 nights of 102 allowed EPW targets. The seed is hashed from
20261223, the star, source file, source row and draw, never the worker. A second full run with reversed star order
and a different worker count gave byte-identical files and index. `night_quality` and `extract_at_ephemeris`
are unchanged.

The first download pass failed on 1,018 stars because the inventory had selected Data Validation time series
(`_dvt.fits`) as light curves; the fetch assertion rejected them. The inventory now keeps only light-curve files and
the assertion is unchanged. None of the 524 stars fetched in the first pass had such a file, and their product lists
are the same in both inventories.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run python -m shaula.scripts.ground_fetch <cache>/curves
uv run python -m shaula.scripts.ground_full <cache> <fang>/reports/epw-smoke
uv run shaula-data --extracted <cache>/extracted --store experiments/ground_full_20261223/store pack
```

The light-curve cache is 10.4 GB and stays out of git. The simulation takes 22 s with 13 workers.
