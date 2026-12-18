# TESS blind set 2026-12-15: never train on these stars

A sealed hold-out of 450 TESS stars (200 confirmed-planet hosts, 250 stars with only
false-positive TOIs, seed 20261215) used once, on 2026-12-16, to grade Fang's TESS
readiness gate 4 (precision on stars it has never seen). **No Shaula training batch and no
Fang training run may contain any of these stars.** This folder lives only on the
`blind/tess-blind-20261215` branch and must never be merged into `main`.

## Contents

| Path | What it is |
|---|---|
| `targets_blind.csv` | The 450 sealed targets (`TIC <tid>`, group, TOI names, reference file). |
| `toi/TIC<tid>-toi.csv` | TOI reference tables used to label each star's rows. |
| `toi_snapshot_20261215.csv` | The whole TOI table on 2026-12-15, for the monthly prospective diff. |
| `excluded_stars.csv` | 7 stars dropped before scoring: their TOI has no period, so nothing can match it. |
| `grade_blind.py` | The pre-registered grading rule (drops `excluded_stars.csv`). |
| `MANIFEST.json` | SHA-256 of every sealed file above, written when the set was sealed. |
| `make_blind_set.py`, `survey.py` | How the set was drawn. |
| `run_blind.py`, `run.status` | The extraction runner and its log (the PC part; the run was finished in the cloud). |
| `targets_blind_pc*.csv` | Sub-lists for the run on Henrique's PC; `_remaining` is what that run had left. |
| `store/features/tess-blind-20261215.parquet`, `store/files/tess-blind-20261215.parquet` | The extracted feature CSVs, packed like `data/store` (`docs/data.md`). |

The store sits here, not in `data/store`, so `pd.read_parquet("data/store/features")` and
`shaula-data unpack` with the defaults can never pick it up.

## What the store holds

The 450 per-star CSVs Fang scored on 2026-12-16 (433 with candidate rows, 17 with no
detection; 1,113 rows), after Fang's fp_subtype and neighbour passes. Grading drops the 7
stars in `excluded_stars.csv`, so 443 stars were graded. Source: the run's final folder,
`tess-blind-20261215-extracted-final.tgz` (sha256 `aa744b81...e948550`). Scoring outputs
are in Fang's reports (`blind-20261215/RESULT.md`): precision 0.958 on 142 flags after the
archive correction, recall 0.673.

## Reading it

```bash
uv run shaula-data --extracted data/blind/tess-blind-20261215/extracted \
    --store data/blind/tess-blind-20261215/store unpack
# CSVs in data/blind/tess-blind-20261215/extracted/tess-blind-20261215/ (git-ignored)
```

or without unpacking:

```python
pd.read_parquet("data/blind/tess-blind-20261215/store/features")
```

After adding CSVs to that folder, `pack` with the same two flags and commit `store/`.
`pack` checks that every file round-trips byte for byte.
