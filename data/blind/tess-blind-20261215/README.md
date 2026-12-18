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
| `run_blind.py`, `run.status` | The extraction runner and its log. |
| `targets_blind_pc*.csv` | Sub-lists for the run on Henrique's PC; `_remaining` is what that run had left. |
| `store/features/tess-blind-20261215.parquet`, `store/files/tess-blind-20261215.parquet` | The extracted feature CSVs, packed like `data/store` (`docs/data.md`). |

The store sits here, not in `data/store`, so `pd.read_parquet("data/store/features")` and
`shaula-data unpack` with the defaults can never pick it up.

## What the store holds

379 per-star CSVs (365 with candidate rows, 14 with no detection; 907 rows) from the
extraction before Fang's fp_subtype and neighbour passes. They are the files saved during
the run (`extracted-sofar` and the PC's 35 stars). The run itself finished all 450 stars
in a cloud container and Fang scored 433 of them; the other stars' CSVs were not saved
from that container.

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
