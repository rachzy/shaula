# Physical-star audit

Run `python -m shaula.scripts.audit_cross_ids` for an offline audit or add `--refresh` to query MAST and the NASA Exoplanet Archive first.

The store contains 2626 identifiers including empty and inverted searches. The holdout list contains 804 entries. Of 3430 distinct input IDs, 3 are unresolved.

## Training and holdout overlap

15 distinct physical stars across all holdout sets.

### epw-gate5-20261218 (2 physical stars)

| Holdout | Store | Batches |
|---|---|---|
| TIC158324245 | KIC9941662 | kepler |
| TIC271354351 | KIC9595827 | kepler |

### tess-blind-20261215 (10 physical stars)

| Holdout | Store | Batches |
|---|---|---|
| TIC138364831 | KIC3351888 | kepler |
| TIC158490401 | KIC10002261 | kepler |
| TIC158555987 | KIC7515679 | kepler |
| TIC164786087 | KIC8544996 | kepler |
| TIC239277658 | KIC9305831 | kepler |
| TIC268604331 | KIC7778437 | kepler |
| TIC271042217 | KIC9410930 | kepler |
| TIC27774415 | KIC11359879 | kepler |
| TIC27846348 | KIC11773022 | kepler |
| TIC299220166 | KIC11502867 | kepler |

### tess-blind-20261222 (3 physical stars)

| Holdout | Store | Batches |
|---|---|---|
| TIC123233041 | KIC6922244 | kepler |
| TIC158561566 | KIC10264660 | kepler |
| TIC424865156 | KIC10666592 | kepler |

### tess-blind-20261225 (0 physical stars)

## Multiple training IDs (25 physical stars)

22 have feature rows under multiple IDs. Empty searches also count toward store coverage but cannot contribute feature rows to different folds.

- TIC376981340 (tess-train-20261110) and TIC610976842 (tess-recall-20261128)
- KIC10019708 (kepler) and TIC271424111 (tess-lowmes-20261215, empty)
- KIC10187017 (kepler) and TIC123357864 (tess-precision-20261213)
- KIC10418224 (kepler) and TIC272840455 (tess-precision-20261213)
- KIC10904857 (kepler) and TIC48217457 (tess-recall-20261128-ffi)
- KIC11017901 (kepler, empty) and TIC48506505 (tess-lowmes-20261215)
- KIC11046458 (kepler) and TIC264508014 (tess-lowmes-20261215)
- KIC11295426 (kepler) and TIC417676622 (tess-gate3-20261218)
- KIC11551692 (kepler) and TIC399954349 (tess-precision-20261213)
- KIC11804465 (kepler) and TIC405717754 (tess-recall-20261128)
- KIC11853905 (kepler) and TIC350814622 (tess-recall-20261128)
- KIC11904151 (kepler) and TIC377780790 (tess-recall-20261128)
- KIC12403119 (kepler) and TIC299089652 (tess-recall-20261128)
- KIC3762468 (kepler) and TIC139104940 (tess-lowmes-20261215)
- KIC4349452 (kepler) and TIC120960812 (tess-recall-20261128)
- KIC5794240 (kepler) and TIC137899948 (tess-precision-20261213)
- KIC6462863 (kepler) and TIC273231214 (tess-precision-20261213, empty)
- KIC7447200 (kepler) and TIC63283780 (tess-precision-20261213)
- KIC7529266 (kepler) and TIC63211674 (tess-recall-20261128)
- KIC7877496 (kepler) and TIC158170594 (tess-precision-20261213)
- KIC8191672 (kepler) and TIC268823307 (tess-train-20261110)
- KIC8219268 (kepler) and TIC352011875 (tess-lowmes-20261215)
- KIC8478994 (kepler) and TIC164652245 (tess-lowmes-20261215)
- KIC8866102 (kepler) and TIC164458714 (tess-precision-20261213)
- KIC9643874 (kepler) and TIC159054620 (tess-lowmes-20261215)

## Unresolved IDs

Store IDs 3, holdout IDs 0.

- KIC9896438 (kepler) — unresolved: ambiguous or absent TIC
- TIC374908020 (tess-diverse600-20261222) — unresolved: ARTIFACT
- TIC68035558 (tess-train-20261110) — unresolved: ARTIFACT

## Interpretation

Group folds by connected components of `data/stars/cross_ids.csv`. Each row joins the input star to its TIC, KIC, EPIC and optional second EPIC. Read IDs as strings. Duplicate TIC entries follow the catalogue duplicate_id only for DUPLICATE records. KIC lookups without a direct TIC link use the existing MAST product-position fallback within two arcseconds. ARTIFACT records are unresolved.

EPIC coverage is limited to the NASA Exoplanet Archive K2 targets table. Match by 2MASS ID or, when absent, a unique K2 target within two arcseconds. Blank fields indicate no known alias. Unresolved stars still match their exact ID and emit a warning. Counts are lower bounds.

## Decision on 2026-12-23

Henrique retained the 15 existing overlaps in training. Fang excludes the corresponding physical stars from blind and Gate 5 grading. Only the exact holdout ID, store ID and set combinations in [the exception list](../data/targets/holdout_seen_overlaps.csv) may pass training pack. Both samplers still exclude every alias. Regenerating this audit never grants new exceptions.

The 22 physical stars with multiple feature-bearing IDs remain unchanged. Fang groups their aliases in the same fold.
