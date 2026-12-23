# Sealed TESS Gate 4 sample, 2026-12-22

Keep this branch out of main and training. Do not use these labels to select a model, tune a threshold or choose a release candidate. Fang may score once after the seal commit with the frozen recipe-v6 candidate and threshold. Record predictions and results outside this directory.

## Draw

The source is the NASA Exoplanet Archive TAP query `select * from toi` on 2026-12-22. Keep `toi_snapshot_20261222.csv` for prospective comparisons. It supplies all TOI references. The base is Shaula main at 9cb5f27a. The extraction code is identical to PR 49 at 9f3c1075.

The exclusion ledger in `excluded_stars.csv` records one reason per TIC, first match wins. It covers main features, including a file manifest check for zero detections, packed and local per-star TOI references, previous TESS and EPW holdouts, PR 49 targets and selection, the cloud extraction at 7dfb5fc3, and the older training selection and folds at 1ac4fc9b. The local references already covered the PR 49 TICs. Exclude the entire star if any TOI lacks a positive period. No exclusions based on extraction results.

The frozen draw in `draw.py` starts from ascending TIC IDs. A single NumPy default_rng seeded with 20261222 permutes the host stratum first, then the FP/FA-only stratum. Hosts have a CP or KP. Every TOI of a negative host must be FP or FA. Ranks in `ranked_pool.csv` start at one within each stratum. The first tranche takes ranks 1–22 and 1–28 respectively. Keep all selected stars including zero detections. Future tranches must continue at 23 and 29 in this same file without reshuffling or substituting targets. Guard subsequent tranches before extraction and cross-check against the training cohort of the model being evaluated.

## Extraction and audit

`targets_blind.csv` points to the 50 per-star tables under `toi/`. The normal pass uses all sectors with the default TESS product, candidate labels enabled and rejected peaks excluded. The runner applies the repository FP subtype table and neighbour features. Missing subtype annotations stay blank. The run uses a separate neighbour cache. The packed data and its file manifest are under `store/`. Empty files represent completed searches.

`archive_hosts.csv` contains the rows for host TICs from the 2026-12-22 pscomppars query in shaula/scripts/add_archive_planets.py. For unmatched host detections, `archive_check.py` runs that matcher on a temporary copy. It requires a direct period match within 1% and a passing epoch check. The withheld `archive_planet_check` column records match plus planet name, no_match, no_archive_entry or not_applicable. It does not change TOI labels or the fixed grade. Exclude all label and audit fields from model inputs.

## Verification and scoring

From the repository root, verify the SHA-256 hashes before unpacking. The manifest covers all versioned files in this directory except itself. The extracted CSVs were restored to a separate directory and compared byte for byte before sealing.

```sh
D=data/blind/tess-blind-20261222
(cd "$D" && python -c 'import hashlib,json,pathlib; m=json.load(open("MANIFEST.json")); assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==v for p,v in m["sha256"].items())')
uv run shaula-data --store "$D/store" --extracted "$D/extracted" unpack
```

Use only the blind store for this evaluation. After the single frozen prediction run, invoke `uv run python "$D/grade_blind.py" predictions.csv OUT_DIR`. The grader is byte-identical to tess-blind-20261215 at ce9781a0. The primary rule requires at least 50 labelled flags and precision of at least 0.95. Fifty stars do not guarantee 50 flags.
