# Sealed TESS Gate 4 sample, tranche 2, 2026-12-25

Keep this branch out of main and training. Do not use these labels to select a model, tune a threshold or choose a release candidate. Fang may score once after the seal commit with the frozen model `20261225T091323Z-fb39d784` at its saved threshold. Record predictions and results outside this directory.

## Stars

This continues `tess-blind-20261222`. `ranked_pool.csv`, `excluded_stars.csv`, `toi_snapshot_20261222.csv` and `grade_blind.py` are byte-identical to that set. Nothing was redrawn. `draw.py` takes hosts from rank 23 and FP/FA-only stars from rank 29.

- 150 stars: 64 confirmed-planet hosts (every clean one left, ranks 23 to 99) and 86 FP/FA-only stars (ranks 29 to 114). This uses up the pool's hosts.
- `skipped_stars.csv` lists the 13 stars passed over, all hosts, all in the model's training under a KIC ID.
- KIC, EPIC and TIC names of all 490 stars left in the pool were resolved on 2026-12-25 before the draw. None of the 150 is unresolved, in the model's `training_stars.json` or held out in another set under any ID.
- No star left in the pool had its light curve used to develop, tune or check the period fix of PR 54.
- **TIC31858844 is sealed but not graded** (Henrique, 2026-12-25, before any result existed). It lies 5.3 arcsec from TIC31858843, a training star. They are separate Gaia sources but share a TESS pixel (21 arcsec), so their light curves probably mix and the signal may not be unseen. The rule in Fang's `docs/tess-readiness-gate.md`: a tranche star within 21 arcsec of a training star is not graded. The star was not replaced. `grade_blind.py` does not know about this, so drop its rows before grading and report them separately.
- That is the only star affected. All 150 stars were compared by position with all 2,578 training stars, Kepler ones included. The next nearest pair is 127 arcsec apart.

The stars were reserved in `data/targets/holdout_stars.csv` (branch `guard/tess-blind-20261225`) and the list was committed here before extraction.

## Extraction and audit

The pipeline is commit bd91340a (PR 54). All other settings are those of tranche 1: all sectors, default TESS product, normal pass only, candidate labels on, rejected peaks excluded, then the FP subtype table and neighbour features with a separate neighbour cache. Empty files are completed searches.

One change since tranche 1's commit 9cb5f27a can alter a row: the TESS-only step to a period between 0.2 and 0.5 d (`step_below_period_floor`). The other code changes are FITS file input, the held-out guard and moving the light-curve cleaning into its own function with the same operations. Six training stars gave identical rows on both commits. The dependency lock, FP subtype table and archive table are unchanged.

`archive_hosts.csv` holds the rows for these hosts from the repository's `data/toi/archive_planets.csv`. The same table reproduces tranche 1's rows exactly. `archive_check.py` differs from tranche 1 only in the expected number of stars. `archive_planet_check` does not change labels or the fixed grade. Exclude all label and audit fields from model inputs.

## Verification and scoring

From the repository root, verify the SHA-256 hashes before unpacking. The manifest covers all versioned files in this directory except itself.

```sh
D=data/blind/tess-blind-20261225
(cd "$D" && python -c 'import hashlib,json,pathlib; m=json.load(open("MANIFEST.json")); assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==v for p,v in m["sha256"].items())')
uv run shaula-data --store "$D/store" --extracted "$D/extracted" unpack
```

After the single frozen prediction run, invoke `uv run python "$D/grade_blind.py" predictions.csv OUT_DIR`.
