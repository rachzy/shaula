# Features and per-star catalogues in Parquet

The feature CSVs the pipeline writes (`data/extracted/`, one file per star and
run, plus batch subfolders such as `tess-train-20261110/`) are not in git.
`data/store/` holds the same data as Parquet, and git tracks it like any other file. `shaula-data unpack` turns it
back into the CSV folders, and `shaula-data pack` turns the folders back into
Parquet.

## What is in `data/store`

| Path | Contents |
|---|---|
| `features/<batch>.parquet` | One row per candidate from every feature CSV of that batch. The first columns are `batch` (the subfolder name, or `kepler` for the CSVs directly under `data/extracted`), `star` (`KIC10002261`, `TIC100504381`), `inverted`, `run_date` (`YYYYMMDD` from the file name), `source_file` (path under `data/extracted`) and `row` (position in that file). Then the union of every feature column: numbers as `float64`, text as strings. Every batch file has the same columns; a column a batch never had is null there. |
| `files/<batch>.parquet` | One row per file under `data/extracted`. It holds what `unpack` needs to write each file back byte-for-byte: `kind` (`features`, `empty` for a no-detection CSV, `raw` for the done lists and relabel logs), each CSV's column order and pandas dtypes, and the raw bytes of anything that is not a plain feature CSV. |
| `references/toi.parquet` | TOI signals from `data/toi/TIC<id>-toi.csv`. |
| `references/neighbours.parquet` | TIC cones from `data/neighbours/{TIC,KIC}<id>-tic.csv`. |

The feature and file tables have one file per batch, so packing after a backfill of one batch changes
only that batch's two files, and git history grows by their size (0.1 to 2.4
MB), not by the whole table. Two people working on different batches never
change the same file.

Read the table with pandas:

```python
import pandas as pd

rows = pd.read_parquet("data/store/features")                      # every batch
train = pd.read_parquet("data/store/features/tess-train-20261110.parquet")
# or: from shaula.data_store import read_features; read_features(batches=[...])
```

## Per-star references

The default commands include both catalogues. Run `uv run shaula-data unpack` after
checkout and before using target lists, labelling or neighbour enrichment. The
scripts use the same CSV paths as before. The shared `archive_planets.csv`,
`archive_host_false_tois.csv`,
`tess_fp_subtypes.csv` and `toi_table_<date>.csv` (for `add_twin_check`) stay in git. Each catalogue has its own sync record beside
its directory, and packing skips unchanged reference tables.

Read either Parquet file directly. Each row contains the host key `star`, the
zero-based CSV `row` and the original fields as text. This preserves exact
decimal spellings, empty fields and large Gaia IDs. Cast numeric columns as needed.

```python
import pandas as pd

toi = pd.read_parquet("data/store/references/toi.parquet")
periods = pd.to_numeric(toi["period_days"])
```

`status` prefixes reference paths with `toi/` or `neighbours/`. If a stored
reference is missing locally, `pack` normally stops. Run `unpack` to restore it.
To remove references deliberately, check `status` first, then run
`uv run shaula-data pack --prune-references`. This drops all missing, previously
synced references. For a newly held-out star, remove its local per-star files
and training outputs before packing. Its synced references are pruned automatically.
The shared `unpack --force` flag resolves conflicts in all three directories in
favour of the store. Back up any local edits you want to keep first.

Reference
files must have consistent headers within each table, at least one data row
and byte-exact CSV round trips. No change to the feature schema is required.

Custom `--store` or `--extracted` paths operate on features alone unless you also
specify the parent of the two reference directories. For example, to restore
all three directories outside the working tree, run

```bash
uv run shaula-data --extracted /tmp/check/extracted --reference-root /tmp/check unpack
```

## Getting the data

```bash
git clone https://github.com/rachzy/shaula && cd shaula
uv sync                       # includes pyarrow
uv run shaula-data unpack     # writes the CSVs to data/extracted
```

After a later `git pull` that changes `data/store`, run `unpack` again. It
writes only what changed.

## Adding or changing data

```bash
git pull
uv run shaula-data unpack     # bring data/extracted up to date first
# ... run extract_multiple_stars into a new or existing batch folder,
#     refresh_features, add_neighbour_depth, add_twin_check, ...
uv run shaula-data status     # what changed since the store
uv run shaula-data pack       # data/extracted -> data/store (checks the round trip)
git add data/store
git commit -m "data: <what was added>"
git push                      # or open a PR, like any code change
```

A new batch is a new folder under `data/extracted`, for example
`data/extracted/tess-new-20261220/`. On `pack` it becomes
`features/tess-new-20261220.parquet` and `files/tess-new-20261220.parquet`.
Deleting a folder removes its files from the store on the next `pack`.

The done lists (`.short_transit_depth_done`, `.sibling_secondaries_done`,
`.eb_phase_curve_done`) are packed with the CSVs and restored byte-for-byte,
so a backfill that was finished stays finished after `pack` and `unpack`, and a
difference-based fix such as `fix_short_transit_depth` is never applied twice.

The scripts that read or write `data/extracted` stop with a hint when that tree
is empty but a store exists: a batch run into it would redo every star.

### Files replaced by a later batch

`tess-short-periods-20261225` holds new runs of files that are still in an older
batch, made after the fix for periods below 0.5 d. The older batches were left
as they are, so both versions are in the store. Use only the new one: drop
every `old_file` listed in
[`superseded.csv`](../data/targets/tess_short_periods_20261225/superseded.csv)
(paths under `data/extracted`) before training or counting, or the star is
counted twice.

```python
old = pd.read_csv("data/targets/tess_short_periods_20261225/superseded.csv")["old_file"]
rows = rows[~rows["source_file"].isin(old)]
```

### Known planets with a stale TOI entry

The labels come from the TOI table, which can hold an old ephemeris or an old
disposition. After extracting a TESS batch and running `add_epoch_check`, check
it against the published ephemerides in the NASA Exoplanet Archive:

```bash
uv run python -m shaula.scripts.add_archive_planets data/extracted/tess-* --fetch --review review.csv
```

A row is confirmed only when the period and the transit time agree with a paper
precise enough to decide, and no paper disagrees. These rows carry
`relabel_reason=archive_planet`, and their `epoch_residual_hours` and
`epoch_check` refer to the archive ephemeris. Conflicts (a controversial planet,
a TOI the TESS team rejects, a mass above 13 Jupiter masses, papers that
disagree), rows that cannot be decided and `CONFIRMED` rows that no paper agrees
with are only listed. `--fetch` downloads the current tables; leave it out to
use the ones in git. Labels decided by hand (below) always win, in any order.

### Labels decided by hand

[`decisions.csv`](../data/targets/duplicate_tic_20261225/decisions.csv) lists
rows whose label comes from a decision, not from the star's own TOI: stars that
the TIC lists under two IDs. `pack` stops when a row contradicts it, for
example after unpacking an older copy or extracting one of these stars again.
Apply the list, then pack:

```bash
uv run python -m shaula.scripts.relabel_duplicate_tics data/extracted/tess-*
```

The one row it removes is kept whole in `dropped/` beside the list.

[`archive_planet_labels_20261229.csv`](../data/targets/archive_planet_labels_20261229.csv)
does the same for eight rows on planets the NASA Exoplanet Archive lists as
confirmed but whose TOI entry is stale; `pack` checks it too. Seven become
`CONFIRMED`, and the disputed TOI-1836.02 becomes `UNKNOWN`. For rows with
`relabel_reason=archive_decision`, `epoch_residual_hours` and `epoch_check`
refer to the archive ephemeris in that list, not to the TOI table's:

```bash
uv run python -m shaula.scripts.relabel_archive_decisions data/extracted/tess-*
```

After re-extracting TESS training rows, reapply the companion mass cut before
packing with `uv run python -m shaula.scripts.relabel_massive_companions`.
The [2026-12-26 review](../data/targets/massive_companions_20261226.csv)
covers 14 companions above 13 Jupiter masses. Only direct, epoch-verified
`CONFIRMED` matches become `FALSE-POSITIVE` with `fp_source=literature:mass`.

TOI-6884.01 (TIC 156514476) is a separate reviewed case. The
[paper](https://arxiv.org/abs/2606.29666) reports a mass of 26.32 Jupiter
masses and corrects the 14.421770-day catalogue period to 4.808264 days.
The 2.885189-day training detection matches the catalogue at `P/5` and
does not match the corrected orbit directly. It becomes `UNKNOWN` with
`relabel_reason=companion_mass_alias` and retains `CONFIRMED` in
`candidate_label_original`.

The command reports every reviewed TIC and TOI pair without a relabelled
row, counting changes from previous runs. It exits with an error if any
reviewed pair still has a `CONFIRMED` row, even when another row for that
pair was successfully relabelled.

### Held-out stars

The TOI and KOI builders exclude held-out aliases before sampling. An explicit
KOI host that conflicts with a holdout fails before any references are written.
On 2026-12-23 Henrique decided to retain 15 existing overlaps in training.
Fang excludes these physical stars from blind and Gate 5 grading. The decision
does not change either sampler. Fang keeps the 22 stars with multiple
feature-bearing IDs grouped by physical star across folds.

Training `pack` checks features, empty and inverted searches, and references.
Only an exact holdout ID, store ID and holdout set in
[`holdout_seen_overlaps.csv`](../data/targets/holdout_seen_overlaps.csv) is
exempt for an existing store star. Other aliases and additional holdout sets
remain blocked. A missing extraction or obsolete relationship triggers a
stale-exception warning. The list was generated from the
[physical-star audit](cross_id_audit.md) and is reviewed separately.
Refreshing the audit never adds exceptions.

The guard expands `data/targets/holdout_stars.csv` through the versioned
`data/stars/cross_ids.csv` offline. When an ID is unresolved, it warns and
still enforces exact matches. Run `uv run python -m shaula.scripts.audit_cross_ids
--refresh` after changing the store or holdouts to rebuild the table and report.
Without `--refresh` the audit uses the existing table without catalogue queries.

A blind set keeps its own store on its own branch (for example
`data/blind/tess-blind-20261215/store` on `blind/tess-blind-20261215`).
Use `--extracted` and `--store` for those isolated stores.

### Two people at once

Writers on different batches change different files, so their commits merge
like any other. When both changed the same batch, git reports a conflict on
that batch's Parquet files, which it cannot merge itself. The CSVs on disk
still hold your work, so:

```bash
git checkout --theirs data/store       # take the other side's store
uv run shaula-data unpack              # adds their changes, keeps yours
uv run shaula-data pack
git add data/store && git commit
```

`pack` and `unpack` record every file's hash in `data/extracted.sync.json` (git
ignores it), so `unpack` is a three-way merge: it takes the store's version of
any file you did not touch, keeps a file that changed only on your side, and
stops on a file changed on both sides (`--force` takes the store's). A tree
with no sync record, such as one copied from elsewhere, treats every differing
file as a conflict.

## Moving an existing checkout over

A checkout whose `data/extracted` was tracked by git loses the tracked files
when it pulls the commit that stopped tracking them, and git refuses the pull
if any of them has local changes. Keep a copy first:

```bash
mv data/extracted data/extracted.local
git pull && uv sync
uv run shaula-data unpack
uv run shaula-data --extracted data/extracted.local status   # what the copy has that the store lacks
```

Anything listed as `new` or `changed` there is local work: copy it into
`data/extracted`, then `pack` and commit.
