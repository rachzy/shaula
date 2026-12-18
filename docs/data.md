# Extracted feature data: Parquet in git

The feature CSVs the pipeline writes (`data/extracted/`, one file per star and
run, plus batch subfolders such as `tess-train-20261110/`) are not in git.
`data/store/` holds the same data as Parquet, about 4.8 MB against 21 MB of
CSVs, and git tracks it like any other file. `shaula-data unpack` turns it
back into the CSV folders, and `shaula-data pack` turns the folders back into
Parquet.

## What is in `data/store`

| Path | Contents |
|---|---|
| `features/<batch>.parquet` | One row per candidate from every feature CSV of that batch. The first columns are `batch` (the subfolder name, or `kepler` for the CSVs directly under `data/extracted`), `star` (`KIC10002261`, `TIC100504381`), `inverted`, `run_date` (`YYYYMMDD` from the file name), `source_file` (path under `data/extracted`) and `row` (position in that file). Then the union of every feature column: numbers as `float64`, text as strings. Every batch file has the same columns; a column a batch never had is null there. |
| `files/<batch>.parquet` | One row per file under `data/extracted`. It holds what `unpack` needs to write each file back byte-for-byte: `kind` (`features`, `empty` for a no-detection CSV, `raw` for the done lists and relabel logs), each CSV's column order and pandas dtypes, and the raw bytes of anything that is not a plain feature CSV. |

There is one file per batch, so packing after a backfill of one batch changes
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
#     refresh_features, add_neighbour_depth, ...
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

### Held-out stars

`pack` refuses, and changes nothing, when `data/extracted` holds a feature CSV
of a star listed in `data/targets/holdout_stars.csv`: those stars belong to a
sealed blind test set and must never be in training data. Move their CSVs out
and pack again. A blind set keeps its own store on its own branch (for example
`data/blind/tess-blind-20261215/store` on `blind/tess-blind-20261215`), packed
with `--extracted` and `--store`; the check only applies to `data/store`.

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
