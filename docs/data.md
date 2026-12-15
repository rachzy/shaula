# Extracted feature data: Parquet + DVC on Cloudflare R2

The feature CSVs the pipeline writes (`data/extracted/`, one file per star and
run, plus batch subfolders such as `tess-train-20261110/`) are no longer in git.
They are packed into Parquet under `data/store/`, which DVC tracks and stores in
a Cloudflare R2 bucket. Git only holds `data/store.dvc`, a pointer with the
store's hash, so every commit still names the exact data it goes with.

## What is in `data/store`

| File | Contents |
|---|---|
| `features.parquet` | One row per candidate from every feature CSV. The first columns are `batch` (the subfolder name, or `kepler` for the CSVs directly under `data/extracted`), `star` (`KIC10002261`, `TIC100504381`), `inverted`, `run_date` (`YYYYMMDD` from the file name), `source_file` (path under `data/extracted`) and `row` (position in that file). Then the union of every feature column: numbers as `float64`, text as strings. A column missing from an older batch is null there. |
| `files.parquet` | One row per file under `data/extracted`, which is what `unpack` needs to write each one back byte-for-byte: `kind` (`features`, `empty` for a no-detection CSV, `raw` for the done lists and relabel logs), each CSV's column order and pandas dtypes, and the raw bytes of anything that is not a plain feature CSV. |

Read it with pandas:

```python
import pandas as pd

rows = pd.read_parquet("data/store/features.parquet")
tess_train = pd.read_parquet(
    "data/store/features.parquet", filters=[("batch", "==", "tess-train-20261110")]
)
# or: from shaula.data_store import read_features; read_features(batches=[...])
```

## Install

```bash
uv sync --extra data          # pyarrow, dvc[s3] and the shaula-data command
```

## Onboarding a new person

1. Henrique creates a bucket-scoped **Account API token** for them in Cloudflare
   (R2, Manage API tokens): **Object Read** for a reader, **Object Read & Write**
   for a writer, applied to the `shaula-data` bucket only. One token per person,
   so one can be revoked without touching the others.
2. They clone the repo and install: `uv sync --extra data`.
3. They store the token in their clone only. `--local` writes to
   `.dvc/config.local`, which git ignores. Without `--local` the keys would land
   in the committed `.dvc/config`, so never leave it off:

   ```bash
   uv run dvc remote modify --local r2 access_key_id <Access Key ID>
   uv run dvc remote modify --local r2 secret_access_key <Secret Access Key>
   ```

   Setting `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` in the environment
   works too. It's how cloud sessions get theirs.
4. `uv run dvc pull` fetches `data/store`. Run `uv run shaula-data unpack` too
   for the CSV folders.

Keys never go in chat, in an issue, or in any committed file.

## Readers (read-only)

Readers get an R2 token with **Object Read** only, so they can pull but never
push. Give DVC the token through environment variables, or once per clone in
`.dvc/config.local`, which git ignores:

```bash
export AWS_ACCESS_KEY_ID=...        # read-only token
export AWS_SECRET_ACCESS_KEY=...
# or: dvc remote modify --local r2 access_key_id ...
#     dvc remote modify --local r2 secret_access_key ...

git pull
dvc pull                      # fetches data/store for this commit
```

Readers who want the CSV folders too run `shaula-data unpack`.

## Writers (Henrique, cloud sessions)

Writers use the **Object Read & Write** token, in the same environment
variables. In a cloud session they are set in the environment's settings.

```bash
git pull && dvc pull
shaula-data unpack            # data/store -> data/extracted
# ... run extract_multiple_stars, refresh_features, add_neighbour_depth, ...
shaula-data status            # what changed since the store
shaula-data pack              # data/extracted -> data/store (checks the round trip)
dvc add data/store
dvc push                      # uploads to R2
git add data/store.dvc && git commit -m "data: ..."
```

The done lists (`.short_transit_depth_done`, `.sibling_secondaries_done`,
`.eb_phase_curve_done`) are packed with the CSVs and restored byte-for-byte,
so a backfill that was finished stays finished after `pack`/`unpack`, and a
difference-based fix such as `fix_short_transit_depth` is never applied twice.

The scripts that read or write `data/extracted` stop with a hint when that tree
is empty but a store exists: a batch run into it would redo every star.

### Two writers at once

`pack` and `unpack` record every file's hash in `data/extracted.sync.json` (git
ignores it), so `unpack` is a three-way merge. If the PC and a cloud session
each work on their own batch, the second one to finish does:

```bash
git pull                      # store.dvc conflict: take the other side's (git checkout --theirs data/store.dvc)
dvc pull
shaula-data unpack            # adds their files, keeps yours
shaula-data pack && dvc add data/store && dvc push
git add data/store.dvc && git commit
```

`unpack` takes the store's version of any file you did not touch, keeps a file
that changed only on your side, and stops on a file changed on both sides
(`--force` takes the store's). A tree with no sync record, such as one copied
from elsewhere, treats every differing file as a conflict.

## R2 setup (one-time)

1. Create the bucket in Cloudflare R2.
2. Create two R2 API tokens scoped to that bucket: **Object Read & Write** for
   writers, **Object Read** for readers.
3. Set the bucket and account in `.dvc/config` (the `r2` remote):
   `url = s3://<bucket>/shaula` and
   `endpointurl = https://<account_id>.r2.cloudflarestorage.com`. Neither is a
   secret. Keys never go in `.dvc/config`.
4. The first writer runs `dvc push`.

## Moving an existing checkout over

A checkout whose `data/extracted` was tracked by git loses the tracked files
when it pulls the commit that stopped tracking them, and git refuses the pull
if any of them has local changes. Keep a copy first:

```bash
mv data/extracted data/extracted.local
git pull && uv sync --extra data && dvc pull
shaula-data unpack
shaula-data --extracted data/extracted.local status   # what the copy has that the store lacks
```

Anything listed as `new` or `changed` there is local work: copy it into
`data/extracted`, then `pack` and push.
