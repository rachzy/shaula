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

## Getting the data (anyone, no keys)

The bucket is publicly readable, so reading needs no account and no key:

```bash
git clone https://github.com/rachzy/shaula && cd shaula
uv sync                       # includes pyarrow, DVC and the shaula-data command
uv run shaula-data pull       # downloads from R2 and writes the CSVs to data/extracted
```

`pull` runs `dvc pull` from the `public` remote (the bucket's public URL, the
default in `.dvc/config`) for the store this commit points to, then unpacks it.
Run it again after every `git pull` that changes `data/store.dvc`. Your own
unpacked edits are kept, and a file changed on both sides stops the unpack
(`pull --force` takes the store's version).

Readers who only want the table can skip the CSVs: `uv run dvc pull` fetches
`data/store/features.parquet`.

pip users (`pip install "shaula[data]"`) get the same tools, but only a clone
has the `.dvc` folder that `pull` needs.

## Keys (writers only)

Only pushing needs a key, through the `r2` remote (the S3 API). Henrique
creates one bucket-scoped **Object Read & Write** Account API token per writer
(Cloudflare R2, Manage API tokens), so one can be revoked without touching the
others, and sends it through a private channel. The writer stores it once per
clone:

```bash
uv run shaula-data setup      # asks for the key; the secret is hidden
```

`setup` saves it in `.dvc/config.local`, which git ignores, through
`dvc remote modify --local`. It never reaches the committed `.dvc/config`.
Cloud sessions have `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` in their
environment instead and skip `setup`. `shaula-data pull --remote r2` pulls
with the key, if the public URL is ever turned off.

Keys never go in chat, in an issue, or in any committed file.

## Writers (Henrique, cloud sessions)

Writers need a key (above). Pushes must name the `r2` remote, since the
default `public` remote is read-only.

```bash
git pull
uv run shaula-data pull       # dvc pull + unpack into data/extracted
# ... run extract_multiple_stars, refresh_features, add_neighbour_depth, ...
shaula-data status            # what changed since the store
shaula-data pack              # data/extracted -> data/store (checks the round trip)
dvc add data/store
dvc push -r r2                # uploads to R2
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
shaula-data pack && dvc add data/store && dvc push -r r2
git add data/store.dvc && git commit
```

`unpack` takes the store's version of any file you did not touch, keeps a file
that changed only on your side, and stops on a file changed on both sides
(`--force` takes the store's). A tree with no sync record, such as one copied
from elsewhere, treats every differing file as a conflict.

## R2 setup (one-time, done)

1. Bucket `shaula-data` in Cloudflare R2; DVC objects live under `shaula/`.
2. `.dvc/config`, remote `r2`: `url = s3://shaula-data/shaula`,
   `endpointurl = https://<account_id>.r2.cloudflarestorage.com`. Neither is a
   secret. Keys never go in `.dvc/config`.
3. Public read access on the bucket (a custom domain, or the `r2.dev` URL,
   which Cloudflare rate-limits). Remote `public`, the default:
   `url = https://<public host>/shaula`. Anyone can read every object in the
   bucket, so keep only public data there.
4. One Object Read & Write token per writer. The first writer runs
   `dvc push -r r2`.

## Moving an existing checkout over

A checkout whose `data/extracted` was tracked by git loses the tracked files
when it pulls the commit that stopped tracking them, and git refuses the pull
if any of them has local changes. Keep a copy first:

```bash
mv data/extracted data/extracted.local
git pull && uv sync
uv run shaula-data pull
shaula-data --extracted data/extracted.local status   # what the copy has that the store lacks
```

Anything listed as `new` or `changed` there is local work: copy it into
`data/extracted`, then `pack` and push.
