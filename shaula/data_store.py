"""Pack ``data/extracted`` into Parquet files and unpack them back.

The per-star feature CSVs under ``data/extracted`` are the pipeline's working
format: the backfill scripts edit them in place and keep their done lists
(``.short_transit_depth_done`` and friends) beside them. Git stopped tracking
that tree; ``data/store`` replaces it and is tracked with DVC instead:

``features.parquet``
    One row per candidate from every feature CSV, with ``batch`` (the
    subfolder, ``kepler`` for the loose files at the top), ``star``,
    ``inverted``, ``run_date``, ``source_file`` and ``row`` in front of the
    union of feature columns. This is the table to read.
``files.parquet``
    One row per file under ``data/extracted`` (feature CSVs, empty
    no-detection CSVs, done lists, relabel logs), with what ``unpack`` needs to
    write it back byte-for-byte: each CSV's column order and pandas dtypes,
    and the raw bytes of anything that is not a feature CSV.

A feature CSV that pandas would not write back identically (an integer column
that a later backfill made float, say) is still in ``features.parquet`` and
also keeps its raw bytes. ``pack`` checks the round trip of every file before
it writes, so ``unpack`` after ``pack`` always restores the tree exactly.

Usage::

    shaula-data pull              # dvc pull + unpack: the CSV folders on disk
    shaula-data setup             # writers, once per clone: store your R2 keys
    shaula-data unpack            # data/store -> data/extracted
    shaula-data status            # what differs between the two
    shaula-data pack              # data/extracted -> data/store
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTED_DIR = REPO_ROOT / "data" / "extracted"
STORE_DIR = REPO_ROOT / "data" / "store"

FEATURES_FILE = "features.parquet"
FILES_FILE = "files.parquet"

# The batch name of the CSVs directly under data/extracted (the Kepler runs).
TOP_LEVEL_BATCH = "kepler"

FEATURE_CSV = re.compile(r"^(?P<star>[A-Z]+\d+)(?P<inverted>_inverted)?_(?P<date>\d{8})\.csv$")
META_COLUMNS = ["batch", "star", "inverted", "run_date", "source_file", "row"]

KIND_FEATURES = "features"  # parsed into features.parquet
KIND_EMPTY = "empty"  # a feature CSV with no rows (no detection), kept raw
KIND_RAW = "raw"  # anything else (done lists, relabel logs), kept raw


@dataclass
class _ParsedFile:
    path: str
    frame: pd.DataFrame | None = None
    raw: bytes | None = None
    kind: str = KIND_RAW
    dtypes: dict[str, str] = field(default_factory=dict)


def batch_of(relpath: str) -> str:
    """Batch name of a file: its folder under data/extracted, or ``kepler``."""
    parent = Path(relpath).parent.as_posix()
    return TOP_LEVEL_BATCH if parent in ("", ".") else parent


def _read_csv(data: bytes) -> pd.DataFrame:
    # round_trip is what the backfill scripts read with, so a value that
    # survives them survives this too.
    return pd.read_csv(io.BytesIO(data), float_precision="round_trip")


def _write_csv(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO(newline="")
    frame.to_csv(buffer, index=False)
    return buffer.getvalue().encode()


def _parse(relpath: str, data: bytes) -> _ParsedFile:
    parsed = _ParsedFile(path=relpath, raw=data)
    if not FEATURE_CSV.match(Path(relpath).name):
        return parsed
    try:
        frame = _read_csv(data)
    except pd.errors.EmptyDataError:
        if not data.strip():
            parsed.kind = KIND_EMPTY
        return parsed
    except (pd.errors.ParserError, UnicodeDecodeError):
        return parsed
    if frame.empty or "period_days" not in frame.columns:
        if "period_days" in frame.columns or frame.columns.empty:
            parsed.kind = KIND_EMPTY
        return parsed
    if frame.columns.duplicated().any():
        return parsed
    parsed.kind = KIND_FEATURES
    parsed.frame = frame
    parsed.dtypes = {column: str(dtype) for column, dtype in frame.dtypes.items()}
    # A CSV that pandas itself would not write back identically (an integer
    # column with a NaN in a later row, written "3" by one script and read
    # back as 3.0) still goes into the table, and keeps its bytes for unpack.
    if _write_csv(frame) == data:
        parsed.raw = None
    return parsed


def _scan(extracted: Path) -> list[_ParsedFile]:
    files = []
    for path in sorted(p for p in extracted.rglob("*") if p.is_file()):
        relpath = path.relative_to(extracted).as_posix()
        if path.name.endswith(".tmp"):
            # A backfill writes beside its target and renames; a leftover
            # .tmp is an interrupted write, never data.
            continue
        files.append(_parse(relpath, path.read_bytes()))
    return files


def _is_numeric(dtype: str) -> bool:
    return dtype.startswith(("float", "int", "bool"))


def _store_frames(files: list[_ParsedFile]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the features and files tables from scanned files."""
    feature_files = [f for f in files if f.kind == KIND_FEATURES]
    columns: list[str] = []
    seen: set[str] = set()
    column_dtypes: dict[str, set[str]] = {}
    for parsed in feature_files:
        for column, dtype in parsed.dtypes.items():
            if column not in seen:
                seen.add(column)
                columns.append(column)
            column_dtypes.setdefault(column, set()).add(dtype)
    clash = [c for c in columns if c in META_COLUMNS]
    if clash:
        raise ValueError(f"feature columns clash with store columns: {clash}")

    # A column is numeric in the store only if every file read it as a
    # number; otherwise it is stored as text and each file's own dtype is
    # restored on unpack.
    numeric = {c for c in columns if all(_is_numeric(d) for d in column_dtypes[c])}

    buckets: dict[str, list] = {column: [] for column in META_COLUMNS + columns}
    for parsed in feature_files:
        frame = parsed.frame
        n = len(frame)
        match = FEATURE_CSV.match(Path(parsed.path).name)
        buckets["batch"].extend([batch_of(parsed.path)] * n)
        buckets["star"].extend([match["star"]] * n)
        buckets["inverted"].extend([bool(match["inverted"])] * n)
        buckets["run_date"].extend([match["date"]] * n)
        buckets["source_file"].extend([parsed.path] * n)
        buckets["row"].extend(range(n))
        for column in columns:
            if column not in frame.columns:
                buckets[column].extend([None] * n)
            elif column in numeric:
                buckets[column].extend(frame[column].to_numpy(dtype="float64").tolist())
            else:
                buckets[column].extend(_as_text(frame[column]))

    data = {}
    for column, values in buckets.items():
        if column in ("row",):
            data[column] = pd.Series(values, dtype="int64")
        elif column == "inverted":
            data[column] = pd.Series(values, dtype="bool")
        elif column in numeric:
            data[column] = pd.Series(
                [float("nan") if v is None else v for v in values], dtype="float64"
            )
        else:
            data[column] = pd.Series(values, dtype="string")
    features = pd.DataFrame(data)

    manifest = pd.DataFrame(
        {
            "path": [f.path for f in files],
            "batch": [batch_of(f.path) for f in files],
            "kind": [f.kind for f in files],
            "n_rows": [len(f.frame) if f.frame is not None else 0 for f in files],
            "columns": [json.dumps(list(f.dtypes)) if f.dtypes else None for f in files],
            "dtypes": [json.dumps(f.dtypes) if f.dtypes else None for f in files],
            "raw": [f.raw for f in files],
        }
    )
    return features, manifest


def _as_text(series: pd.Series) -> list[str | None]:
    """Text form of a column; repr keeps floats exact, NaN becomes missing."""
    return [None if pd.isna(value) else str(value) for value in series]


def _restore(rows: pd.DataFrame, dtypes: dict[str, str]) -> pd.DataFrame:
    """One file's frame, in its own column order and pandas dtypes."""
    out = {}
    for column, dtype in dtypes.items():
        values = rows[column]
        text = isinstance(values.dtype, pd.StringDtype)
        if dtype == "object":
            out[column] = np.array(
                [float("nan") if pd.isna(v) else v for v in values], dtype=object
            )
        elif dtype == "bool":
            out[column] = np.array([_to_bool(v) for v in values], dtype=bool)
        elif text:
            # float() parses the repr exactly; pandas' own parser can be off
            # in the last digit.
            numbers = [float("nan") if pd.isna(v) else float(v) for v in values]
            out[column] = np.array(numbers, dtype="float64").astype(dtype)
        else:
            out[column] = values.to_numpy(dtype="float64").astype(dtype)
    return pd.DataFrame(out)


def _to_bool(value) -> bool:
    if isinstance(value, str):
        return value == "True"
    return bool(value)


def _rendered(features: pd.DataFrame, manifest: pd.DataFrame) -> dict[str, bytes]:
    """The bytes of every file the store describes, keyed by relative path."""
    out: dict[str, bytes] = {}
    groups = dict(tuple(features.groupby("source_file", sort=False))) if len(features) else {}
    for record in manifest.itertuples(index=False):
        if record.kind == KIND_FEATURES and record.raw is None:
            rows = groups[record.path].sort_values("row")
            out[record.path] = _write_csv(_restore(rows, json.loads(record.dtypes)))
        else:
            out[record.path] = bytes(record.raw)
    return out


def not_unpacked(directory: Path) -> str | None:
    """A hint when ``directory`` is under a data/extracted that was never unpacked.

    The scripts that read or write the feature CSVs call this first: a batch run
    into an empty data/extracted would redo every star, and a backfill would
    find nothing to fill. A new batch folder under an unpacked tree is fine.
    """
    extracted = EXTRACTED_DIR.resolve()
    directory = Path(directory).resolve()
    if directory != extracted and extracted not in directory.parents:
        return None
    if extracted.is_dir() and any(p.is_file() for p in extracted.rglob("*")):
        return None
    if not (STORE_DIR / FILES_FILE).is_file():
        return f"{extracted} is empty: run `dvc pull`, then `shaula-data unpack`"
    return f"{extracted} is empty: run `shaula-data unpack` first"


def read_store(store: Path = STORE_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read ``(features, files)`` from a store directory."""
    features = pd.read_parquet(store / FEATURES_FILE)
    manifest = pd.read_parquet(store / FILES_FILE)
    return features, manifest


def read_features(store: Path = STORE_DIR, batches: list[str] | None = None) -> pd.DataFrame:
    """The candidate rows of the store, optionally only some batches."""
    filters = [("batch", "in", list(batches))] if batches else None
    return pd.read_parquet(store / FEATURES_FILE, filters=filters)


def pack(extracted: Path = EXTRACTED_DIR, store: Path = STORE_DIR) -> dict[str, int]:
    """Write ``store`` from the files under ``extracted``; return counts by kind."""
    files = _scan(extracted)
    if not files:
        raise FileNotFoundError(f"no files under {extracted}")
    features, manifest = _store_frames(files)
    originals = {f.path: (f.raw if f.raw is not None else _write_csv(f.frame)) for f in files}

    rendered = _rendered(features, manifest)
    broken = [path for path, data in originals.items() if rendered.get(path) != data]
    if broken:
        raise RuntimeError(f"round trip failed for {len(broken)} file(s), e.g. {broken[:3]}")

    store.mkdir(parents=True, exist_ok=True)
    _write_parquet(features, store / FEATURES_FILE)
    _write_parquet(manifest, store / FILES_FILE)
    _write_sync(extracted, originals)
    counts = manifest["kind"].value_counts().to_dict()
    counts["rows"] = len(features)
    # Feature CSVs pandas would not write back identically keep their bytes.
    counts["verbatim_features"] = int(
        ((manifest["kind"] == KIND_FEATURES) & manifest["raw"].notna()).sum()
    )
    return counts


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        frame.to_parquet(tmp, index=False, compression="zstd")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def status(extracted: Path = EXTRACTED_DIR, store: Path = STORE_DIR) -> dict[str, list[str]]:
    """Files only in the store (``missing``), only on disk (``new``) or different."""
    features, manifest = read_store(store)
    expected = _rendered(features, manifest)
    on_disk = {}
    if extracted.is_dir():
        on_disk = {
            p.relative_to(extracted).as_posix(): p
            for p in extracted.rglob("*")
            if p.is_file() and not p.name.endswith(".tmp")
        }
    return {
        "missing": sorted(set(expected) - set(on_disk)),
        "new": sorted(set(on_disk) - set(expected)),
        "changed": sorted(
            path
            for path in set(expected) & set(on_disk)
            if on_disk[path].read_bytes() != expected[path]
        ),
    }


def _sync_path(extracted: Path) -> Path:
    # Beside the tree, not in it, so pack never stores it.
    return extracted.parent / f"{extracted.name}.sync.json"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_sync(extracted: Path) -> dict[str, str]:
    path = _sync_path(extracted)
    return json.loads(path.read_text()) if path.is_file() else {}


def _write_sync(extracted: Path, files: dict[str, bytes]) -> None:
    path = _sync_path(extracted)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({p: _digest(d) for p, d in sorted(files.items())}, indent=0))


def unpack(
    extracted: Path = EXTRACTED_DIR, store: Path = STORE_DIR, force: bool = False
) -> dict[str, int]:
    """Bring ``extracted`` up to date with ``store``, keeping unpacked local work.

    ``data/extracted.sync.json`` records each file as it was at the last pack
    or unpack, so this is a three-way merge: a file nobody touched locally
    takes the store's version, a file changed only locally is kept, and a file
    changed both locally and in the store is a conflict, an error unless
    ``force`` (the store wins). Files that are not in the store are left alone.
    """
    features, manifest = read_store(store)
    expected = _rendered(features, manifest)
    base = _read_sync(extracted)
    to_write, kept, conflicts = [], [], []
    for relpath, data in expected.items():
        target = extracted / relpath
        if not target.is_file():
            to_write.append(relpath)
            continue
        local = _digest(target.read_bytes())
        if local == _digest(data):
            continue
        if base.get(relpath) == local:
            to_write.append(relpath)  # untouched here, updated in the store
        elif base.get(relpath) == _digest(data):
            kept.append(relpath)  # changed here only
        else:
            conflicts.append(relpath)
    if conflicts and not force:
        raise FileExistsError(
            f"{len(conflicts)} file(s) changed both here and in the store, "
            f"e.g. {conflicts[:3]}; pack them on a store that has the other change, "
            "or unpack --force to take the store's version"
        )
    for relpath in to_write + (conflicts if force else []):
        target = extracted / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(expected[relpath])
    _write_sync(extracted, expected)
    return {
        "files": len(expected),
        "written": len(to_write) + (len(conflicts) if force else 0),
        "kept_local": len(kept),
    }


# Reads go through the bucket's public URL (no keys); writes need the keyed
# S3 remote. `.dvc/config` makes `public` the default, so writers push with
# `dvc push -r r2`.
DVC_REMOTE = "r2"
PUBLIC_REMOTE = "public"
CREDENTIAL_KEYS = ("access_key_id", "secret_access_key")


class SetupError(RuntimeError):
    """Something the user has to fix before pulling: tools, repo or keys."""


def _dvc(*args: str, capture: bool = False) -> subprocess.CompletedProcess:
    """Run DVC from this environment, in the repository."""
    if importlib.util.find_spec("dvc") is None:
        raise SetupError(
            "DVC is not installed here: run `uv sync`, or `pip install 'shaula[data]'`"
        )
    if not (REPO_ROOT / ".dvc").is_dir():
        raise SetupError(f"{REPO_ROOT} is not a clone of the shaula repository (no .dvc folder)")
    return subprocess.run(
        [sys.executable, "-m", "dvc", *args],
        cwd=REPO_ROOT,
        capture_output=capture,
        text=True,
        check=False,
    )


def has_credentials(environ: Mapping[str, str] | None = None) -> bool:
    """Whether DVC will find R2 keys: in the environment or in .dvc/config.local."""
    environ = os.environ if environ is None else environ
    if environ.get("AWS_ACCESS_KEY_ID") and environ.get("AWS_SECRET_ACCESS_KEY"):
        return True
    return all(
        _dvc("config", "--local", f"remote.{DVC_REMOTE}.{key}", capture=True).returncode == 0
        for key in CREDENTIAL_KEYS
    )


def setup(access_key_id: str, secret_access_key: str) -> None:
    """Store R2 keys in .dvc/config.local, which git ignores, never in .dvc/config."""
    for key, value in zip(CREDENTIAL_KEYS, (access_key_id, secret_access_key)):
        value = value.strip()
        if not value:
            raise SetupError(f"{key} is empty")
        # The value goes through argv, never a shell. --local is what keeps it
        # out of the committed config.
        result = _dvc("remote", "modify", "--local", DVC_REMOTE, key, value, capture=True)
        if result.returncode != 0:
            raise SetupError(f"dvc could not store {key}: {result.stderr.strip()}")


def pull(
    extracted: Path = EXTRACTED_DIR,
    store: Path = STORE_DIR,
    force: bool = False,
    remote: str = PUBLIC_REMOTE,
):
    """``dvc pull`` the store this commit points to, then unpack it into CSVs.

    The default remote is the bucket's public URL and needs no keys; pass
    ``remote="r2"`` to pull with keys through the S3 API instead.
    """
    if remote == DVC_REMOTE and not has_credentials():
        raise SetupError("no R2 keys found: run `uv run shaula-data setup` first")
    target = str((store.parent / f"{store.name}.dvc").relative_to(REPO_ROOT))
    if _dvc("pull", "-r", remote, target).returncode:
        hint = (
            "a 403 or 'access denied' means the keys are wrong or not scoped to the bucket: "
            "run `uv run shaula-data setup` again"
            if remote == DVC_REMOTE
            else "check your connection; the public URL is in .dvc/config"
        )
        raise SetupError(f"dvc pull failed (see above): {hint}")
    return unpack(extracted, store, force=force)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shaula-data", description=__doc__.split("\n\n")[0])
    parser.add_argument("--extracted", type=Path, default=EXTRACTED_DIR)
    parser.add_argument("--store", type=Path, default=STORE_DIR)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pack", help="data/extracted -> data/store")
    unpack_parser = sub.add_parser("unpack", help="data/store -> data/extracted")
    unpack_parser.add_argument(
        "--force", action="store_true", help="take the store's version of conflicting files"
    )
    sub.add_parser("status", help="compare data/extracted with data/store")
    sub.add_parser("setup", help="writers: store your R2 keys for this clone (asks for them)")
    pull_parser = sub.add_parser("pull", help="dvc pull, then unpack into data/extracted")
    pull_parser.add_argument(
        "--force", action="store_true", help="take the store's version of conflicting files"
    )
    pull_parser.add_argument(
        "--remote",
        default=PUBLIC_REMOTE,
        help=f"DVC remote to pull from (default {PUBLIC_REMOTE}: no keys; {DVC_REMOTE}: keys)",
    )
    args = parser.parse_args(argv)

    try:
        return _run(args)
    except (SetupError, FileExistsError) as error:
        print(error, file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    if args.command == "setup":
        print("Paste the R2 token's keys (Cloudflare R2 > Manage API tokens).")
        print("They are saved in .dvc/config.local, which git ignores.")
        access_key_id = input("Access Key ID: ")
        secret_access_key = getpass.getpass("Secret Access Key (hidden): ")
        setup(access_key_id, secret_access_key)
        print("saved. Push with: dvc push -r r2")
    elif args.command == "pull":
        counts = pull(args.extracted, args.store, force=args.force, remote=args.remote)
        print(f"unpacked {args.store} -> {args.extracted}: {counts}")
    elif args.command == "pack":
        counts = pack(args.extracted, args.store)
        print(f"packed {args.extracted} -> {args.store}: {counts}")
        print("next: dvc add data/store && dvc push && git add data/store.dvc")
    elif args.command == "unpack":
        counts = unpack(args.extracted, args.store, force=args.force)
        print(f"unpacked {args.store} -> {args.extracted}: {counts}")
    else:
        result = status(args.extracted, args.store)
        for key, paths in result.items():
            print(f"{key}: {len(paths)}")
            for path in paths[:20]:
                print(f"  {path}")
        return 1 if any(result.values()) else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
