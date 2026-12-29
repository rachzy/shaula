"""Pack and restore feature and per-star reference CSVs with Parquet.

The per-star feature CSVs under ``data/extracted`` are the pipeline's working
format: the backfill scripts edit them in place and keep their done lists
(``.short_transit_depth_done`` and friends) beside them. Git does not track
that tree; it tracks ``data/store`` instead, which is much smaller:

``features/<batch>.parquet``
    One row per candidate from every feature CSV of a batch (the subfolder,
    ``kepler`` for the loose files at the top), with ``batch``, ``star``,
    ``inverted``, ``run_date``, ``source_file`` and ``row`` in front of the
    union of feature columns. Every batch file has the same columns, so
    ``pd.read_parquet("data/store/features")`` reads the whole table.
``files/<batch>.parquet``
    One row per file under ``data/extracted`` (feature CSVs, empty
    no-detection CSVs, done lists, relabel logs), with what ``unpack`` needs to
    write it back byte-for-byte: each CSV's column order and pandas dtypes,
    and the raw bytes of anything that is not a feature CSV.
``references/{toi,neighbours}.parquet``
    Per-star catalogues, with separate columns for the star, row and CSV fields.
    Custom stores and extraction paths opt in with ``--reference-root``.

A feature CSV that pandas would not write back identically (an integer column
that a later backfill made float, say) is still in the features table and
also keeps its raw bytes. ``pack`` checks the round trip of every file before
it writes, so ``unpack`` after ``pack`` always restores the tree exactly.

Usage::

    shaula-data unpack            # data/store -> data/extracted (the CSVs)
    shaula-data status            # what differs between the two
    shaula-data pack              # data/extracted -> data/store, then commit it
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import reference_store
from .holdout import HOLDOUT_PATH, HoldoutGuard, HoldoutStarError, star_key
from .utils import archive_decisions, duplicate_tics

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTED_DIR = REPO_ROOT / "data" / "extracted"
STORE_DIR = REPO_ROOT / "data" / "store"

# One file per batch in each folder, so a backfill of one batch rewrites only
# its own files (git history grows by that much, not by the whole table), and
# two people packing different batches never touch the same file.
FEATURES_DIR = "features"
FILES_DIR = "files"

# The batch name of the CSVs directly under data/extracted (the Kepler runs).
TOP_LEVEL_BATCH = "kepler"

FEATURE_CSV = re.compile(r"^(?P<star>[A-Z]+\d+)(?P<inverted>_inverted)?_(?P<date>\d{8})\.csv$")
META_COLUMNS = ["batch", "star", "inverted", "run_date", "source_file", "row"]

KIND_FEATURES = "features"  # parsed into the features table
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
        for kind in reference_store.PATTERNS:
            table = STORE_DIR / "references" / f"{kind}.parquet"
            if table.exists() and not _sync_path(extracted.parent / kind).exists():
                return f"{kind} references not unpacked: run `uv run shaula-data unpack` first"
        return None
    if not any((STORE_DIR / FILES_DIR).glob("*.parquet")):
        return f"{extracted} is empty and so is {STORE_DIR}: check out the repository's data"
    return f"{extracted} is empty: run `uv run shaula-data unpack` first"


def read_store(store: Path = STORE_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read ``(features, files)`` from a store directory."""
    features = read_features(store)
    paths = sorted((store / FILES_DIR).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no store under {store}")
    manifest = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    return features, manifest


def read_features(store: Path = STORE_DIR, batches: list[str] | None = None) -> pd.DataFrame:
    """The candidate rows of the store, optionally only some batches.

    Every batch file has the same columns, so plain
    ``pd.read_parquet("data/store/features")`` reads them all as well.
    """
    paths = sorted((store / FEATURES_DIR).glob("*.parquet"))
    if batches is not None:
        wanted = {batch_file_name(b) for b in batches}
        paths = [p for p in paths if p.name in wanted]
    if not paths:
        raise FileNotFoundError(f"no features for {batches} under {store / FEATURES_DIR}")
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def batch_file_name(batch: str) -> str:
    """The features file of a batch: ``kepler.parquet``, ``tess-train-20261110.parquet``."""
    return batch.replace("/", "__") + ".parquet"


def _references(extracted: Path, store: Path, root: Path | None):
    # A custom extraction (e.g. a blind batch) must never touch training references.
    if root is None:
        if extracted.resolve() != EXTRACTED_DIR.resolve() or store.resolve() != STORE_DIR.resolve():
            return
        root = extracted.parent
    for kind in reference_store.PATTERNS:
        path = store / "references" / f"{kind}.parquet"
        expected = reference_store.decode(kind, pd.read_parquet(path)) if path.exists() else {}
        yield root / kind, path, expected


def pack(
    extracted: Path = EXTRACTED_DIR,
    store: Path = STORE_DIR,
    holdout: frozenset[str] | None = None,
    reference_root: Path | None = None,
    prune_references: bool = False,
) -> dict[str, int]:
    """Write ``store`` from the files under ``extracted``; return counts by kind.

    Refuses (``HoldoutStarError``) when a feature CSV belongs to a held-out
    star. ``holdout`` defaults to ``data/targets/holdout_stars.csv`` for the
    training store ``data/store`` and to none for any other store, such as a
    blind set's own. The training store is also refused (``ValueError``) when a
    row undoes a decided label (``utils/duplicate_tics``, ``utils/archive_decisions``).
    """
    files = _scan(extracted)
    if not files:
        raise FileNotFoundError(f"no files under {extracted}")
    training = store.resolve() == STORE_DIR.resolve()
    guard = None
    if training or holdout:
        guard = HoldoutGuard(HOLDOUT_PATH if training else None, holdout or ())
    holdout = frozenset()
    if guard:
        paths = {}
        for parsed in files:
            if match := FEATURE_CSV.match(Path(parsed.path).name):
                paths[star_key(match["star"])] = parsed.path
        if training:
            guard.allow_seen_for_pack(paths)
        holdout = frozenset(guard.blocked)
        try:
            guard.check(paths)
        except HoldoutStarError as exc:
            example = min(paths[s] for s in paths.keys() & holdout)
            raise HoldoutStarError(f"{exc}. Example file: {example}") from exc
    if training:
        for module, script in (
            (duplicate_tics, "relabel_duplicate_tics"),
            (archive_decisions, "relabel_archive_decisions"),
        ):
            decisions = module.load_decisions()
            undone = [
                problem
                for parsed in files
                if parsed.frame is not None and "_inverted_" not in parsed.path
                for problem in duplicate_tics.undone_decisions(
                    FEATURE_CSV.match(Path(parsed.path).name)["star"], parsed.frame, decisions
                )
            ]
            if undone:
                raise ValueError(
                    f"{'; '.join(undone)}. Run `python -m shaula.scripts.{script}"
                    " data/extracted/tess-*` first."
                )
    features, manifest = _store_frames(files)
    originals = {f.path: (f.raw if f.raw is not None else _write_csv(f.frame)) for f in files}

    rendered = _rendered(features, manifest)
    broken = [path for path, data in originals.items() if rendered.get(path) != data]
    if broken:
        raise RuntimeError(f"round trip failed for {len(broken)} file(s), e.g. {broken[:3]}")

    references = []
    for directory, path, previous in _references(extracted, store, reference_root):
        local = reference_store.scan(directory)
        if guard:
            try:
                guard.check(name.split("-")[0] for name in local)
            except HoldoutStarError as exc:
                example = next(n for n in local if star_key(n.split("-")[0]) in holdout)
                raise HoldoutStarError(f"{exc}. Example reference: {example}") from exc
        missing = previous.keys() - local.keys()
        if not prune_references and any(
            star_key(name.split("-")[0]) not in holdout for name in missing
        ):
            raise ValueError(f"{len(missing)} missing files in {directory}; run shaula-data unpack")
        base = _read_sync(directory)
        for name, data in previous.items():
            if local.get(name) != data and base.get(name) != _digest(data):
                raise FileExistsError(f"{directory / name} is out of sync; run shaula-data unpack")
        frame = None
        if local:
            frame = reference_store.encode(local, holdout)
            if reference_store.decode(directory.name, frame) != local:
                raise ValueError(f"reference CSV round trip failed in {directory}")
        if previous or local:
            references.append((directory, path, local, None if previous == local else frame))

    store.mkdir(parents=True, exist_ok=True)
    _write_by_batch(features, store / FEATURES_DIR)
    _write_by_batch(manifest, store / FILES_DIR)
    _write_sync(extracted, originals)
    counts = manifest["kind"].value_counts().to_dict()
    for directory, path, local, frame in references:
        counts[directory.name] = len(local)
        if not local:
            path.unlink()
        elif frame is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_parquet(frame, path)
        _write_sync(directory, local)
    counts["rows"] = len(features)
    # Feature CSVs pandas would not write back identically keep their bytes.
    counts["verbatim_features"] = int(
        ((manifest["kind"] == KIND_FEATURES) & manifest["raw"].notna()).sum()
    )
    return counts


def _write_by_batch(frame: pd.DataFrame, directory: Path) -> None:
    """One ``<batch>.parquet`` per batch; drop files of batches that are gone."""
    directory.mkdir(parents=True, exist_ok=True)
    written = set()
    for batch, rows in frame.groupby("batch", sort=True):
        name = batch_file_name(batch)
        _write_parquet(rows.reset_index(drop=True), directory / name)
        written.add(name)
    for stale in directory.glob("*.parquet"):
        if stale.name not in written:
            stale.unlink()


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


def status(
    extracted: Path = EXTRACTED_DIR, store: Path = STORE_DIR, reference_root: Path | None = None
) -> dict[str, list[str]]:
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
    result = {"missing": [], "new": [], "changed": []}

    def compare(expected, local, prefix=""):
        result["missing"].extend(prefix + name for name in expected.keys() - local.keys())
        result["new"].extend(prefix + name for name in local.keys() - expected.keys())
        result["changed"].extend(
            prefix + name
            for name in expected.keys() & local.keys()
            if local[name] != expected[name]
        )

    compare(expected, {name: path.read_bytes() for name, path in on_disk.items()})
    for directory, _, previous in _references(extracted, store, reference_root):
        compare(previous, reference_store.scan(directory), directory.name + "/")
    return {key: sorted(names) for key, names in result.items()}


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
    extracted: Path = EXTRACTED_DIR,
    store: Path = STORE_DIR,
    force: bool = False,
    reference_root: Path | None = None,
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
    trees = [(extracted, expected)]
    trees.extend(
        (directory, files)
        for directory, _, files in _references(extracted, store, reference_root)
        if files
    )
    # Check conflicts in every tree before touching the first file.
    plans = [(root, files, _plan_unpack(root, files, force)) for root, files in trees]
    counts = {"files": 0, "written": 0, "kept_local": 0}
    for root, files, (writes, kept) in plans:
        for relpath in writes:
            target = root / relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(files[relpath])
        _write_sync(root, files)
        counts["files"] += len(files)
        counts["written"] += len(writes)
        counts["kept_local"] += kept
    return counts


def _plan_unpack(extracted: Path, expected: dict[str, bytes], force: bool) -> tuple[list[str], int]:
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
    return to_write + conflicts, len(kept)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shaula-data", description=__doc__.split("\n\n")[0])
    parser.add_argument("--extracted", type=Path, default=EXTRACTED_DIR)
    parser.add_argument("--store", type=Path, default=STORE_DIR)
    parser.add_argument(
        "--reference-root", type=Path, help="parent of toi/ and neighbours/ for custom stores"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    pack_parser = sub.add_parser("pack", help="pack features and per-star references")
    pack_parser.add_argument(
        "--prune-references",
        action="store_true",
        help="drop previously synced reference CSVs missing locally from the store",
    )
    unpack_parser = sub.add_parser("unpack", help="restore feature and reference CSVs")
    unpack_parser.add_argument(
        "--force", action="store_true", help="take the store's version of conflicting files"
    )
    sub.add_parser("status", help="compare working files with the store")
    args = parser.parse_args(argv)

    try:
        return _run(args)
    except (FileExistsError, HoldoutStarError, ValueError, csv.Error) as error:
        print(error, file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    if args.command == "pack":
        counts = pack(
            args.extracted,
            args.store,
            reference_root=args.reference_root,
            prune_references=args.prune_references,
        )
        print(f"packed {args.extracted} -> {args.store}: {counts}")
        print("next: git add data/store && git commit")
    elif args.command == "unpack":
        counts = unpack(
            args.extracted, args.store, force=args.force, reference_root=args.reference_root
        )
        print(f"unpacked {args.store} -> {args.extracted}: {counts}")
    else:
        result = status(args.extracted, args.store, args.reference_root)
        for key, paths in result.items():
            print(f"{key}: {len(paths)}")
            for path in paths[:20]:
                print(f"  {path}")
        return 1 if any(result.values()) else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
