"""Lossless, column-oriented storage for per-star catalogue CSVs."""

from __future__ import annotations

import csv
import io
import re
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import pandas as pd

from .holdout import HoldoutStarError, star_key

# Only these generated files belong to the store. Shared tables stay in git.
PATTERNS = {
    "toi": re.compile(r"TIC[0-9]+-toi\.csv"),
    "neighbours": re.compile(r"(?:KIC|TIC)[0-9]+-tic\.csv"),
}


def scan(directory: Path) -> dict[str, bytes]:
    pattern = PATTERNS[directory.name]
    return {
        path.name: path.read_bytes()
        for path in sorted(directory.glob("*.csv"))
        if pattern.fullmatch(path.name)
    }


def encode(files: dict[str, bytes], holdout: frozenset[str]) -> pd.DataFrame:
    """Keep the exact text of each field, including large Gaia IDs and trailing zeros."""
    header = None
    records = []
    for name, data in files.items():
        star = name.split("-")[0]
        if star_key(star) in holdout:
            raise HoldoutStarError(f"held-out reference {name} cannot enter the training store")
        reader = csv.reader(io.StringIO(data.decode(), newline=""), strict=True)
        columns = next(reader, [])
        if header is None:
            header = columns
        if (
            not columns
            or columns != header
            or len(set(columns)) != len(columns)
            or {"star", "row"} & set(columns)
        ):
            raise ValueError(f"invalid or inconsistent reference header in {name}")
        start = len(records)
        for index, row in enumerate(reader):
            if len(row) != len(header):
                raise ValueError(f"incorrect column count in {name} at row {index}")
            records.append([star, index, *row])
        if len(records) == start:
            raise ValueError(f"no reference rows in {name}")
    if not header:
        raise ValueError("no reference files")
    return pd.DataFrame(records, columns=["star", "row", *header])


def decode(kind: str, frame: pd.DataFrame) -> dict[str, bytes]:
    """Reconstruct canonical CSVs in original row order."""
    suffix = "toi" if kind == "toi" else "tic"
    columns = list(frame.columns[2:])
    files = {}
    if list(frame.columns[:2]) != ["star", "row"] or not columns or frame.empty:
        raise ValueError(f"invalid {kind} reference table")
    ordered = frame.sort_values(["star", "row"]).itertuples(index=False, name=None)
    for star, rows in groupby(ordered, key=itemgetter(0)):
        name = f"{star}-{suffix}.csv"
        if not PATTERNS[kind].fullmatch(name):
            raise ValueError(f"invalid reference key or row order for {name}")
        out = io.StringIO(newline="")
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns)
        for index, (_, row, *values) in enumerate(rows):
            if row != index:
                raise ValueError(f"invalid row order for {name}")
            writer.writerow(values)
        files[name] = out.getvalue().encode()
    return files
