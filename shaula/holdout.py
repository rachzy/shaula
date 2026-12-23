"""Offline physical-star guard shared by target selection and the training store."""

from __future__ import annotations

import csv
import re
import warnings
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_PATH = REPO_ROOT / "data/targets/holdout_stars.csv"
SEEN_OVERLAPS = HOLDOUT_PATH.with_name("holdout_seen_overlaps.csv")
CROSS_IDS = REPO_ROOT / "data/stars/cross_ids.csv"


class HoldoutStarError(ValueError):
    """Raised when held-out stars would enter a training batch."""


def star_key(name: str) -> str:
    """Normalize catalogue prefixes, spacing and zero padding."""
    key = "".join(str(name).split()).upper()
    return re.sub(r"^(TIC|KIC|EPIC)0+(?=\d)", r"\1", key)


def aliases(path: Path | None = None) -> dict[str, frozenset[str]]:
    """Index connected components, including bridges across separate catalogue rows."""
    edges = defaultdict(set)
    with (path or CROSS_IDS).open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("source", "").startswith("unresolved"):
                continue
            keys = {star_key(row["star"])}
            for column, prefix in (
                ("tic_id", "TIC"),
                ("kic_id", "KIC"),
                ("epic_id", "EPIC"),
                ("epic_alt", "EPIC"),
            ):
                if value := row.get(column):
                    keys.add(star_key(prefix + str(int(value))))
            for key in keys:
                edges[key].update(keys)
    result = {}
    for key in edges:
        if key in result:
            continue
        group = set()
        todo = [key]
        while todo:
            current = todo.pop()
            group.add(current)
            todo.extend(edges[current] - group)
        result.update(dict.fromkeys(group, frozenset(group)))
    return result


class HoldoutGuard:
    """Map each blocked identifier to all original holdout IDs and set names."""

    def __init__(self, path: Path | None = None, extra: Iterable[str] = ()):
        self.groups = aliases()
        self.blocked = defaultdict(set)
        entries = [(star_key(s), "explicit exclusion") for s in extra]
        if path is not None:
            with path.open(newline="") as f:
                entries.extend(
                    (star_key(r["star"]), r.get("holdout_set", "unnamed"))
                    for r in csv.DictReader(f)
                )
        for star, name in entries:
            for key in self.groups.get(star, (star,)):
                self.blocked[key].add((star, name))
        self.warn_unresolved(s for s, _ in entries)

    def allow_seen_for_pack(self, store_stars: Iterable[str]) -> None:
        """Remove only approved edges from this pack's guard, never whole alias groups."""
        present = set(store_stars)
        stale = []
        with SEEN_OVERLAPS.open(newline="") as f:
            for row in csv.DictReader(f):
                held = star_key(row["holdout_star"])
                stored = star_key(row["store_star"])
                entry = (held, row["holdout_set"])
                if row["decision"] != "keep in training; exclude from grading":
                    raise ValueError(f"Unknown holdout decision for {held} and {stored}")
                if stored not in present or entry not in self.blocked.get(stored, ()):
                    stale.append(f"{held} ({entry[1]}) / {stored}")
                    continue
                self.blocked[stored].remove(entry)
                if not self.blocked[stored]:
                    del self.blocked[stored]
        if stale:
            warnings.warn("Stale holdout exceptions: " + ", ".join(stale), stacklevel=2)

    def warn_unresolved(self, stars: Iterable[str]) -> None:
        missing = sorted({s for s in stars if s not in self.groups})
        if missing:
            warnings.warn(
                f"Unresolved cross-IDs for {len(missing)} stars including "
                f"{missing[:5]}. Only exact IDs can be checked. Refresh cross_ids.csv.",
                stacklevel=2,
            )

    def check(self, stars: Iterable[str]) -> None:
        keys = {star_key(s) for s in stars}
        conflicts = sorted(keys.intersection(self.blocked))
        if conflicts:
            detail = "; ".join(
                f"{key} matches {star} ({name})"
                for key in conflicts
                for star, name in sorted(self.blocked[key])
            )
            raise HoldoutStarError(f"held-out stars: {detail}")
        self.warn_unresolved(keys)


def holdout_stars(path: Path = HOLDOUT_PATH) -> frozenset[str]:
    """All identifiers of held-out stars. A missing optional list holds nothing."""
    return frozenset(HoldoutGuard(path).blocked) if path.is_file() else frozenset()


def holdout_tids(path: Path = HOLDOUT_PATH) -> frozenset[int]:
    """TIC identifiers, including aliases of KIC and EPIC holdouts."""
    return frozenset(int(s[3:]) for s in holdout_stars(path) if s.startswith("TIC"))
