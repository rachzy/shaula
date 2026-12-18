"""Stars held out of every training batch.

``data/targets/holdout_stars.csv`` lists stars sealed in a blind test set
(column ``star``, written like a CSV name prefix: ``TIC12345``; column
``holdout_set`` names the set). Their data lives on its own branch, never on
``main``. Two places refuse them so they cannot reach training by accident:
``build_toi_targets`` never samples them, and ``shaula-data pack`` refuses to
write them into ``data/store``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_PATH = REPO_ROOT / "data" / "targets" / "holdout_stars.csv"


class HoldoutStarError(ValueError):
    """Raised when held-out stars would enter a training batch."""


def star_key(name: str) -> str:
    """``TIC 12345`` / ``tic12345`` -> ``TIC12345``, the CSV name prefix form."""
    return "".join(str(name).split()).upper()


def holdout_stars(path: Path = HOLDOUT_PATH) -> frozenset[str]:
    """The held-out stars, as :func:`star_key` keys; empty if the file is missing."""
    if not path.is_file():
        return frozenset()
    return frozenset(star_key(star) for star in pd.read_csv(path)["star"].dropna())


def holdout_tids(path: Path = HOLDOUT_PATH) -> frozenset[int]:
    """TIC ids of the held-out TESS stars."""
    return frozenset(int(star[3:]) for star in holdout_stars(path) if star.startswith("TIC"))
