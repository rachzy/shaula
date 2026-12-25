"""The mixed TESS holdout must be isolated under every known identifier."""

import warnings
from pathlib import Path

import pandas as pd
import pytest

from shaula import data_store, holdout

SET_NAME = "tess-blind-20261226"


def reserved_ids():
    held = pd.read_csv(holdout.HOLDOUT_PATH)
    stars = held.loc[held.holdout_set == SET_NAME, "star"]
    assert len(stars) == stars.nunique() == 188
    groups = holdout.aliases()
    assert len({groups[s] for s in stars}) == 188
    return set().union(*(groups[s] for s in stars))


def test_tranche_three_excludes_all_aliases_and_has_no_exceptions():
    ids = reserved_ids()
    assert ids <= holdout.holdout_stars()
    exceptions = pd.read_csv(holdout.SEEN_OVERLAPS)
    assert SET_NAME not in set(exceptions.holdout_set)
    assert ids.isdisjoint(exceptions.store_star)
    files = pd.read_parquet(data_store.STORE_DIR / "files", columns=["path"])
    assert ids.isdisjoint(Path(p).name.split("_")[0] for p in files.path)
    for path in (data_store.STORE_DIR / "references").glob("*.parquet"):
        assert ids.isdisjoint(pd.read_parquet(path, columns=["star"]).star)


def test_training_pack_rejects_every_tranche_three_alias(tmp_path, monkeypatch):
    ids = reserved_ids()
    store = tmp_path / "store"
    monkeypatch.setattr(data_store, "STORE_DIR", store)
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Stale holdout exceptions")
        for key in sorted(ids):
            path = extracted / f"{key}_inverted_20261226.csv"
            path.touch()
            with pytest.raises(holdout.HoldoutStarError, match=SET_NAME):
                data_store.pack(extracted, store)
            path.unlink()
    assert not store.exists()
