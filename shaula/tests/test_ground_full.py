import numpy as np
import pandas as pd
import pytest

from shaula import data_store
from shaula.ground_simulation import generator
from shaula.holdout import HoldoutStarError
from shaula.scripts.ground_full import drop_reason, take, usable
from shaula.scripts.ground_inventory import select


def test_inventory():
    frame = pd.DataFrame(
        [
            (1, 1, "QLP", 600, "a_lc.fits"),
            (1, 2, "QLP", 200, "b_llc.fits"),
            (2, 3, "SPOC", 120, "c_dvt.fits"),
            (3, 4, "TESS-SPOC", 1800, "d_lc.fits"),
            (4, 5, "SPOC", 120, "e_lc.fits"),
            (5, 6, "SPOC", 120, "f_lc.fits"),
        ],
        columns=["target_name", "sequence_number", "provenance_name", "t_exptime", "dataURL"],
    )
    frame["obs_id"] = frame.dataURL
    selected = select(frame, pd.DataFrame({"star": ["TIC1", "TIC2", "TIC3", "TIC4"]}))
    assert selected.dataURL.tolist() == ["b_llc.fits", "e_lc.fits"]


def test_draws():
    def draw():
        used = set()
        return [take(range(7), used, 3, generator(1, "TIC1", "f", 2, i)) for i in range(5)]

    samples = draw()
    assert samples == draw()
    assert len(set().union(*samples[:2])) == 6
    assert len(set().union(*samples[:3])) == 7
    assert all(len(set(x)) == 3 for x in samples)
    assert take([], set(), 1, np.random.default_rng(1)) == []


def test_usable():
    assert not usable(None)
    assert not usable(dict(n_ground_nights=0, MES=1))
    assert not usable(dict(n_ground_nights=1, MES=np.nan))
    assert usable(dict(n_ground_nights=1, MES=0))


def test_drop_reason():
    good = dict(n_ground_nights=1, MES=5.0)
    fine, sparse = dict(native_min=200 / 60), dict(native_min=4.0)
    assert drop_reason(None, [fine]) == "neither"
    assert drop_reason(dict(n_ground_nights=0, MES=np.nan), [fine]) == "no_usable_measurement"
    assert drop_reason(good, [fine, fine]) == ""
    assert drop_reason(good, [fine, sparse]) == "sparse_cadence"
    assert drop_reason(good, [dict(native_min=np.nan)]) == "sparse_cadence"


def test_ground_store(tmp_path, monkeypatch):
    base = tmp_path / "rows"
    base.mkdir()
    path = base / "TIC100100827_ground_20261223.csv"
    path.write_bytes(b"period_days,MES,n_ground_nights\n1.0,0.0,1.0\n")
    store = tmp_path / "store"
    data_store.pack(base, store)
    rows = data_store.read_features(store)
    assert rows.star.tolist() == ["TIC100100827"]
    assert not rows.inverted.any()
    data_store.unpack(tmp_path / "out", store)
    assert (tmp_path / "out" / path.name).read_bytes() == path.read_bytes()
    monkeypatch.setattr(data_store, "STORE_DIR", tmp_path / "training")
    with pytest.raises(ValueError, match="separate store"):
        data_store.pack(base, tmp_path / "training")
    path.rename(base / "KIC6922244_ground_20261223.csv")
    with pytest.raises(HoldoutStarError):
        data_store.pack(base, store)
