from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from shaula import data_store

FILES = {
    # Kepler run at the top level: ints, bools, strings and NaN.
    "KIC1_20261020.csv": (
        "period_days,t0,npts_transit_median,flag,candidate_label,matched_target\n"
        "1.2345678901234567,100.5,12,True,CONFIRMED,K00001.01\n"
        "7.000000000000001,,3,False,FALSE-POSITIVE,\n"
    ),
    "KIC1_inverted_20261021.csv": "period_days,t0,matched_period_ratio\n2.5,1e-05,direct\n",
    # No detection.
    "KIC2_20261020.csv": "\n",
    ".short_transit_depth_done": "KIC1_20261020.csv\n",
    # A TESS batch whose files disagree on a column's type.
    "tess-a/TIC9_20261110.csv": (
        "period_days,matched_period_ratio,extra\n0.9274451371841151,0.9274451371841151,5\n"
    ),
    "tess-a/TIC8_20261110.csv": "period_days,matched_period_ratio\n3.0,P/2\n",
    # pandas reads "3" then a blank as float and would write "3.0".
    "tess-a/TIC7_20261111.csv": "period_days,n_neighbours\n1.0,3\n2.0,\n",
    "tess-a/relabel_changes.csv": "file,old,new\nTIC9_20261110.csv,A,B\n",
    "tess-a/.eb_phase_curve_done": "TIC9_20261110.csv\nTIC8_20261110.csv\n",
}


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def extracted(tmp_path):
    root = tmp_path / "extracted"
    for relpath, text in FILES.items():
        path = root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    return root


def test_pack_unpack_restores_every_file_byte_for_byte(extracted, tmp_path):
    store = tmp_path / "store"
    counts = data_store.pack(extracted, store)
    assert counts["rows"] == 7
    assert counts["empty"] == 1
    assert counts["verbatim_features"] == 1

    out = tmp_path / "out"
    data_store.unpack(out, store)
    assert _tree(out) == _tree(extracted)


def test_features_table_has_batches_and_typed_columns(extracted, tmp_path):
    store = tmp_path / "store"
    data_store.pack(extracted, store)
    features = data_store.read_features(store)
    assert set(features["batch"]) == {"kepler", "tess-a"}
    assert list(features.columns[:6]) == data_store.META_COLUMNS
    assert features["period_days"].dtype == "float64"
    assert features["npts_transit_median"].dtype == "float64"
    # Text in any file makes the column text everywhere, written exactly.
    assert set(features["matched_period_ratio"].dropna()) == {
        "direct",
        "P/2",
        "0.9274451371841151",
    }
    kic1 = features[(features["star"] == "KIC1") & ~features["inverted"]]
    assert kic1["run_date"].tolist() == ["20261020", "20261020"]
    assert kic1["row"].tolist() == [0, 1]
    # The verbatim file's rows are still in the table.
    assert features[features["star"] == "TIC7"]["n_neighbours"].tolist()[0] == 3.0

    only_tess = data_store.read_features(store, batches=["tess-a"])
    assert set(only_tess["batch"]) == {"tess-a"}


def test_status_reports_new_changed_and_missing(extracted, tmp_path):
    store = tmp_path / "store"
    data_store.pack(extracted, store)
    assert data_store.status(extracted, store) == {"missing": [], "new": [], "changed": []}

    (extracted / ".short_transit_depth_done").write_text("KIC1_20261020.csv\nKIC3.csv\n")
    (extracted / "tess-a" / "TIC6_20261112.csv").write_text("period_days\n1.0\n")
    (extracted / "KIC2_20261020.csv").unlink()
    assert data_store.status(extracted, store) == {
        "missing": ["KIC2_20261020.csv"],
        "new": ["tess-a/TIC6_20261112.csv"],
        "changed": [".short_transit_depth_done"],
    }


def test_unpack_merges_store_updates_with_local_work(extracted, tmp_path):
    store = tmp_path / "store"
    data_store.pack(extracted, store)

    # Another writer updates the store from its own copy of the tree.
    other = tmp_path / "other"
    data_store.unpack(other, store)
    (other / "tess-a" / ".eb_phase_curve_done").write_text("everything\n")
    (other / "tess-a" / "TIC5_20261113.csv").write_text("period_days\n4.0\n")
    data_store.pack(other, store)

    # Meanwhile this copy changed a different file.
    done = extracted / ".short_transit_depth_done"
    done.write_text("local work\n")
    counts = data_store.unpack(extracted, store)
    assert counts["kept_local"] == 1
    assert done.read_text() == "local work\n"
    assert (extracted / "tess-a" / ".eb_phase_curve_done").read_text() == "everything\n"
    assert (extracted / "tess-a" / "TIC5_20261113.csv").is_file()


def test_unpack_reports_files_changed_on_both_sides(extracted, tmp_path):
    store = tmp_path / "store"
    data_store.pack(extracted, store)
    other = tmp_path / "other"
    data_store.unpack(other, store)
    (other / ".short_transit_depth_done").write_text("theirs\n")
    data_store.pack(other, store)

    done = extracted / ".short_transit_depth_done"
    done.write_text("mine\n")
    with pytest.raises(FileExistsError):
        data_store.unpack(extracted, store)
    assert done.read_text() == "mine\n"

    data_store.unpack(extracted, store, force=True)
    assert done.read_text() == "theirs\n"


def test_unpack_without_a_sync_record_keeps_differing_files(extracted, tmp_path):
    store = tmp_path / "store"
    data_store.pack(extracted, store)
    data_store._sync_path(extracted).unlink()
    (extracted / ".short_transit_depth_done").write_text("unknown provenance\n")
    with pytest.raises(FileExistsError):
        data_store.unpack(extracted, store)


def test_pack_skips_interrupted_writes(extracted, tmp_path):
    (extracted / ".KIC1_20261020.csv.abc.tmp").write_text("half")
    store = tmp_path / "store"
    data_store.pack(extracted, store)
    _, manifest = data_store.read_store(store)
    assert not manifest["path"].str.endswith(".tmp").any()


def test_not_unpacked_hints_only_for_an_empty_extracted_tree(tmp_path, monkeypatch):
    extracted = tmp_path / "extracted"
    store = tmp_path / "store"
    monkeypatch.setattr(data_store, "EXTRACTED_DIR", extracted)
    monkeypatch.setattr(data_store, "STORE_DIR", store)

    assert "check out" in data_store.not_unpacked(extracted)
    assert data_store.not_unpacked(tmp_path / "elsewhere") is None

    (extracted / "batch").mkdir(parents=True)
    store.mkdir()
    (store / data_store.FILES_DIR).mkdir(parents=True)
    (store / data_store.FILES_DIR / "kepler.parquet").write_bytes(b"")
    assert "shaula-data unpack" in data_store.not_unpacked(extracted / "batch")

    (extracted / "KIC1_20261020.csv").write_text("\n")
    # A new batch folder under an unpacked tree is fine.
    assert data_store.not_unpacked(extracted / "new-batch") is None


def test_pack_writes_one_features_file_per_batch(extracted, tmp_path):
    store = tmp_path / "store"
    data_store.pack(extracted, store)
    features_dir = store / data_store.FEATURES_DIR
    assert sorted(p.name for p in features_dir.iterdir()) == ["kepler.parquet", "tess-a.parquet"]
    # The same columns everywhere, so pandas reads the folder as one table.
    assert len(pd.read_parquet(features_dir)) == 7

    # Re-packing an unchanged batch leaves its file byte-for-byte the same.
    before = (features_dir / "kepler.parquet").read_bytes()
    (extracted / "tess-a" / "TIC5_20261113.csv").write_text("period_days\n4.0\n")
    data_store.pack(extracted, store)
    assert (features_dir / "kepler.parquet").read_bytes() == before

    # A batch whose folder is gone loses its file.
    for path in sorted((extracted / "tess-a").glob("*"), reverse=True):
        path.unlink()
    (extracted / "tess-a").rmdir()
    data_store.pack(extracted, store)
    assert [p.name for p in features_dir.iterdir()] == ["kepler.parquet"]
    assert [p.name for p in (store / data_store.FILES_DIR).iterdir()] == ["kepler.parquet"]


def test_pack_refuses_held_out_stars(extracted, tmp_path):
    store = tmp_path / "store"
    with pytest.raises(data_store.HoldoutStarError, match=r"tess-a/TIC9_20261110\.csv"):
        data_store.pack(extracted, store, holdout=frozenset({"TIC9"}))
    assert not store.exists()


def test_pack_checks_the_holdout_list_only_for_the_training_store(extracted, tmp_path, monkeypatch):
    monkeypatch.setattr(data_store, "holdout_stars", lambda: frozenset({"TIC9"}))
    monkeypatch.setattr(data_store, "STORE_DIR", tmp_path / "store")
    data_store.pack(extracted, tmp_path / "blind-store")  # a blind set's own store takes them
    with pytest.raises(data_store.HoldoutStarError):
        data_store.pack(extracted, tmp_path / "store")


def test_pack_cli_reports_held_out_stars(extracted, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data_store, "holdout_stars", lambda: frozenset({"KIC1"}))
    monkeypatch.setattr(data_store, "STORE_DIR", tmp_path / "store")
    argv = ["--extracted", str(extracted), "--store", str(tmp_path / "store"), "pack"]
    assert data_store.main(argv) == 1
    assert "held-out stars" in capsys.readouterr().err
