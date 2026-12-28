from datetime import UTC, datetime, timedelta

import lightkurve as lk
import numpy as np
import pandas as pd
import pytest
import requests
from astroquery.exceptions import RemoteServiceError

from shaula.scripts import run_hunt as hunt

NOW = datetime(2026, 12, 27, tzinfo=UTC)


def test_timeouts_and_refused_connections_are_outages():
    for error in (
        requests.ReadTimeout(),
        ConnectionError(),
        RemoteServiceError(),
        RuntimeError("Download failed. MAST returns ERROR: connection reset"),
    ):
        assert hunt.is_outage(error)
    assert not hunt.is_outage(ValueError())


def test_batch_needs_two_hours_and_thirty_stars():
    later = NOW + timedelta(hours=2)
    assert hunt.batch_ready(NOW, later, 5, 30)
    assert not hunt.batch_ready(NOW, later - timedelta(minutes=1), 5, 30)
    assert not hunt.batch_ready(NOW, later, 5, 29)


def test_last_batch_starts_when_nothing_is_waiting():
    assert hunt.batch_ready(NOW, NOW, 0, 4)
    assert not hunt.batch_ready(NOW, NOW, 0, 0)


def test_star_enters_one_batch_only(tmp_path):
    records = {"TIC1": hunt.new_record(5), "TIC2": hunt.new_record(7)}
    records["TIC1"]["status"] = "done"
    hunt.publish(tmp_path, records)
    records["TIC2"]["status"] = "done"
    hunt.publish(tmp_path, records)
    hunt.publish(tmp_path, records)
    assert pd.read_csv(tmp_path / "batches/1/stars.csv").star.tolist() == ["TIC1"]
    assert pd.read_csv(tmp_path / "batches/2/stars.csv").star.tolist() == ["TIC2"]
    assert not (tmp_path / "batches/3").exists()


def test_restart_keeps_tries_and_finished_stars(tmp_path):
    records = {"TIC1": hunt.new_record(5), "TIC2": hunt.new_record(7)}
    records["TIC1"].update(status="done", tries=2)
    records["TIC2"]["tries"] = 6
    hunt.save_state(tmp_path, records)
    assert hunt.load_state(tmp_path, {"TIC1": 5, "TIC2": 7}) == records


class Products:
    def __init__(self, count, fail=False):
        self.count = count
        self.fail = fail

    def __len__(self):
        return self.count

    def download_all(self, download_dir):
        curves = []
        for i in range(self.count):
            if i == 2 and self.fail:
                raise requests.ReadTimeout()
            curves.append(
                lk.TessLightCurve(
                    time=1000 + 27 * i + np.arange(20) / 720,
                    flux=np.ones(20),
                    centroid_col=np.arange(20),
                    centroid_row=np.arange(20),
                    meta={"SECTOR": i + 1, "CAMERA": 1, "CCD": 3, "TICID": 1, "CROWDSAP": 0.9},
                )
            )
        return lk.LightCurveCollection(curves)


def test_failed_sector_leaves_no_saved_curve(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hunt, "search_default_product", lambda *_: (Products(5, True), "SPOC", "short")
    )
    result = hunt.download(tmp_path, "TIC1", hunt.new_record(5))
    assert result["status"] == "waiting"
    assert not list(tmp_path.rglob("*.pkl"))


@pytest.mark.parametrize("count,status", [(2, "too_few_sectors"), (3, "downloaded")])
def test_two_usable_sectors_is_too_few(tmp_path, monkeypatch, count, status):
    monkeypatch.setattr(
        hunt, "search_default_product", lambda *_: (Products(count), "SPOC", "short")
    )
    result = hunt.download(tmp_path, "TIC1", hunt.new_record(5))
    assert result["status"] == status
    assert result["sectors_usable"] == count
    bundle = pd.read_pickle(tmp_path / "lightcurves/TIC1.pkl")
    assert len(bundle["curve"]) == 20 * count
    assert bundle["sectors"][0]["ccd"] == 3
    assert len(bundle["sectors"][0]["centroid_col"]) == 20


def test_outages_do_not_consume_other_retry():
    record = hunt.new_record(4)
    for _ in range(3):
        record = hunt.failure(record, requests.ConnectionError())
        assert record["status"] == "waiting"
    assert hunt.failure(record, ValueError())["status"] == "waiting"
    assert hunt.failure(record, ValueError())["status"] == "failed"


def test_empty_search_is_done(tmp_path, monkeypatch):
    monkeypatch.setattr(hunt, "extract_features_from_lightcurve", lambda *a, **kw: [])
    record = hunt.write_search(tmp_path, "TIC1", None)
    assert record["status"] == "done"
    assert (tmp_path / "extracted" / record["file"]).read_text().strip() == ""


def test_validation_rejects_different_csv_bytes(tmp_path):
    a, b = tmp_path / "old.csv", tmp_path / "new.csv"
    a.write_bytes(b"period_days\n2.0\n")
    b.write_bytes(b"period_days\n2.00\n")
    with pytest.raises(ValueError):
        hunt.verify_pair(a, b)
    b.write_bytes(a.read_bytes())
    hunt.verify_pair(a, b)


def test_publish_excludes_controls_and_incomplete_stars(tmp_path):
    records = {
        "TIC1": hunt.new_record(4),
        "TIC2": hunt.new_record(5, "control"),
        "TIC3": hunt.new_record(7),
    }
    records["TIC1"]["status"] = "done"
    records["TIC2"]["status"] = "downloaded"
    hunt.publish(tmp_path, records)
    assert pd.read_csv(tmp_path / "batches/1/stars.csv").star.tolist() == ["TIC1"]
    assert records["TIC2"]["batch"] is records["TIC3"]["batch"] is None


def test_observation_cache_selects_all_short_spoc_in_order():
    rows = pd.DataFrame(
        [
            dict(
                target_name=1,
                obs_collection="TESS",
                obs_id=f"tess-s{s:04d}-0000000000000001",
                dataURL=f"mast:TESS/product/tess-s{s:04d}-0000000000000001_lc.fits",
                t_exptime=exp,
                provenance_name=author,
                t_min=60000 + s,
                sequence_number=s,
            )
            for s, exp, author in [
                (4, 120, "SPOC"),
                (3, 20, "SPOC"),
                (2, 120, "SPOC"),
                (1, 120, "QLP"),
            ]
        ]
    )
    result = hunt.spoc_products(rows, "TIC1")
    assert list(result.table["sequence_number"]) == [2, 4]
    rows.loc[0, "dataURL"] = ""
    with pytest.raises(ConnectionError):
        hunt.spoc_products(rows, "TIC1")


def test_truncated_fits_is_not_cached(tmp_path):
    from astropy.io import fits

    path = tmp_path / "file.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.ones(2000))]).writeto(path)
    assert hunt.complete_fits(path)
    path.write_bytes(path.read_bytes()[:-2880])
    assert not hunt.complete_fits(path)


@pytest.mark.parametrize(
    "authors,expected", [(["SPOC", "TESS-SPOC", "QLP"], "TESS-SPOC"), (["SPOC", "QLP"], "QLP")]
)
def test_fallback_ignores_fast_and_other_tics(authors, expected):
    rows = pd.DataFrame(
        [
            dict(
                target_name=1,
                obs_collection="TESS",
                obs_id="one",
                dataURL="mast:TESS/product/one_lc.fits",
                t_exptime=20 if a == "SPOC" else 600,
                provenance_name=a,
                t_min=59000,
                sequence_number=1,
            )
            for a in authors
        ]
    )
    rows.loc[len(rows)] = dict(rows.iloc[0], target_name=2, t_exptime=120)
    result = hunt.spoc_products(rows, "TIC1")
    assert list(result.table["author"]) == [expected]


def test_no_search_before_validation(tmp_path):
    with pytest.raises(RuntimeError, match="validation"):
        hunt.run(tmp_path, timed=True, workers=1)


def test_pending_search_delays_final_batch():
    records = {"TIC1": hunt.new_record(5), "TIC2": hunt.new_record(4)}
    records["TIC1"].update(status="done", downloaded_at=NOW.isoformat())
    records["TIC2"].update(status="downloaded", downloaded_at=NOW.isoformat())
    assert not hunt.ready(records, NOW)
    records["TIC2"]["status"] = "failed"
    assert hunt.ready(records, NOW)


def test_search_error_gets_one_retry_after_download_outages():
    record = hunt.new_record(5)
    record.update(tries=8, status="downloaded")
    assert hunt.failure(record, ValueError(), "search")["status"] == "downloaded"
    assert hunt.failure(record, ValueError(), "search")["status"] == "failed"
