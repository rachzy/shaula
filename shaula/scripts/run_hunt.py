"""Restartable, two-stage TESS pilot. All paths are local to the hunt."""

from __future__ import annotations

import json
import pickle
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from shaula.download_and_clean import (
    bin_to_common_cadence,
    clean_lightcurve,
    search_default_product,
)
from shaula.extract_feats import extract_features_from_lightcurve
from shaula.holdout import star_key
from shaula.paths import lightcurve_cache_dir
from shaula.save import save_features
from shaula.scripts.network import install_default_request_timeout, is_network_error
from shaula.search_profile import profile_for_mission
from shaula.utils.centroid import median_crowdsap

ROOT = Path("data/hunt/hunt-20261227")
CHECK = "TIC86005116"


def now():
    return datetime.now(UTC)


def is_outage(error: BaseException) -> bool:
    while error is not None:
        if is_network_error(error) or any(
            word in str(error).lower()
            for word in (
                "mast returns",
                "timed out",
                "connection reset",
                "connection refused",
                "remote end closed",
                "temporarily unavailable",
                "truncated",
                "incomplete read",
            )
        ):
            return True
        error = error.__cause__ or error.__context__
    return False


def batch_ready(last_download: datetime, now: datetime, waiting: int, new_done: int) -> bool:
    if not waiting:
        return new_done > 0
    return new_done >= 30 and now - last_download >= timedelta(hours=2)


def new_record(listed, role="hunt"):
    return dict(
        status="waiting",
        role=role,
        tries=0,
        sectors_listed=listed,
        sectors_downloaded=0,
        sectors_usable=0,
        batch=None,
    )


def save_state(root, records):
    tmp = root / "stars.json.tmp"
    tmp.write_text(json.dumps(records, indent=2) + "\n")
    tmp.replace(root / "stars.json")


def load_state(root, stars):
    path = root / "stars.json"
    records = json.loads(path.read_text()) if path.exists() else {}
    for star, n in stars.items():
        records.setdefault(star, new_record(n))
    return records


def inventory(root):
    targets = pd.read_csv(root / "targets.csv")
    stars = dict(zip(targets.target.map(star_key), targets.n_sectors))
    records = load_state(root, stars)
    controls = pd.read_csv(root / "controls.csv").star.map(star_key).tolist()
    if len(set(controls)) != 12 or set(stars) & set(controls) or CHECK in stars:
        raise ValueError("Check the control list")
    counts = pd.read_csv(root / "catalogues/sectors-20261227.csv", index_col=0).n_sectors
    for star in [*controls, CHECK]:
        role = "check" if star == CHECK else "control"
        records.setdefault(star, new_record(int(counts.get(int(star[3:]), 0)), role))
    if any("listed_ids" not in r for r in records.values()):
        for r in records.values():
            r["listed_ids"] = []
        for f in sorted((root / "catalogues/mit-20261227").glob("all_targets_S*.csv")):
            sector = int(f.stem.split("_S")[1].split("_")[0])
            ids = set(pd.read_csv(f, comment="#", skipinitialspace=True, usecols=["TICID"]).TICID)
            for star, r in records.items():
                if int(star[3:]) in ids:
                    r["listed_ids"].append(sector)
    return records


def failure(record, exc, stage="download"):
    outage = stage == "download" and is_outage(exc)
    field = f"{stage}_errors"
    if not outage:
        record[field] = record.get(field, 0) + 1
    retry = "waiting" if stage == "download" else "downloaded"
    record.update(
        status="failed" if record.get(field, 0) >= 2 else retry,
        error=repr(exc)[:500],
        outage=outage,
    )
    return record


def sector_data(curves, cleaned):
    """Index cleaned cadences by sector without modifying the stitched light curve."""
    times = np.asarray(cleaned.time.value)
    entries = []
    for lc in curves:
        keep = np.isin(times, lc.time.value)
        raw = len(lc.meta.get("QUALITY_MASK", lc.time))
        entry = dict(
            sector=int(lc.meta["SECTOR"]),
            camera=lc.meta.get("CAMERA"),
            ccd=lc.meta.get("CCD"),
            time=times[keep],
            flux=cleaned.flux.value[keep],
            usable=bool(raw and 2 * keep.sum() >= raw),
            points=raw,
        )
        for column in ("centroid_col", "centroid_row"):
            entry[column] = cleaned[column].value[keep] if column in cleaned.colnames else None
        entries.append(entry)
    return entries


def spoc_products(rows, star):
    """Use the observation dataURL instead of asking MAST for every auxiliary product."""
    from astropy.table import Table
    from lightkurve.search import SearchResult

    from shaula.download_and_clean import _select_tess_default

    rows = rows.loc[rows.target_name.astype(str).eq(star[3:]) & rows.t_exptime.ge(60)].copy()
    if rows.dataURL.fillna("").eq("").any():
        raise ConnectionError("Incomplete MAST observations")
    rows = rows[rows.dataURL.str.endswith("lc.fits")].drop_duplicates("dataURL").copy()
    if rows.empty:
        raise ConnectionError("No light curve in the MAST observation list")
    rows["author"] = rows.provenance_name
    rows["mission"] = rows.sequence_number.map(lambda n: f"TESS Sector {int(n):02d}")
    rows["distance"] = 0.0
    rows["exptime"] = rows.t_exptime
    rows["productFilename"] = rows.dataURL.str.split("/").str[-1]
    rows["dataURI"] = rows.dataURL
    rows["description"] = "Lightcurve"
    result = SearchResult(Table.from_pandas(rows))
    return _select_tess_default(result, nearest_only=False).result


def complete_fits(path):
    from astropy.io import fits

    try:
        with fits.open(path, memmap=False) as hdus:
            end = hdus[-1].fileinfo()
            return len(hdus) >= 2 and end["datLoc"] + end["datSpan"] == path.stat().st_size
    except (OSError, ValueError, IndexError):
        return False


def cache_products(result, cache):
    """Publish each FITS atomically in Lightkurve's normal download directory."""
    with requests.Session() as client:
        client.headers["User-Agent"] = "python-client"
        for row in result.table:
            parts = [str(row[k]) for k in ("obs_collection", "obs_id", "productFilename")]
            if any(p in ("", ".", "..") or "/" in p for p in parts):
                raise ValueError("Invalid MAST filename")
            path = cache.joinpath("mastDownload", *parts)
            if path.is_file() and complete_fits(path):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + row["dataURI"]
            with (
                client.get(url, timeout=(15, 60), stream=True) as response,
                tmp.open("wb") as stream,
            ):
                response.raise_for_status()
                for block in response.iter_content(256 * 1024):
                    stream.write(block)
            if not complete_fits(tmp):
                raise ConnectionError(f"Truncated FITS for {path.name}")
            tmp.replace(path)


def fetch(root, star):
    install_default_request_timeout()
    catalog = root / "catalogues/products" / f"{star}.csv"
    if catalog.exists():
        result = spoc_products(pd.read_csv(catalog), star)
        author = str(result.table["author"][0])
        exposure = "short" if author == "SPOC" else None
    else:
        result, author, exposure = search_default_product(f"TIC {star[3:]}", "TESS")
    if not len(result):
        raise ConnectionError("Empty MAST response for listed target")
    cache = lightcurve_cache_dir() or root / "cache/lightkurve"
    if catalog.exists():
        cache_products(result, cache)
    curves = result.download_all(download_dir=str(cache))
    if curves is None or len(curves) != len(result) or any(c is None for c in curves):
        raise ConnectionError("Incomplete MAST product set")
    if any(int(c.meta.get("TICID", star[3:])) != int(star[3:]) for c in curves):
        raise ValueError("Unexpected TIC ID in product")
    if exposure is None:
        curves = bin_to_common_cadence(curves)
    crowd = median_crowdsap(curves)
    stitched = curves.stitch()
    stitched.meta["CROWDSAP"] = crowd
    curve = clean_lightcurve(stitched)
    sectors = sector_data(curves, curve)
    return dict(curve=curve, sectors=sectors, author=author)


def download(root, star, record):
    path = root / "lightcurves" / f"{star}.pkl"
    try:
        if path.exists():
            bundle = pd.read_pickle(path)
        else:
            bundle = fetch(root, star)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)
        sectors = bundle["sectors"]
        usable = {s["sector"] for s in sectors if s["usable"]}
        found = sorted({s["sector"] for s in sectors})
        record["sector_ids"] = found
        missing = sorted(set(record.get("listed_ids", [])) - set(found))
        record["missing_sectors"] = missing
        if missing or len(found) < record["sectors_listed"]:
            print(
                "Missing listed sectors",
                star,
                missing,
                len(found),
                record["sectors_listed"],
                flush=True,
            )
        enough = len(usable) >= 3 or record["role"] != "hunt"
        record.update(
            status="downloaded" if enough else "too_few_sectors",
            sectors_downloaded=len({s["sector"] for s in sectors}),
            sectors_usable=len(usable),
            author=bundle["author"],
            downloaded_at=now().isoformat(),
            outage=False,
            error=None,
        )
    except Exception as exc:
        failure(record, exc)
    return record


def heartbeat(root, records, phase):
    sample = [r for r in records.values() if r["role"] == "hunt"]
    last = max(
        (r["downloaded_at"] for r in records.values() if r.get("downloaded_at")), default="-"
    )
    counts = " ".join(
        f"{s}={sum(r['status'] == s for r in sample)}"
        for s in ["done", "downloaded", "waiting", "failed", "too_few_sectors"]
    )
    controls = sum(r["role"] == "control" and r["status"] == "downloaded" for r in records.values())
    line = (
        f"{now().isoformat()} {phase} {counts} last_finished_download={last} controls={controls}/12"
    )
    print(line, flush=True)
    with (root / "run.status").open("a") as stream:
        print(line, file=stream)


def probe():
    try:
        r = requests.get(
            "https://mast.stsci.edu/api/v0/Download/file",
            headers={"User-Agent": "python-client"},
            timeout=10,
        )
        return r.status_code < 500 and r.status_code != 429
    except requests.RequestException:
        return False


def initial_downloads(root):
    records = inventory(root)
    controls = [s for s, r in records.items() if r["role"] == "control"]
    timed = [s for s, r in records.items() if r["role"] == "hunt"][:10]
    with ProcessPoolExecutor(4) as pool:
        for phase, stars in (("controls", controls), ("validation", [CHECK]), ("timed", timed)):
            pending = {}
            pulse = 0
            while True:
                if time.monotonic() >= pulse:
                    heartbeat(root, records, phase)
                    pulse = time.monotonic() + 120
                waiting = [
                    s
                    for s in stars
                    if records[s]["status"] == "waiting" and s not in pending.values()
                ]
                if not pending and not waiting:
                    break
                for star in waiting:
                    if len(pending) >= 4 or shutil.disk_usage(root).free < 15e9:
                        break
                    r = records[star]
                    if r.get("outage") and (time.time() < r["retry_at"] or not probe()):
                        continue
                    r["tries"] += 1
                    r.setdefault("started_at", now().isoformat())
                    save_state(root, records)
                    print("Downloading", star, r["tries"], flush=True)
                    pending[pool.submit(download, root, star, r)] = star
                if not pending:
                    time.sleep(15)
                    continue
                for job in wait(pending, timeout=20, return_when=FIRST_COMPLETED).done:
                    star = pending.pop(job)
                    r = records[star] = job.result()
                    if r.get("outage"):
                        r["retry_at"] = time.time() + 60
                    print(star, r, flush=True)
                    save_state(root, records)
            heartbeat(root, records, phase)
            if phase != "timed" and any(records[s]["status"] != "downloaded" for s in stars):
                raise RuntimeError(f"{phase} incomplete")


def publish(root, records):
    """Publish an atomic manifest and reconcile it on restart before assigning new IDs."""
    base = root / "batches"
    number = 1
    for path in base.glob("*/stars.csv"):
        previous = int(path.parent.name)
        number = max(number, previous + 1)
        for star in pd.read_csv(path).star:
            if records[star]["batch"] not in (None, previous):
                raise ValueError(f"Conflicting batches for {star}")
            records[star]["batch"] = previous
    rows = [
        dict(
            star=s,
            batch=number,
            original_file=r.get("file"),
            sectors_listed=r["sectors_listed"],
            sectors_downloaded=r["sectors_downloaded"],
            sectors_usable=r["sectors_usable"],
        )
        for s, r in records.items()
        if r["role"] == "hunt" and r["status"] == "done" and r["batch"] is None
    ]
    if rows:
        folder = base / str(number)
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(folder / "stars.tmp", index=False)
        (folder / "stars.tmp").replace(folder / "stars.csv")
        for row in rows:
            records[row["star"]]["batch"] = number
        print("Published batch", number, len(rows), flush=True)
    save_state(root, records)


def write_search(root, star, curve):
    feats = extract_features_from_lightcurve(
        curve,
        verbose=False,
        refine_duration=True,
        use_tls=False,
        mask_eclipses=False,
        include_false_candidates=False,
        label_output_candidates=False,
        confirmed_rows=None,
        search_profile=profile_for_mission("TESS"),
    )
    name = f"{star}_{datetime.now():%Y%m%d}.csv"
    path = root / "extracted" / name
    tmp = path.with_suffix(".tmp.csv")
    save_features(feats, star, str(tmp))
    tmp.replace(path)
    return dict(
        status="done", file=name, rows=len(feats), error=None, finished_at=now().isoformat()
    )


def search(root, star):
    import resource
    import sys

    start = time.monotonic()
    bundle = pd.read_pickle(root / "lightcurves" / f"{star}.pkl")
    result = write_search(root, star, bundle["curve"])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        result,
        search_seconds=round(time.monotonic() - start, 3),
        peak_mb=round(rss / (1024**2 if sys.platform == "darwin" else 1024)),
    )


def verify_pair(reference, split):
    if reference.read_bytes() != split.read_bytes():
        raise ValueError(f"CSV mismatch: {reference} and {split}")


def validate(root):
    from shaula.scripts.extract_and_compare import main

    folder = root / "validation"
    reference = folder / "reference"
    if not (folder / "passed.json").exists():
        main(
            [
                f"TIC {CHECK[3:]}",
                "--mission",
                "TESS",
                "--download-all",
                "--quiet",
                "--out-dir",
                str(reference),
            ]
        )
        curve = pd.read_pickle(root / "lightcurves" / f"{CHECK}.pkl")["curve"]
        result = write_search(folder, CHECK, curve)
        name = result["file"]
        old = max(reference.glob(f"{CHECK}_*.csv"))
        verify_pair(old, folder / "extracted" / name)
        info = dict(reference=old.name, split=name, bytes=old.stat().st_size, rows=result["rows"])
        print("Byte-identical", info, flush=True)
        (folder / "passed.tmp").write_text(json.dumps(info))
        (folder / "passed.tmp").replace(folder / "passed.json")
    info = json.loads((folder / "passed.json").read_text())
    verify_pair(reference / info["reference"], folder / "extracted" / info["split"])


def ready(records, current):
    stars = [r for r in records.values() if r["role"] == "hunt"]
    waiting = sum(r["status"] == "waiting" for r in stars)
    if not waiting and any(r["status"] == "downloaded" for r in stars):
        return False
    done = sum(r["status"] == "done" and r["batch"] is None for r in stars)
    last = max(
        (datetime.fromisoformat(r["downloaded_at"]) for r in stars if r.get("downloaded_at")),
        default=current,
    )
    return batch_ready(last, current, waiting, done)


def run(root, *, timed, workers):
    if not (root / "validation/passed.json").exists():
        raise RuntimeError("Byte validation required before search")
    validate(root)
    records = inventory(root)
    stars = [s for s, r in records.items() if r["role"] == "hunt"]
    phase = "timed-search" if timed else "full"
    if timed:
        stars = stars[:10]
    if any(r["status"] != "downloaded" for r in records.values() if r["role"] == "control"):
        raise RuntimeError("Incomplete control cache")
    pulse = 0
    pending = {}
    start = now()
    with ProcessPoolExecutor(4) as downloads, ProcessPoolExecutor(workers) as searches:
        while True:
            if time.monotonic() >= pulse:
                heartbeat(root, records, phase)
                pulse = time.monotonic() + 120
            if not timed and ready(records, now()):
                publish(root, records)
            active = {s for stage, s in pending.values()}
            todo = [
                s
                for s in stars
                if records[s]["status"] in ("waiting", "downloaded") and s not in active
            ]
            if not pending and not todo:
                break
            if shutil.disk_usage(root).free >= 15e9:
                for stage, pool, limit, status in (
                    ("search", searches, workers, "downloaded"),
                    ("download", downloads, 4, "waiting"),
                ):
                    running = [s for mode, s in pending.values() if mode == stage]
                    for star in todo:
                        if len(running) >= limit:
                            break
                        r = records[star]
                        if r["status"] != status:
                            continue
                        if stage == "search":
                            if (
                                sum(records[s]["sectors_downloaded"] for s in running)
                                + r["sectors_downloaded"]
                                > 190
                                and running
                            ):
                                break
                            r["search_started_at"] = now().isoformat()
                            job = pool.submit(search, root, star)
                        else:
                            if r.get("outage"):
                                if time.time() < r["retry_at"]:
                                    continue
                                if not probe():
                                    r["retry_at"] = time.time() + 60
                                    break
                            r["tries"] += 1
                            r.setdefault("started_at", now().isoformat())
                            job = pool.submit(download, root, star, r)
                        pending[job] = (stage, star)
                        running.append(star)
                        print(now().isoformat(), stage, star, flush=True)
                        save_state(root, records)
            if not pending:
                time.sleep(15)
                continue
            for job in wait(pending, timeout=20, return_when=FIRST_COMPLETED).done:
                stage, star = pending.pop(job)
                r = records[star]
                try:
                    r.update(job.result())
                except Exception as exc:
                    failure(r, exc, stage)
                if r.get("outage"):
                    r["retry_at"] = time.time() + 60
                save_state(root, records)
                print(now().isoformat(), star, r, flush=True)
    heartbeat(root, records, phase)
    if timed:
        first = min(datetime.fromisoformat(records[s]["started_at"]) for s in stars)
        last = max(datetime.fromisoformat(records[s]["downloaded_at"]) for s in stars)
        summary = dict(
            download_seconds=(last - first).total_seconds(),
            search_seconds=(now() - start).total_seconds(),
            workers=workers,
        )
        print("Timings", summary, flush=True)
        (root / "timings.json").write_text(json.dumps(summary))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["initial", "validate", "timed", "full"])
    parser.add_argument("--workers", type=int, choices=range(1, 12), default=10)
    args = parser.parse_args()
    if args.phase == "initial":
        initial_downloads(ROOT)
    elif args.phase == "validate":
        validate(ROOT)
    else:
        run(ROOT, timed=args.phase == "timed", workers=args.workers)
