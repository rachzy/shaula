"""Fetch only the registered fine-cadence sectors into an external cache."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from shaula.scripts.ground_inventory import ROOT, sources

session = requests.Session()


def read_product(cache, r):
    import lightkurve as lk

    name = r.dataURL.split("/")[-1]
    assert name.endswith(("lc.fits",)) and r.t_exptime in (120, 200)
    kind = "TESS" if r.provenance_name == "SPOC" else "HLSP"
    path = Path.home() / ".cache/lightkurve/mastDownload" / kind / r.obs_id / name
    if not path.exists():
        path = cache / name
    cached = path.exists()
    for attempt in range(4):
        try:
            if not path.exists():
                resp = session.get(
                    "https://mast.stsci.edu/api/v0.1/Download/file",
                    params={"uri": r.dataURL},
                    timeout=(12, 60),
                )
                resp.raise_for_status()
                if not resp.content.startswith(b"SIMPLE") or len(resp.content) % 2880:
                    raise ValueError("invalid FITS")
                tmp = path.with_suffix(".part")
                tmp.write_bytes(resp.content)
                tmp.replace(path)
            curve = lk.read(str(path))
            sec = np.nanmedian(np.diff(curve.time.value)) * 86400
            if (
                int(curve.meta["TICID"]) != int(r.star[3:])
                or int(curve.meta["SECTOR"]) != r.sequence_number
                or abs(sec - r.t_exptime) > 0.25
                or not np.isfinite(sec)
            ):
                raise ValueError((r.star, sec, r.sequence_number))
            return curve, path.stat().st_size, cached
        except Exception as exc:
            print("retry", name, repr(exc)[:180], flush=True)
            if attempt == 3 or path.exists():
                raise
            time.sleep(2**attempt)


def fetch(task):
    cache, star, group = task
    out = cache / (star + ".npz")
    if out.exists():
        return True
    start = time.monotonic()
    try:
        import lightkurve as lk

        curves, sizes, hits = zip(
            *(read_product(cache, r) for r in group.itertuples()), strict=True
        )
        lc = (
            lk.LightCurveCollection(list(curves))
            .stitch()
            .remove_nans()
            .normalize()
            .remove_outliers(sigma_upper=5, sigma_lower=np.inf)
        )
        tmp = out.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            time=lc.time.value,
            flux=lc.flux.value,
            stellar=[float(lc.meta.get(k) or np.nan) for k in ["TEFF", "LOGG", "RADIUS"]],
            seconds=time.monotonic() - start,
            author=group.provenance_name.iloc[0],
            cached=sum(hits),
            products=len(curves),
            fits_bytes=sum(sizes),
        )
        tmp.replace(out)
        print("done", star, len(curves), sum(hits), flush=True)
        return True
    except Exception as exc:
        print("failed", star, repr(exc)[:300], flush=True)
        return False


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    cache.mkdir(exist_ok=True, parents=True)
    frame = pd.read_csv(ROOT / "products.csv")
    if set(frame.star) - set(sources().star):
        raise ValueError("ineligible star")
    with ProcessPoolExecutor(13) as pool:
        ok = list(pool.map(fetch, [(cache, s, g) for s, g in frame.groupby("star")]))
    print("complete", sum(ok), len(ok))
    sys.exit(not all(ok))
