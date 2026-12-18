"""Download the Exoplanet Watch catalogue and its ground-based night files.

    python -m shaula.scripts.fetch_epw DIR [--targets wasp-2_b ...] [--workers 6]

Writes ``DIR/exoplanet_watch_results.json`` and, per target,
``DIR/<target>/data_<night>_<target>.json`` (``ground.night_path``). Only
AAVSO (ground) nights are fetched; files already present are kept, so a rerun
only fills gaps. Pass ``--catalogue`` to reuse a saved catalogue instead of
downloading the current one.
"""

from __future__ import annotations

import argparse
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..ground import epw_targets, night_path

BASE_URL = "https://epw.ipac.caltech.edu/results/datasets"
CATALOGUE_NAME = "exoplanet_watch_results.json"
TIMEOUT_SECONDS = 60
ATTEMPTS = 3


def _download(url: str, path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
                partial = path.with_suffix(path.suffix + ".part")
                with open(partial, "wb") as handle:
                    shutil.copyfileobj(response, handle)
                partial.replace(path)
                return True
        except OSError as error:
            if attempt == ATTEMPTS - 1:
                print(f"failed {url}: {error}")
                return False
            time.sleep(5.0 * (attempt + 1))
    return False


def fetch(data_dir, targets=None, catalogue=None, workers=6) -> int:
    """Fetch the catalogue (unless given) and missing nights; return failures."""
    data_dir = Path(data_dir)
    catalogue_path = Path(catalogue) if catalogue else data_dir / CATALOGUE_NAME
    if catalogue is None and not _download(f"{BASE_URL}/{CATALOGUE_NAME}", catalogue_path):
        return 1
    wanted = set(targets or [])
    jobs = []
    for target in epw_targets(catalogue_path):
        if wanted and target.identifier not in wanted:
            continue
        for night in target.ground_nights:
            path = night_path(data_dir, target.identifier, night)
            if not path.exists():
                jobs.append((f"{BASE_URL}/{target.identifier}/{path.name}", path))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(lambda job: _download(*job), jobs))
    failed = results.count(False)
    print(f"fetched {len(jobs) - failed} night file(s), {failed} failed")
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir")
    parser.add_argument("--targets", nargs="*")
    parser.add_argument("--catalogue", help="use this saved catalogue")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    raise SystemExit(1 if fetch(args.data_dir, args.targets, args.catalogue, args.workers) else 0)


if __name__ == "__main__":
    main()
