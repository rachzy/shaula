"""Measure Exoplanet Watch ground nights at each planet's known ephemeris.

Reads the catalogue (``exoplanet_watch_results.json``) and night files laid out
by ``python -m shaula.scripts.fetch_epw``; nothing is downloaded here.

    shaula-extract-epw --catalogue DIR/exoplanet_watch_results.json \\
        --data-dir DIR --out-dir OUT [--targets wasp-2_b ...]

Writes, under ``OUT``:

- ``nights.csv``: ``ground.night_quality`` for every ground night found, with
  the target and the night file's SHA-256;
- ``targets/<target>_<YYYYMMDD>.csv``: one row per target that has at least
  one qualifying night, measured on its qualifying nights stitched together;
- ``noise/<target>-<night>_<YYYYMMDD>.csv``: one row per noise-only night,
  measured on that night alone;
- ``index.csv``: which row file came from which target and nights.

Row files hold only feature columns, like any other extraction; what they
are (target or noise night) lives in ``index.csv``.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..ground import (
    epw_targets,
    extract_at_ephemeris,
    night_path,
    night_quality,
    read_epw_night,
)
from ..save import save_features


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(catalogue, data_dir, out_dir, targets=None, stamp=None):
    """Extract every selected target; return the ``index.csv`` rows."""
    stamp = stamp or datetime.now().strftime("%Y%m%d")
    out_dir = Path(out_dir)
    wanted = set(targets or [])
    quality_rows, index_rows = [], []
    for target in epw_targets(catalogue):
        if wanted and target.identifier not in wanted:
            continue
        nights = {}
        for night_id in target.ground_nights:
            path = night_path(data_dir, target.identifier, night_id)
            if not path.exists():
                continue
            try:
                night = read_epw_night(path, identifier=night_id)
            except ValueError as error:
                print(f"skip {path}: {error}")
                continue
            quality = night_quality(night, target.ephemeris)
            quality_rows.append({"target": target.identifier, **quality, "sha256": _sha256(path)})
            nights[night_id] = (night, quality["role"])

        qualifying = [n for n, role in nights.values() if role == "qualifying"]
        if qualifying:
            row = extract_at_ephemeris(qualifying, target.ephemeris, target.star)
            out = out_dir / "targets" / f"{target.identifier}_{stamp}.csv"
            save_features([row], target.identifier, str(out))
            index_rows.append(
                {
                    "file": str(out.relative_to(out_dir)),
                    "kind": "target",
                    "target": target.identifier,
                    "name": target.name,
                    "nights": " ".join(n.identifier for n in qualifying),
                }
            )
        for night, role in nights.values():
            if role != "noise":
                continue
            row = extract_at_ephemeris([night], target.ephemeris, target.star)
            stem = f"{target.identifier}-{night.identifier}"
            out = out_dir / "noise" / f"{stem}_{stamp}.csv"
            save_features([row], stem, str(out))
            index_rows.append(
                {
                    "file": str(out.relative_to(out_dir)),
                    "kind": "noise",
                    "target": target.identifier,
                    "name": target.name,
                    "nights": night.identifier,
                }
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(quality_rows).to_csv(out_dir / "nights.csv", index=False)
    pd.DataFrame(index_rows, columns=["file", "kind", "target", "name", "nights"]).to_csv(
        out_dir / "index.csv", index=False
    )
    return index_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalogue", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--targets", nargs="*", help="catalogue identifiers")
    args = parser.parse_args(argv)
    rows = run(args.catalogue, args.data_dir, args.out_dir, args.targets)
    print(f"wrote {len(rows)} row file(s) to {args.out_dir}")


if __name__ == "__main__":
    main()
