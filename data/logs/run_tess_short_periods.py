"""Re-extract the TESS files a period below 0.5 d can change (Henrique, 2026-12-25).

Usage, from the repo root: uv run python data/logs/run_tess_short_periods.py --workers 11
Reads data/targets/tess_short_periods_20261225/targets.csv (`inverted`: which pass of the star
is re-run) and writes to data/extracted/tess-short-periods-20261225/. The older batches stay as they
are; superseded.csv, next to that list, names the file each new one replaces. The list has every
saved file the fix might change; the 17 it did not change were left out of the batch.
Resumable: a star with a CSV in the output folder is skipped. Rejected peaks are not written.
"""
import argparse
from pathlib import Path

import pandas as pd
from shaula.holdout import holdout_stars, star_key
from shaula.scripts import extract_multiple_stars as m

ROOT = Path(__file__).resolve().parents[2]
TARGETS = ROOT / "data" / "targets" / "tess_short_periods_20261225" / "targets.csv"
OUT = ROOT / "data" / "extracted" / "tess-short-periods-20261225"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    stars = m.load_targets(TARGETS)
    inverted = pd.read_csv(TARGETS)["inverted"].astype(bool).tolist()
    held = holdout_stars()
    if not held or any(star_key(star.name) in held for star in stars):
        p.error("Missing holdout list or held-out target")
    for invert in (False, True):
        for _attempt in (1, 2):
            ok, skipped, failed = m.run_batch(
                [star for star, flag in zip(stars, inverted, strict=True) if flag == invert],
                include_false_candidates=False,
                label_output_candidates=True,
                out_dir=OUT,
                confirmed_dir=m.CONFIRMED_DIR,
                workers=args.workers,
                invert=invert,
                extra_args=["--download-all"],
            )
            counts = f"ok {len(ok)}, skipped {len(skipped)}, failed {sorted(failed)}"
            print(f"inverted={invert}: {counts}", flush=True)
            if not failed:
                break
    print("RE-EXTRACTION FINISHED", flush=True)


if __name__ == "__main__":
    main()
