"""Inverted pass of the low-MES pull alone, run beside the normal pass to use idle cores.

Usage, from the repo root: uv run python data/logs/run_tess_lowmes_inverted.py --workers 2
Resumable like run_tess_lowmes.py; stars with an inverted CSV are skipped.
"""
import argparse
from pathlib import Path

from shaula.scripts import extract_multiple_stars as m

ROOT = Path(__file__).resolve().parents[2]

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    stars = m.load_targets(ROOT / "data" / "targets" / "tess_lowmes.csv")
    for attempt in (1, 2):
        ok, skipped, failed = m.run_batch(
            stars,
            include_false_candidates=False,
            label_output_candidates=True,
            out_dir=ROOT / "data" / "extracted" / "tess-lowmes-20261215",
            confirmed_dir=m.CONFIRMED_DIR,
            workers=args.workers,
            invert=True,
            extra_args=["--download-all"],
        )
        print(
            f"inverted attempt {attempt}: ok {len(ok)}, skipped {len(skipped)}, "
            f"failed {sorted(failed)}"
        )
        if not failed:
            break


if __name__ == "__main__":
    main()
