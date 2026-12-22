"""Normal and inverted passes over one fold of the TESS gate-3 pull (Fang, 2026-12-18).

Usage, from the repo root: uv run python data/logs/run_tess_gate3.py fold1 --workers 4
Use topup instead of fold1 for tess_gate3_topup.csv and tess-gate3-topup-20261221.
Lists data/targets/tess_gate3_fold<N>.csv (N = 1..4, balanced by estimated run time), default
product (2-min SPOC, else TESS-SPOC, else QLP), all sectors stitched, into
data/extracted/tess-gate3-20261218/. Progress: data/logs/tess_gate3_<fold>.status.

Resumable: a star with a CSV in the output folder is skipped, so rerun the same command after a
cut (a cloud container restart, a reboot). Each pass runs twice, the second time only for failures.
Rejected peaks are not written (--no-include-false-candidates), as in every earlier TESS batch.
"""
import argparse
from datetime import datetime
from pathlib import Path

from shaula.holdout import holdout_stars, star_key
from shaula.scripts import extract_multiple_stars as m

ROOT = Path(__file__).resolve().parents[2]
LISTS = [f"fold{i}" for i in range(1, 5)] + ["topup"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=LISTS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-inverted", action="store_true")
    p.add_argument("--only-inverted", action="store_true")
    args = p.parse_args()
    stars = m.load_targets(ROOT / "data" / "targets" / f"tess_gate3_{args.which}.csv")
    batch = "tess-gate3-20261218"
    if args.which == "topup":
        batch = "tess-gate3-topup-20261221"
        held = holdout_stars()
        if not held or any(star_key(star.name) in held for star in stars):
            p.error("Missing holdout list or held-out top-up target")
    out = ROOT / "data" / "extracted" / batch
    status = ROOT / "data" / "logs" / f"tess_gate3_{args.which}.status"

    def note(text: str) -> None:
        with status.open("a") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} {text}\n")
        print(text, flush=True)

    passes = [True] if args.only_inverted else [False] if args.skip_inverted else [False, True]
    note(f"{args.which} start, {len(stars)} stars, {args.workers} workers")
    failed = []
    for invert in passes:
        name = "inverted" if invert else "normal"
        for attempt in (1, 2):
            ok, skipped, failed = m.run_batch(
                stars,
                include_false_candidates=False,
                label_output_candidates=True,
                out_dir=out,
                confirmed_dir=m.CONFIRMED_DIR,
                workers=args.workers,
                invert=invert,
                extra_args=["--download-all"],
            )
            note(
                f"{name} attempt {attempt}: ok {len(ok)}, skipped {len(skipped)}, "
                f"failed {len(failed)} {sorted(failed)}"
            )
            if not failed:
                break
    note(f"{args.which} done" + (f" ({len(failed)} failed in the last pass)" if failed else ""))


if __name__ == "__main__":
    main()
