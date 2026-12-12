"""Normal and inverted passes over one list of the TESS recall pull (2026-11-28).

Usage, from the repo root on feature/tess-lightcurves (after the toi:fp and blend-feature PRs):
    uv run python data/logs/run_tess_recall.py fold1 --workers 4
Lists: fold1..fold4 (default product), ffi (2-min hosts on their TESS-SPOC FFI light curves),
rerun28 (multi-planet hosts of tess-train-20261110, re-extracted on current code).

Resumable: a star with a CSV in the output folder is skipped, so rerun the same command after a
cut (a cloud container restart, a reboot). Each pass runs twice, the second time only for failures.
"""
import argparse
from datetime import datetime
from pathlib import Path

from shaula.scripts import extract_multiple_stars as m

ROOT = Path(__file__).resolve().parents[2]
LISTS = [f"fold{i}" for i in range(1, 5)] + ["ffi", "rerun28"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=LISTS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-inverted", action="store_true")
    args = p.parse_args()
    out = ROOT / "data" / "extracted" / (
        "tess-recall-20261128" if args.which.startswith("fold") else f"tess-recall-20261128-{args.which}"
    )
    stars = m.load_targets(ROOT / "data" / "targets" / f"tess_recall_{args.which}.csv")
    extra = ["--download-all"] + (["--author", "TESS-SPOC"] if args.which == "ffi" else [])
    status = ROOT / "data" / "logs" / f"tess_recall_{args.which}.status"

    def note(text: str) -> None:
        with status.open("a") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} {text}\n")
        print(text, flush=True)

    note(f"{args.which} start, {len(stars)} stars, {args.workers} workers")
    for invert in ([False] if args.skip_inverted else [False, True]):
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
                extra_args=extra,
            )
            note(f"{name} attempt {attempt}: ok {len(ok)}, skipped {len(skipped)}, failed {len(failed)} {sorted(failed)}")
            if not failed:
                break
    note(f"{args.which} done")


if __name__ == "__main__":
    main()
