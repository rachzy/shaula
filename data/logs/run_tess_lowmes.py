"""Normal and inverted passes over the TESS low-MES pull (Fang, 2026-12-15, Request 2).

Usage, from the repo root: uv run python data/logs/run_tess_lowmes.py all --workers 3
One list (data/targets/tess_lowmes.csv), default product (every star has 2-min SPOC), all
sectors stitched, into data/extracted/tess-lowmes-20261215/. Progress: data/logs/tess_lowmes.status.

Resumable: a star with a CSV in the output folder is skipped, so rerun the same command after a
cut (a cloud container restart, a reboot). Each pass runs twice, the second time only for failures.
Every star is a confirmed host with no FP TOI, so no fp_subtype pass is needed.
"""
import argparse
from datetime import datetime
from pathlib import Path

from shaula.scripts import extract_multiple_stars as m

ROOT = Path(__file__).resolve().parents[2]
LISTS = ["all"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=LISTS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-inverted", action="store_true")
    args = p.parse_args()
    stars = m.load_targets(ROOT / "data" / "targets" / "tess_lowmes.csv")
    out = ROOT / "data" / "extracted" / "tess-lowmes-20261215"
    extra = ["--download-all"]
    status = ROOT / "data" / "logs" / "tess_lowmes.status"

    def note(text: str) -> None:
        with status.open("a") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} {text}\n")
        print(text, flush=True)

    note(f"{args.which} start, {len(stars)} stars, {args.workers} workers")
    failed = []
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
            note(
                f"{name} attempt {attempt}: ok {len(ok)}, skipped {len(skipped)}, "
                f"failed {len(failed)} {sorted(failed)}"
            )
            if not failed:
                break
    note(f"{args.which} done" + (f" ({len(failed)} failed in the last pass)" if failed else ""))


if __name__ == "__main__":
    main()
