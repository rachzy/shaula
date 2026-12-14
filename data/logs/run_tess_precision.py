"""Normal and inverted passes over one fold of the TESS precision pull (Fang, 2026-12-13).

Usage, from the repo root on claude/project-thread-3w6cm2 (it has PR #37's depth fix):
    uv run python data/logs/run_tess_precision.py fold1 --workers 4
Lists: fold1..fold6 on the default product (2-min SPOC, else TESS-SPOC, else QLP), stitched,
into data/extracted/tess-precision-20261213/; ffi (2-min planet hosts on their TESS-SPOC FFI
light curves, --author TESS-SPOC) into data/extracted/tess-precision-20261213-ffi/.
Progress: data/logs/tess_precision_<list>.status.

Resumable: a star with a CSV in the output folder is skipped, so rerun the same command after a
cut (a cloud container restart, a reboot). Each pass runs twice, the second time only for failures.
When both passes are done, fp_subtype / fp_subtype_strength are written into the fold's CSVs
(shaula.scripts.add_fp_subtype; harmless to repeat).
"""
import argparse
from datetime import datetime
from pathlib import Path

from shaula.scripts import add_fp_subtype
from shaula.scripts import extract_multiple_stars as m

ROOT = Path(__file__).resolve().parents[2]
LISTS = [f"fold{i}" for i in range(1, 7)] + ["ffi"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=LISTS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-inverted", action="store_true")
    args = p.parse_args()
    stars = m.load_targets(ROOT / "data" / "targets" / f"tess_precision_{args.which}.csv")
    out = ROOT / "data" / "extracted" / (
        "tess-precision-20261213" + ("-ffi" if args.which == "ffi" else "")
    )
    extra = ["--download-all"] + (["--author", "TESS-SPOC"] if args.which == "ffi" else [])
    status = ROOT / "data" / "logs" / f"tess_precision_{args.which}.status"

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
    add_fp_subtype.main([str(out)])
    note(f"{args.which} done" + (f" ({len(failed)} failed in the last pass)" if failed else ""))


if __name__ == "__main__":
    main()
