"""Normal pass over the sealed TESS blind set (gate 4), same settings as run_tess_precision.py.

Usage, from the repo root: uv run python data/blind/tess-blind-20261225/run_blind.py --workers 12
Default product (2-min SPOC, else TESS-SPOC, else QLP), all sectors stitched, no false candidates,
labelled against each star's blind TOI table. No inverted pass. Resumable: done stars are skipped.
Then fp_subtype and the TIC neighbour columns (both harmless to repeat). Progress: <out>/../run.status.
"""
import argparse
from datetime import datetime
from pathlib import Path

from shaula.scripts import add_fp_subtype, add_neighbour_depth
from shaula.scripts import extract_multiple_stars as m

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--targets", default=str(HERE / "targets_blind.csv"))
    p.add_argument("--out", default=str(HERE / "extracted"))
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    stars = m.load_targets(Path(args.targets))
    if args.limit:
        stars = stars[: args.limit]
    out = Path(args.out)
    status = out.parent / ("run.status" if out.name == "extracted" else f"{out.name}.status")

    def note(text: str) -> None:
        with status.open("a") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} {text}\n")
        print(text, flush=True)

    note(f"start, {len(stars)} stars, {args.workers} workers")
    failed = []
    for attempt in (1, 2):
        ok, skipped, failed = m.run_batch(
            stars,
            include_false_candidates=False,
            label_output_candidates=True,
            out_dir=out,
            confirmed_dir=m.CONFIRMED_DIR,
            workers=args.workers,
            invert=False,
            extra_args=["--download-all"],
        )
        note(f"normal attempt {attempt}: ok {len(ok)}, skipped {len(skipped)}, "
             f"failed {len(failed)} {sorted(failed)}")
        if not failed:
            break
    add_fp_subtype.main([str(out)])
    note("fp_subtype written")
    add_neighbour_depth.main([str(out), "--cache-dir", str(HERE / "neighbours")])
    note("neighbour columns written")
    note("done" + (f" ({len(failed)} failed in the last pass)" if failed else ""))


if __name__ == "__main__":
    main()
