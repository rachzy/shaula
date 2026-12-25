"""Stage normal outputs with a separate, withheld archive check for grading audits."""

import csv
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from shaula.scripts import add_archive_planets as archive
from shaula.utils.neighbours import NEIGHBOUR_COLUMNS

ROOT = Path(__file__).resolve().parent


def main():
    targets = pd.read_csv(ROOT / "targets_blind.csv")
    groups = dict(zip(targets.target.str.replace(" ", ""), targets.group, strict=True))
    planets = archive.planets_by_tic(pd.read_csv(ROOT / "archive_hosts.csv"))
    files = sorted((ROOT / "extracted").glob("TIC*.csv"))
    assert len(files) == len(groups) == 150
    assert {p.name.split("_")[0] for p in files} == set(groups)
    stage = ROOT / "staged" / ROOT.name
    stage.mkdir(parents=True, exist_ok=True)
    for path in files:
        assert "_inverted_" not in path.name
        star = path.name.split("_")[0]
        dest = stage / path.name
        if not path.read_bytes().strip():
            shutil.copyfile(path, dest)
            continue
        with path.open(newline="") as f:
            header, *rows = csv.reader(f)
        if not rows:
            shutil.copyfile(path, dest)
            continue
        assert {"fp_subtype", "fp_subtype_strength", *NEIGHBOUR_COLUMNS} <= set(header)
        status = ["not_applicable"] * len(rows)
        if groups[star] == "confirmed_host":
            tic = int(star[3:])
            for i, row in enumerate(rows):
                if row[header.index("fp_source")] == archive.FP_SOURCE_UNMATCHED:
                    status[i] = "no_match" if tic in planets else "no_archive_entry"
            # Run Shaula's exact period and epoch test on a scratch copy only.
            with TemporaryDirectory() as tmp:
                scratch = Path(tmp) / path.name
                shutil.copyfile(path, scratch)
                for record in archive.relabel_csv(scratch, planets.get(tic)):
                    i = record["row"]
                    assert status[i] == "no_match"
                    status[i] = "match:" + record["matched_target"]
        with dest.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow([*header, "archive_planet_check"])
            for row, result in zip(rows, status, strict=True):
                writer.writerow([*row, result])
        with dest.open(newline="") as f:
            assert [r[:-1] for r in csv.reader(f)] == [header, *rows]


if __name__ == "__main__":
    main()
