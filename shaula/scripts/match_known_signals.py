"""Compare every batch row independently against the saved hunt catalogues."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.time import Time

from shaula.utils.compare_extracted_confirmed import (
    PERIOD_MATCH_TOLERANCE,
    _alias_ratios,
)
from shaula.utils.ephemeris import harmonic_epoch_residual, mission_time

RATIOS = _alias_ratios()
ROOT = Path("data/hunt/hunt-20261227")
DATE = "20261227"


@dataclass(frozen=True)
class Match:
    kind: str = "none"
    reference: str = ""
    ratio: str = ""
    gap_hours: float | None = None
    sep_arcsec: float | None = None
    error_hours: float | None = None


def number(value, fallback=math.nan):
    if value is None or pd.isna(value) or value == "":
        return fallback
    return float(value)


# VSX pulsation classes. Do not interpret a maximum of light as a transit epoch.
PULSATION_TYPES = {
    "RR",
    "RRAB",
    "RRC",
    "RRD",
    "RRL",
    "CEP",
    "CEP(B)",
    "DCEP",
    "DCEPS",
    "CWA",
    "CWB",
    "CW",
    "ACEP",
    "BLHER",
    "WVIR",
    "DSCT",
    "DSCTC",
    "GDOR",
    "SXPHE",
    "HADS",
    "BCEP",
    "BCEPS",
    "SPB",
    "ROAP",
    "PULS",
    "M",
    "SR",
    "SRA",
    "SRB",
    "SRC",
    "SRD",
    "SRS",
    "RV",
    "RVA",
    "RVB",
    "ZZ",
    "ZZA",
    "ZZB",
    "ZZO",
    "PVSG",
    "ACYG",
}
VARIABLE_PERIOD_TOLERANCE = 0.0005


def match_row(row: Mapping, references: pd.DataFrame) -> Match:
    """Prefer definite matches, then the closest eclipse, without consuming references."""
    period = number(row["period_days"])
    epoch = mission_time(number(row["t0"]), "TESS")
    duration = number(row.get("duration_hours"), 24 * number(row.get("duration_days"), 0))
    matches = []
    for ref in references.itertuples(index=False):
        binary = ref.kind == "binary"
        variable = ref.kind == "variable"
        tolerance = VARIABLE_PERIOD_TOLERANCE if variable else PERIOD_MATCH_TOLERANCE
        p = number(ref.period_days)
        if not 0 < p < math.inf or ref.sep_arcsec > (120 if binary or variable else 42):
            continue
        ratio = next(
            (r for r in RATIOS if abs(period - p * float(r)) / (p * float(r)) <= tolerance),
            None,
        )
        if ratio is None:
            continue
        if variable:
            classes = re.split(r"[|+/ ]", str(getattr(ref, "variable_type", "")).upper())
            pulsates = any(c.rstrip(":") in PULSATION_TYPES for c in classes)
            matches.append(
                Match(
                    "known" if pulsates else "possible",
                    ref.reference,
                    str(ratio),
                    sep_arcsec=ref.sep_arcsec,
                )
            )
            continue
        t0 = mission_time(number(ref.t0), "TESS")
        t14 = number(getattr(ref, "duration_hours", None), 0)
        limit = max(1.0, t14 if t14 > 0 else duration)
        dp = number(getattr(ref, "period_err", None), 0)
        dt = number(getattr(ref, "epoch_err", None), 0)
        events = [(t0, dt)]
        if binary:
            other = number(getattr(ref, "secondary", None), t0 + p / 2)
            events.append((other, number(getattr(ref, "secondary_err", None), dt)))
        for event, err in events:
            gap = 24 * abs(harmonic_epoch_residual(epoch, event, p, ratio.denominator))
            uncertainty = 24 * math.hypot(err, dp * (epoch - event) / p)
            certain = gap <= limit and uncertainty <= limit
            matches.append(
                Match(
                    "known" if certain else "possible",
                    ref.reference,
                    str(ratio),
                    gap if math.isfinite(gap) else None,
                    ref.sep_arcsec,
                    uncertainty if math.isfinite(uncertainty) else None,
                )
            )
    return min(
        matches,
        key=lambda m: (
            m.kind != "known",
            math.inf if m.gap_hours is None else m.gap_hours,
            m.sep_arcsec,
        ),
        default=Match(),
    )


def tce_flag(row, refs, covered):
    if match_row(row, refs).kind == "known":
        return "yes"
    return "no" if covered else "unchecked"


def catalogue_rows(source, f):
    """Convert source epochs to BTJD, period and epoch uncertainties to days."""

    def make(ids, period, t0, dp=math.nan, dt=math.nan, duration=math.nan, **extra):
        return pd.DataFrame(
            dict(
                reference=source + ":" + ids.astype(str),
                period_days=period,
                t0=t0,
                period_err=dp,
                epoch_err=dt,
                duration_hours=duration,
                **extra,
            )
        )

    if source in ("toi", "ps"):

        def error(key):
            return f[[key + "err1", key + "err2"]].abs().max(axis=1)

        return make(
            f["toi" if source == "toi" else "pl_name"],
            f.pl_orbper,
            f.pl_tranmid - 2457000,
            error("pl_orbper"),
            error("pl_tranmid"),
            f["pl_trandurh" if source == "toi" else "pl_trandur"],
        )
    if source == "ctoi":
        return make(
            f.CTOI,
            f["Period (days)"],
            f["Transit Epoch (BJD)"] - 2457000,
            f["Period (days) Error"],
            f["Transit Epoch (BJD) err"],
            f["Duration (hrs)"],
        )
    if source == "tesseb":
        return make(f.tic_id, f.period, f.bjd0, f.period_uncert, f.bjd0_uncert)
    if source == "vsx":
        # HJD at the precision of the one-hour timing floor.
        return make(f.OID, f.Period, f.Epoch - 2457000, variable_type=f.Type)
    if source == "gaia":
        # DR3 vari_eclipsing_binary reference_time is JD(TCB) - 2455197.5.
        base = Time(f.TimeRef.to_numpy(), 2455197.5, format="jd", scale="tcb").tdb.jd - 2457000
        p = (1 - 1.550519768e-8) / f.Freq  # IAU TCB to TDB scale factor
        return make(
            f.Source,
            p,
            base + p * f.PhaseE1,
            p * f.e_Freq / f.Freq,
            p * f.e_PhaseE1,
            24 * p * f.DurE1 if "DurE1" in f else None,
            secondary=base + p * f.PhaseE2,
            secondary_err=p * f.e_PhaseE2,
        )
    if source == "tce":
        return make(
            f.tceid,
            f.tce_period,
            f.tce_time0bt,
            f.tce_period_err,
            f.tce_time0bt_err,
            f.tce_duration,
        ).assign(kind="tce", sep_arcsec=0.0, tic_id=f.ticid)
    raise ValueError(source)


def write_table(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def split_star(path, batch, refs, tces, covered, expected_rows=None):
    """Preserve the exact extracted field strings and zero-based row numbers."""
    keep, aside, matches, links = [], [], [], []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        for index, row in enumerate(reader):
            key = dict(original_file=path.name, original_row=index)
            match = match_row(row, refs)
            matches.append(dict(**key, **asdict(match), tess_tce=tce_flag(row, tces, covered)))
            if match.kind == "known":
                aside.append(row)
            else:
                links.append(
                    dict(
                        survivor_file=path.name,
                        survivor_row=len(keep),
                        **key,
                        period_days=row["period_days"],
                        t0=row["t0"],
                    )
                )
                keep.append(row)
    if expected_rows is not None and len(matches) != expected_rows:
        raise ValueError(f"{path.name}: expected {expected_rows} rows, found {len(matches)}")
    for folder, rows in (("survivors", keep), ("set_aside", aside)):
        output = batch / folder / path.name
        if rows:
            write_table(output, columns, rows)
        elif output.exists():
            output.unlink()
    return matches, links


def covered_sectors(files):
    """Only single-sector searches establish coverage, even for the s0030 label typo."""
    sectors = set()
    for name in files:
        match = re.search(r"-s(\d+)-s(\d+)_", name)
        if match and int(match[1]) == int(match[2]):
            sectors.add(int(match[1]))
    return sectors


def nearby(refs, tic, position, j2000):
    coords = SkyCoord(refs.ra, refs.dec, unit="deg")
    sep = coords.separation(SkyCoord(*position, unit="deg")).arcsec
    vsx = (refs.source == "vsx").to_numpy()
    sep[vsx] = coords[vsx].separation(SkyCoord(*j2000, unit="deg")).arcsec
    sep[refs.tic_id == tic] = 0.0
    inside = sep <= 120
    return refs.loc[inside].assign(sep_arcsec=sep[inside])


def load_references(cat):
    """Use the coordinates propagated at selection, in each source's saved row order."""
    known = pd.read_csv(cat / f"known-{DATE}.csv")
    tables = []
    for source, positions in known.groupby("source", sort=False):
        name = source + "-field" if source in ("gaia", "vsx") else source
        cols = None
        if source == "ps":
            cols = [
                "pl_name",
                "pl_orbper",
                "pl_tranmid",
                "pl_trandur",
                "pl_orbpererr1",
                "pl_orbpererr2",
                "pl_tranmiderr1",
                "pl_tranmiderr2",
            ]
        raw = pd.read_csv(
            cat / f"{name}-{DATE}.csv", usecols=cols, low_memory=False, dtype={"Source": str}
        )
        if len(raw) != len(positions):
            raise ValueError(f"{source} catalogue changed since selection")
        data = catalogue_rows(source, raw)
        tables.append(pd.concat([positions.reset_index(drop=True), data], axis=1))
    return pd.concat(tables, ignore_index=True)


def run_batch(root, number):
    batch = root / "batches" / str(number)
    stars = pd.read_csv(batch / "stars.csv")
    ids = stars.star.str.removeprefix("TIC").astype(int)
    records = json.loads((root / "stars.json").read_text())
    cat = root / "catalogues"
    pool = pd.read_csv(root / "pool.csv").set_index("tic_id")
    tic = pd.read_csv(cat / f"tic-{DATE}.csv", usecols=["tic_id", "ra", "dec"]).set_index("tic_id")
    refs = load_references(cat)
    tce_file = cat / f"tce-{DATE}.csv"
    tces = pd.DataFrame(columns=["tic_id"])
    sectors = set()
    if tce_file.exists():
        raw = pd.read_csv(tce_file)
        sectors = covered_sectors(raw.file.unique())
        tces = catalogue_rows("tce", raw[raw.ticid.isin(ids)])
    matches, links = [], []
    for star, tid in zip(stars.itertuples(), ids, strict=True):
        pos = pool.loc[tid, ["ra", "dec"]]
        orig = tic.loc[tid, ["ra", "dec"]]
        local = nearby(refs, tid, tuple(pos), tuple(orig))
        observed = set(records[star.star]["sector_ids"])
        rows, kept = split_star(
            root / "extracted" / star.original_file,
            batch,
            local,
            tces[tces.tic_id == tid],
            bool(observed) and observed <= sectors,
            records[star.star]["rows"],
        )
        matches.extend(rows)
        links.extend(kept)
    for folder, expected in (("survivors", len(links)), ("set_aside", len(matches) - len(links))):
        directory = batch / folder
        directory.mkdir(exist_ok=True)
        actual = 0
        for path in directory.glob("*.csv"):
            with path.open(newline="") as stream:
                actual += sum(1 for _ in csv.DictReader(stream))
        if actual != expected:
            raise ValueError(f"{folder}: expected {expected} rows, got {actual}")
    write_table(
        batch / "matches.csv",
        ["original_file", "original_row", *asdict(Match()), "tess_tce"],
        matches,
    )
    write_table(
        batch / "row_links.csv",
        ["survivor_file", "survivor_row", "original_file", "original_row", "period_days", "t0"],
        links,
    )
    print(
        f"{len(stars)} stars, {len(matches)} extracted, {len(links)} survivors, "
        f"{len(matches) - len(links)} set aside"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=int)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run_batch(args.root, args.batch)
