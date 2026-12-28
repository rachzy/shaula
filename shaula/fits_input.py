"""Bounded reader for a single mission light curve."""

from dataclasses import dataclass
from pathlib import Path

import lightkurve as lk
import numpy as np
from astropy.io import fits
from lightkurve.utils import KeplerQualityFlags, TessQualityFlags

from .api import MISSION_CATALOGS, ResolvedTarget, canonical_mission
from .detrend_and_period import search_baseline_days
from .download_and_clean import clean_lightcurve
from .extract_feats import MIN_SEARCH_POINTS
from .search_profile import profile_for_mission


class FitsError(ValueError):
    """A validation failure with a safe, stable reason code."""

    def __init__(self, step, code):
        super().__init__(code)
        self.step = step
        self.code = code


@dataclass(frozen=True)
class FitsInfo:
    target: ResolvedTarget
    mission: str
    observation: str
    span_days: float
    points: int


def _table(hdus, size):
    for index in range(1, 9):
        try:
            hdu = hdus[index]
        except IndexError:
            break
        if not isinstance(hdu, fits.BinTableHDU):
            continue
        header = hdu.header
        if hdu.name.upper() in ("TARGETTABLES", "PIXELS"):
            raise FitsError(2, "pixels")
        if (
            not 0 < header["TFIELDS"] <= 256
            or not 0 <= header["NAXIS2"] <= 500_000
            or header["PCOUNT"] != 0
            or header["NAXIS1"] <= 0
            or hdu.fileinfo()["datLoc"] + hdu.size > size
            or any(key.startswith("TDIM") for key in header)
        ):
            raise FitsError(2, "table")
        if hdu.name.upper() == "LIGHTCURVE" or "TIME" in hdu.columns.names:
            return hdu
    raise FitsError(2, "table")


def _time_offset(unit, header):
    """BJD (TDB) minus the file's times, or NaN when the file does not say.

    Read from the TIME unit (``BJD - 2457000``) and ``BJDREFI + BJDREFF``. A
    file that names neither, contradicts itself, or gives dates outside
    2000-2050 is unclear. The mission is not evidence: Kepler and TESS files
    are often re-written in each other's system or in full BJD.
    """
    try:
        found = []
        text = unit.strip().lower().removesuffix(", days")
        if text.startswith("bjd - "):
            found.append(float(text.removeprefix("bjd - ")))
        if "BJDREFI" in header:
            found.append(float(header["BJDREFI"]) + float(header.get("BJDREFF", 0.0)))
        clear = (
            len(set(found)) == 1
            and str(header.get("TIMESYS", "TDB")).strip().upper() == "TDB"
            and str(header.get("TIMEREF", "SOLARSYSTEM")).strip().upper()
            in ("SOLARSYSTEM", "BARYCENTER")
            and float(header.get("TIMEZERO", 0.0)) == 0.0
        )
    except (TypeError, ValueError):
        return np.nan
    return found[0] if clear else np.nan


def _curve(hdu, header, mission):
    names = hdu.columns.names

    def column(name):
        col = hdu.columns[name]
        if col.format.format not in {"E", "D", "I", "J", "K"} or col.format.repeat != 1:
            raise FitsError(3, "columns")
        return np.asarray(hdu.data[name], dtype=float)

    flux = next(name for name in ("PDCSAP_FLUX", "SAP_FLUX", "FLUX") if name in names)
    flux_unit = (hdu.columns[flux].unit or "").lower().replace(" ", "")
    if flux_unit not in {
        "",
        "1",
        "unitless",
        "dimensionless",
        "relative",
        "normalized",
        "e-/s",
        "electrons/s",
        "electron/s",
        "counts/s",
        "count/s",
        "adu/s",
        "e-",
        "electrons",
        "electron",
        "counts",
        "count",
        "adu",
    }:
        raise FitsError(3, "columns")
    unit = hdu.columns["TIME"].unit or header.get("TIMEUNIT", "d")
    if unit.strip().lower().removesuffix(", days") not in (
        "d",
        "day",
        "days",
        "bjd - 2454833",
        "bjd - 2457000",
    ):
        raise FitsError(3, "columns")
    time, values = column("TIME"), column(flux)
    keep = np.isfinite(time) & np.isfinite(values)
    flags = TessQualityFlags if mission == "TESS" else KeplerQualityFlags
    for name in ("SAP_QUALITY", "QUALITY"):
        if name in names:
            quality = column(name)
            if not np.all(np.isfinite(quality) & (quality == np.floor(quality))):
                raise FitsError(3, "columns")
            keep &= flags.create_quality_mask(quality.astype(np.int64), bitmask="default")
            break
    if not keep.any() or np.median(values[keep]) <= 0:
        # The columns were readable. Report that check before rejecting the coverage.
        return None
    offset = _time_offset(unit, header)
    # 2000-01-01 to 2050-01-01.
    if not np.all((time[keep] + offset > 2451544) & (time[keep] + offset < 2469808)):
        offset = np.nan
    lc = lk.LightCurve(
        time=time[keep],
        flux=values[keep],
        meta={
            key: header.get(key)
            for key in ("TEFF", "RADIUS", "LOGG", "CROWDSAP", "MISSION", "TELESCOP")
        }
        | {"BJD_OFFSET": offset},
    )
    for i, name in enumerate(("centroid_col", "centroid_row"), 1):
        if f"MOM_CENTR{i}" in names:
            lc[name] = column(f"MOM_CENTR{i}")[keep]
    return lc


def _target(header, mission):
    catalog = MISSION_CATALOGS[mission]
    if mission == "Kepler" and "KEPLERID" not in header:
        raise FitsError(5, "identity")
    if "TICID" in header and ("KEPLERID" in header or "EPICID" in header):
        raise FitsError(5, "identity")
    ident = str(
        header.get("TICID") if mission == "TESS" else header.get("KEPLERID", header.get("EPICID"))
    ).strip()
    ra, dec = float(header["RA_OBJ"]), float(header["DEC_OBJ"])
    if not (
        ident.isascii()
        and ident.isdecimal()
        and 0 < int(ident) < 10**16
        and 0 <= ra < 360
        and -90 <= dec <= 90
    ):
        raise FitsError(5, "identity")
    return ResolvedTarget(catalog, str(int(ident)), ra, dec, f"{catalog} {int(ident)}")


def read_curve(path, progress=None):
    step = 1

    def passed():
        nonlocal step
        if progress:
            progress(step)
        step += 1

    with Path(path).open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        if size > 50_000_000 or size % 2880 or stream.read(9) != b"SIMPLE  =":
            raise FitsError(1, "fits")
        stream.seek(0)
        try:
            hdus = fits.open(stream, memmap=False, disable_image_compression=True)
            header = dict(hdus[0].header)
            if header.get("SIMPLE") is not True:
                raise FitsError(1, "fits")
        except Exception as exc:
            raise FitsError(1, "fits") from exc
        with hdus:
            passed()
            try:
                hdu = _table(hdus, size)
                extension = dict(hdu.header)
                conflict = any(
                    k in header and k in extension and header[k] != extension[k]
                    for k in ("KEPLERID", "EPICID", "TICID", "MISSION", "TELESCOP")
                )
                header.update(extension)
            except FitsError:
                raise
            except Exception as exc:
                raise FitsError(2, "table") from exc
            passed()
            raw = header.get("MISSION") or header.get("TELESCOP")
            if str(raw).lower() == "kepler" and "CAMPAIGN" in header:
                raw = "K2"
            try:
                mission = canonical_mission(raw)
            except ValueError:
                mission = None
            try:
                lc = _curve(hdu, header, mission)
            except FitsError:
                raise
            except Exception as exc:
                raise FitsError(3, "columns") from exc
            passed()
            if lc is None:
                raise FitsError(4, "coverage")
            try:
                lc = clean_lightcurve(lc)
                time = lc.time.value
                profile = profile_for_mission(mission)
                baseline = search_baseline_days(time, profile.period_baseline)
                if (
                    len(lc) < MIN_SEARCH_POINTS
                    or not np.all(np.isfinite(lc.flux.value))
                    or np.any(np.diff(time) <= 0)
                    or np.median(np.diff(time)) < 1 / 86400
                    or np.ptp(time) > 4000
                    or np.max(np.abs(time)) > 1e7
                    or baseline <= 0.5 * profile.min_transit_events
                ):
                    raise FitsError(4, "coverage")
            except Exception as exc:
                raise FitsError(4, "coverage") from exc
            passed()
            try:
                if conflict:
                    raise FitsError(5, "identity")
                target = _target(header, mission)
            except Exception as exc:
                raise FitsError(5, "identity") from exc
            label = {"Kepler": "quarter", "K2": "campaign", "TESS": "sector"}[mission]
            number = str(header.get(label.upper(), ""))
            observation = f"{label} {number}" if number.isdecimal() and len(number) <= 4 else ""
            passed()
            return FitsInfo(target, mission, observation, float(np.ptp(time)), len(lc)), lc
