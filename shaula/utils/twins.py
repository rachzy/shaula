"""Is a row's signal also listed as a TOI on another star of the same TESS pixel?

TESS cannot separate two stars closer than one pixel, so one eclipse can be
listed as a TOI on each of them, and nothing in the light curve says which star
dims. A *twin* is a TOI on a different TIC ID, within ``TWIN_RADIUS_ARCSEC`` of
the row's star, whose period is 0.5, 1 or 2 times the row's within
``TWIN_PERIOD_TOLERANCE``.

Both positions come from the row star's saved TIC cone, which reaches 42" and so
holds every star in question. The TOI table's positions are not used: they are
for the year 2015.5 and the cone's for 2000, up to 25" apart for a star with a
large proper motion. One star with two TIC IDs counts as a pair, often at 0".

The transit times are not part of the rule: old TOI periods drift, so a limit
would drop real twins. ``twin_epoch_gap_hours`` records the difference.

The twin's status (candidate, planet, false positive) gives away the row's
label. ``load_toi_table`` never reads it, so it can enter neither the rule nor
the output.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .ephemeris import harmonic_epoch_residual, mission_time

TWIN_COLUMNS = (
    "n_twin_tois",
    "twin_toi",
    "twin_tic",
    "twin_sep_arcsec",
    "twin_period_ratio",
    "twin_epoch_gap_hours",
    "twin_toi_created",
)
TWIN_RADIUS_ARCSEC = 21.0  # one TESS pixel
TWIN_PERIOD_TOLERANCE = 0.002
# TOI period over row period -> how many times per TOI period both signals
# transit together (``ratio_denominator`` of ``harmonic_epoch_residual``).
SHARED_TRANSITS_PER_TOI_PERIOD = {0.5: 1, 1.0: 1, 2.0: 2}
TOI_COLUMNS = ["tid", "toidisplay", "pl_orbper", "pl_tranmid", "toi_created"]


def load_toi_table(path: Path, as_of: date | None = None) -> pd.DataFrame:
    """The usable TOIs of a saved Exoplanet Archive ``toi`` table.

    TOIs without a period (single transits) cannot match and are dropped.
    ``as_of`` keeps only those created on or before that day; a TOI with no
    creation date is then dropped too. The other values are the table's own,
    not the ones known on that day.
    """
    table = pd.read_csv(path, usecols=TOI_COLUMNS, dtype={"toidisplay": str, "toi_created": str})
    if as_of is not None:
        created = pd.to_datetime(table["toi_created"])
        table = table[created < pd.Timestamp(as_of + timedelta(days=1))]
    return table.dropna(subset=["pl_orbper"]).reset_index(drop=True)


def read_cone(path: Path) -> pd.DataFrame | None:
    """A saved TIC cone (``scripts/add_neighbour_depth``), or None without one."""
    if not path.is_file():
        return None
    return pd.read_csv(path, usecols=["ID", "ra", "dec", "is_target"])


def separation_arcsec(ra: float, dec: float, ras, decs) -> np.ndarray:
    """Great-circle distance (haversine) from one position to many, in degrees in."""
    ra, dec, ras, decs = (np.radians(np.asarray(v, dtype=float)) for v in (ra, dec, ras, decs))
    h = (
        np.sin((decs - dec) / 2) ** 2
        + np.cos(dec) * np.cos(decs) * np.sin((ras - ra) / 2) ** 2
    )
    return np.degrees(2 * np.arcsin(np.sqrt(h))) * 3600


def twin_features(
    period_days: float, t0: float, cone: pd.DataFrame | None, tois: pd.DataFrame
) -> dict:
    """``TWIN_COLUMNS`` for one TESS row; None marks a blank.

    ``n_twin_tois`` is 0 when the row was checked and nothing matched, and
    blank when it could not be checked (no star position or no period). The
    other columns describe the nearest match; between TOIs of one star, the
    closest period.
    """
    out = dict.fromkeys(TWIN_COLUMNS)
    target = None if cone is None else cone[cone["is_target"].astype(bool)]
    if target is None or target.empty:
        return out
    tic, ra, dec = target[["ID", "ra", "dec"]].iloc[0]
    if not (np.isfinite([ra, dec, period_days]).all() and period_days > 0):
        return out
    stars = cone.assign(sep=separation_arcsec(ra, dec, cone["ra"], cone["dec"]))
    stars = stars[(stars["sep"] <= TWIN_RADIUS_ARCSEC) & (stars["ID"] != tic)]
    near = tois.merge(stars[["ID", "sep"]], left_on="tid", right_on="ID")
    ratios = np.array(list(SHARED_TRANSITS_PER_TOI_PERIOD))
    offsets = np.abs(near["pl_orbper"].to_numpy()[:, None] / (period_days * ratios) - 1)
    near = near.assign(ratio=ratios[offsets.argmin(axis=1)], offset=offsets.min(axis=1))
    twins = near[near["offset"] <= TWIN_PERIOD_TOLERANCE].sort_values(["sep", "offset"])
    out["n_twin_tois"] = len(twins)
    if twins.empty:
        return out
    twin = twins.iloc[0]
    gap_days = harmonic_epoch_residual(
        mission_time(t0, "TESS"),
        mission_time(twin["pl_tranmid"], "TESS"),
        twin["pl_orbper"],
        SHARED_TRANSITS_PER_TOI_PERIOD[twin["ratio"]],
    )
    out.update(
        twin_toi=twin["toidisplay"],
        twin_tic=f"TIC{twin['tid']}",
        twin_sep_arcsec=float(twin["sep"]),
        twin_period_ratio=float(twin["ratio"]),
        twin_epoch_gap_hours=abs(gap_days) * 24 if np.isfinite(gap_days) else None,
        twin_toi_created=twin["toi_created"],
    )
    return out
