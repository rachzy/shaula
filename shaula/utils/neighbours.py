"""Can a neighbouring star make this dip? Blend limits from catalogue neighbours.

For each candidate, every catalogued star within ``NEIGHBOUR_RADIUS_ARCSEC``
of the target is a possible source of the dip. The light curve's depth
``delta`` is relative to the target's own flux (PDC and the FFI pipelines
remove the neighbours' share of the aperture, CROWDSAP), so the aperture lost
``delta x F_target``. A neighbour of flux ``F_n`` must then dim by

    required depth = delta x F_target / F_n = delta x 10^(0.4 (m_n - m_target))

and less of its flux than that lies in the aperture, so this is a lower
bound. ``min_neighbour_required_depth`` is the smallest over the neighbours:
above 1, no catalogued neighbour can make the dip even with a total eclipse;
under ~0.5, one easily can. With no neighbour inside the radius it is
``REQUIRED_DEPTH_CAP``, which is also the ceiling of every value.

Magnitudes are TESS ``Tmag`` from the TESS Input Catalog (TIC v8.2, Gaia
DR2 based) for every mission, falling back to Gaia G when missing: Tmag is
filled for nearly every TIC star, while bright targets often lack G, and the
target and its neighbours must be in one band. For Kepler and K2 this is an
approximation of the Kepler band (bluer than TESS), good to a few tenths of a
magnitude for stars of different colour. TIC rows flagged as artefacts,
splits or duplicates are dropped.
The values depend only on the depth and the catalogue, not on the light-curve
author, so QLP rows get them too.
"""

from __future__ import annotations

import numpy as np

NEIGHBOUR_COLUMNS = (
    "min_neighbour_required_depth",
    "min_neighbour_sep_arcsec",
    "n_neighbours",
)
# Two TESS pixels (21" each), as Fang asked; Kepler/K2 apertures and PSF
# wings reach about four 3.98" pixels.
NEIGHBOUR_RADIUS_ARCSEC = {"TESS": 42.0, "Kepler": 16.0, "K2": 16.0}
REQUIRED_DEPTH_CAP = 100.0
BAD_DISPOSITIONS = {"ARTIFACT", "SPLIT", "DUPLICATE"}
# A catalogue entry this close to the target with the same magnitude is the
# target itself under another id.
SELF_MATCH_ARCSEC = 0.5


def _magnitudes(table) -> np.ndarray:
    first = np.asarray(table["Tmag"], dtype=float)
    second = np.asarray(table["GAIAmag"], dtype=float)
    return np.where(np.isfinite(first), first, second)


def neighbour_features(depth, target_id, table, mission: str) -> dict:
    """``NEIGHBOUR_COLUMNS`` for one candidate.

    ``table`` is a pandas DataFrame of the cone around the target with the TIC
    columns ``ID``, ``Tmag``, ``GAIAmag``, ``dstArcSec`` and ``disposition``;
    ``target_id`` is the target's TIC ID. NaN when the depth or the target's
    magnitude is unusable.
    """
    nan = {column: np.nan for column in NEIGHBOUR_COLUMNS}
    if table is None or len(table) == 0:
        return nan
    try:
        depth = float(depth)
    except (TypeError, ValueError):
        return nan
    if not (np.isfinite(depth) and depth > 0):
        return nan
    radius = NEIGHBOUR_RADIUS_ARCSEC[mission]
    ids = table["ID"].astype(str).to_numpy()
    mags = _magnitudes(table)
    separation = np.asarray(table["dstArcSec"], dtype=float)
    disposition = table["disposition"].fillna("").astype(str).str.upper().to_numpy()
    is_target = ids == str(target_id)
    if not is_target.any() or not np.isfinite(mags[is_target][0]):
        return nan
    target_mag = float(mags[is_target][0])
    usable = (
        ~is_target
        & np.isfinite(mags)
        & np.isfinite(separation)
        & (separation <= radius)
        & ~np.isin(disposition, list(BAD_DISPOSITIONS))
        & ~((separation < SELF_MATCH_ARCSEC) & (np.abs(mags - target_mag) < 0.1))
    )
    count = int(usable.sum())
    if count == 0:
        return {
            "min_neighbour_required_depth": REQUIRED_DEPTH_CAP,
            "min_neighbour_sep_arcsec": np.nan,
            "n_neighbours": 0,
        }
    required = depth * 10.0 ** (0.4 * (mags[usable] - target_mag))
    best = int(np.argmin(required))
    return {
        "min_neighbour_required_depth": float(min(required[best], REQUIRED_DEPTH_CAP)),
        "min_neighbour_sep_arcsec": float(separation[usable][best]),
        "n_neighbours": count,
    }
