"""Shaula's public surface: the only module external consumers import."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from astropy.coordinates import SkyCoord

from . import __version__, download_and_clean
from .download_and_clean import download_and_clean_lightcurve
from .extract_feats import extract_features_from_lightcurve
from .search_profile import profile_for_mission
from .timing import CandidateTiming, timing_for_rows
from .utils.stellar_density import catalogue_stellar_density
from .utils.stellar_properties import stellar_parameters
from .utils.target_names import host_star_name

STAGES: tuple[str, ...] = (
    "downloading",
    "detrending",
    "period_search",
    "done",
)


@dataclass(frozen=True)
class ProgressEvent:
    """One step of progress through an extraction."""

    stage: str
    message: str
    fraction: float | None = None


ProgressCallback = Callable[[ProgressEvent], None]


@dataclass(frozen=True)
class StellarParameters:
    """The host star, once per target: catalogue values from the file header.

    ``source`` names the catalogue (``KIC``, ``EPIC`` or ``TIC``). Each value
    is NaN when the catalogue has none; ``mass_msun`` and ``density_gcc``
    (mean density, g/cm^3) are derived from ``logg`` and ``radius_rsun``.
    """

    teff_k: float = math.nan
    logg: float = math.nan
    radius_rsun: float = math.nan
    mass_msun: float = math.nan
    density_gcc: float = math.nan
    source: str = ""


@dataclass(frozen=True)
class ExtractionResult:
    """Candidate feature rows for one target, with the version that made them.

    ``star`` holds the host star's parameters once; ``features`` has one row
    per candidate. ``timing`` has one :class:`~shaula.timing.CandidateTiming`
    per row, in the same order: a sharper period and dip time with their
    errors. The rows keep the ephemeris their features were measured with.
    """

    target: str
    mission: str
    features: list[dict[str, Any]] = field(default_factory=list)
    shaula_version: str = __version__
    star: StellarParameters = field(default_factory=StellarParameters)
    timing: list[CandidateTiming] = field(default_factory=list)


def _emit(
    progress: ProgressCallback | None,
    stage: str,
    message: str,
    fraction: float | None = None,
) -> None:
    """Hand one event to the caller.

    Exceptions raised by the callback are deliberately not caught: a caller
    raises to cancel, and that must abort the extraction.
    """
    if progress is not None:
        progress(ProgressEvent(stage=stage, message=message, fraction=fraction))


def extract(
    target: str,
    mission: str = "Kepler",
    *,
    sigma_clip: float = 5.0,
    download_all: bool = False,
    author: str | None = None,
    exptime: str | float | None = None,
    use_tls: bool = False,
    mask_eclipses: bool = False,
    cache_dir: Path | str | None = None,
    progress: ProgressCallback | None = None,
) -> ExtractionResult:
    """Download a light curve for ``target`` and extract candidate features.

    ``progress`` receives a :class:`ProgressEvent` at each stage boundary and
    may raise to cancel the run.

    Pass ``ResolvedTarget.designation`` as ``target`` so the star extracted is
    exactly the star resolved.

    ``download_all=False`` reads one quarter or sector. For TESS that is 27
    days, which limits the search to periods of about 13 days, so TESS callers
    should pass ``download_all=True`` to stitch every sector.

    ``use_tls=True`` raises ``RuntimeError`` when
    the optional ``tls`` extra is not installed, and a ``target`` longer than
    ``MAX_QUERY_LENGTH`` raises ``ValueError``.

    The values in ``ExtractionResult.features`` are ``float``, ``str`` or
    ``int``. A float **may be NaN** (for example ``planet_radius_rearth`` when
    the light curve carries no stellar radius). Callers that serialise to JSON
    or protobuf must map non-finite floats themselves; NaN is kept
    deliberately because downstream pandas code relies on it.
    """
    _validate_query(target)
    mission = canonical_mission(mission)
    star = host_star_name(target)
    if use_tls and importlib.util.find_spec("transitleastsquares") is None:
        raise RuntimeError(
            "use_tls=True needs the optional 'tls' extra: pip install 'shaula[tls]'."
        )

    _emit(progress, "downloading", f"Downloading {target} from {mission}")
    lc = download_and_clean_lightcurve(
        star,
        mission,
        sigma_clip,
        download_all,
        author=author,
        exptime=exptime,
        cache_dir=cache_dir,
    )

    return _extract_curve(lc, target, mission, use_tls, mask_eclipses, progress)


def _extract_curve(
    lc, target, mission, use_tls, mask_eclipses, progress, bjd_offset=None
):
    _emit(progress, "detrending", "Detrending and searching for periods")
    rows = extract_features_from_lightcurve(
        lc,
        use_tls=use_tls,
        mask_eclipses=mask_eclipses,
        progress=progress,
        search_profile=profile_for_mission(mission),
    )

    features = [dict(row) for row in rows]

    def timing_progress(number, total):
        # One candidate can take a minute or two; a silent job looks dead.
        _emit(progress, "period_search", f"Timing candidate {number} of {total}")

    timing = (
        timing_for_rows(
            lc.time.value,
            lc.flux.value,
            features,
            mission,
            bjd_offset,
            progress=timing_progress,
        )
        if features
        else []
    )
    _emit(progress, "done", f"Extracted {len(features)} candidate(s)")
    return ExtractionResult(
        target=target,
        mission=mission,
        features=features,
        shaula_version=__version__,
        star=_star_from_meta(lc.meta, mission),
        timing=timing,
    )


def _star_from_meta(meta, mission: str) -> StellarParameters:
    params = stellar_parameters(meta)
    return StellarParameters(
        **params,
        density_gcc=catalogue_stellar_density(params["logg"], params["radius_rsun"]),
        source=MISSION_CATALOGS[mission],
    )


MISSION_CATALOGS: dict[str, str] = {
    "Kepler": "KIC",
    "K2": "EPIC",
    "TESS": "TIC",
}

MAX_QUERY_LENGTH = 200
POSITION_MATCH_RADIUS_ARCSEC = 4.0

_TARGET_NAME_PREFIXES = ("kplr", "ktwo")


def _validate_query(query: str) -> None:
    """Reject a query too long to be a star name, before any network call."""
    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(
            f"Query is {len(query)} characters; the limit is {MAX_QUERY_LENGTH}."
        )


def canonical_mission(mission: str) -> str:
    """Return the canonical spelling of ``mission``, ignoring case and spaces.

    Raises:
        ValueError: when the mission is not one of Kepler, K2 or TESS.
    """
    wanted = str(mission).strip().casefold()
    for name in MISSION_CATALOGS:
        if name.casefold() == wanted:
            return name
    raise ValueError(
        f"Unsupported mission {mission!r}; expected one of "
        f"{sorted(MISSION_CATALOGS)}."
    )


class TargetNotFound(Exception):
    """No catalog entry matched the requested target."""


@dataclass(frozen=True)
class ResolvedTarget:
    """A target pinned to an exact catalog identifier.

    ``catalog_id`` is the cache key Antares uses, so it must be the catalog's
    own identifier and never a rounded coordinate.
    """

    catalog: str
    catalog_id: str
    ra_deg: float
    dec_deg: float
    display_name: str

    @property
    def designation(self) -> str:
        """The exact catalogue designation, such as ``"KIC 8120608"``.

        Pass this to :func:`extract` so the star extracted is exactly the star
        that was resolved.
        """
        return f"{self.catalog} {self.catalog_id}"


def _search_target(query: str, mission: str):
    """Ask lightkurve to resolve a name, returning its search-result table.

    Isolated behind one function so tests can replace it without a network.
    It runs the same filtered, unmemoised search that extraction uses.
    """
    return download_and_clean.search_default_product(query, mission).result.table


def _search_position(ra_deg: float, dec_deg: float, mission: str):
    """Cone-search lightkurve around a position, returning its search-result table."""
    position = SkyCoord(ra=ra_deg, dec=dec_deg, unit="deg")
    return download_and_clean.search_default_product(
        position, mission, radius=POSITION_MATCH_RADIUS_ARCSEC
    ).result.table


def _catalog_id_from_target_name(target_name: str) -> str:
    """Strip lightkurve's mission prefix and zero padding from an identifier.

    lightkurve reports Kepler targets as ``kplr008120608`` and K2 targets as
    ``ktwo201111557``, while TESS targets are already a bare TIC number.

    Raises:
        ValueError: when nothing identifying survives the stripping.
    """
    name = str(target_name).strip()
    for prefix in _TARGET_NAME_PREFIXES:
        if name.lower().startswith(prefix):
            name = name[len(prefix) :]
            break
    identifier = name.lstrip("0")
    if not identifier:
        raise ValueError(f"no catalogue identifier in target name {target_name!r}")
    return identifier


def _target_from_row(
    row, mission: str, label: str, display_name: str | None
) -> ResolvedTarget:
    catalog = MISSION_CATALOGS[mission]
    try:
        catalog_id = _catalog_id_from_target_name(row["target_name"])
    except ValueError as error:
        raise TargetNotFound(
            f"{label!r} resolved to an unusable identifier: {error}"
        ) from error

    try:
        ra_deg = float(row["s_ra"])
        dec_deg = float(row["s_dec"])
    except (TypeError, ValueError) as error:
        raise TargetNotFound(
            f"{label!r} resolved to unreadable coordinates: {error}"
        ) from error
    if not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
        raise TargetNotFound(
            f"{label!r} resolved to non-finite coordinates "
            f"(ra={ra_deg!r}, dec={dec_deg!r})."
        )

    return ResolvedTarget(
        catalog=catalog,
        catalog_id=catalog_id,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        display_name=display_name or f"{catalog} {catalog_id}",
    )


def _resolve_name(query: str, mission: str) -> ResolvedTarget:
    _validate_query(query)
    catalog = MISSION_CATALOGS[mission]
    star = host_star_name(query)

    table = _search_target(star, mission)
    if table is None or len(table) == 0:
        raise TargetNotFound(
            f"No {mission} light curves found for {query!r}, so it has no "
            f"{catalog} identifier this pipeline can use."
        )
    return _target_from_row(table[0], mission, query, star)


def _validate_position(ra_deg: float, dec_deg: float) -> None:
    for name, value in (("ra_deg", ra_deg), ("dec_deg", dec_deg)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if not 0 <= ra_deg < 360:
        raise ValueError(f"ra_deg must be in [0, 360), got {ra_deg!r}.")
    if not -90 <= dec_deg <= 90:
        raise ValueError(f"dec_deg must be in [-90, 90], got {dec_deg!r}.")


def _row_distance(row) -> float:
    try:
        distance = float(row["distance"])
    except (KeyError, TypeError, ValueError):
        return math.inf
    return distance if math.isfinite(distance) else math.inf


def _resolve_position(ra_deg: float, dec_deg: float, mission: str) -> ResolvedTarget:
    _validate_position(ra_deg, dec_deg)
    label = f"ra={ra_deg}, dec={dec_deg}"

    table = _search_position(ra_deg, dec_deg, mission)
    if table is None or len(table) == 0:
        raise TargetNotFound(
            f"No {mission} light curves found within "
            f"{POSITION_MATCH_RADIUS_ARCSEC:g} arcseconds of {label}."
        )

    nearest = min(table, key=_row_distance)
    if math.isinf(_row_distance(nearest)):
        raise TargetNotFound(
            f"The {mission} search around {label} returned no readable distance, "
            "so the nearest star cannot be chosen."
        )
    return _target_from_row(nearest, mission, label, None)


def resolve(
    query: str | None = None,
    mission: str = "Kepler",
    *,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
) -> ResolvedTarget:
    """Resolve a name or designation, or a sky position, to an exact catalogue identifier."""
    mission = canonical_mission(mission)
    has_position = ra_deg is not None or dec_deg is not None

    if query is not None and query.strip():
        if has_position:
            raise ValueError("Pass a query, or ra_deg and dec_deg, not both.")
        return _resolve_name(query, mission)

    if not has_position:
        raise ValueError("Pass a query, or both ra_deg and dec_deg.")
    if ra_deg is None or dec_deg is None:
        raise ValueError("ra_deg and dec_deg must be given together.")
    return _resolve_position(ra_deg, dec_deg, mission)


def validate_fits(path: Path | str, *, progress: Callable[[int], None] | None = None):
    """Return file metadata, reporting the number of completed checks."""
    from .fits_input import read_curve

    return read_curve(path, progress)[0]


def extract_from_fits(path: Path | str, *, progress: ProgressCallback | None = None):
    """Search exactly one local light curve with the default mission settings."""
    from .fits_input import read_curve

    _emit(progress, "reading", "Reading uploaded light curve")
    info, lc = read_curve(path)
    # The file's own time reference, not the mission's usual one.
    return _extract_curve(
        lc,
        info.target.designation,
        info.mission,
        False,
        False,
        progress,
        bjd_offset=lc.meta["BJD_OFFSET"],
    )
