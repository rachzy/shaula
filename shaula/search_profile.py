"""Per-mission settings for the transit search.

Kepler stares at one field for four years, so the search can size itself from
the first-to-last span and ask for three transits. TESS observes in 27-day
sectors that may sit years apart, and its own pipeline accepts two transits.
A profile carries those differences; the default reproduces the Kepler rules.
"""

from __future__ import annotations

from dataclasses import dataclass

PERIOD_BASELINE_SPAN = "span"
PERIOD_BASELINE_OBSERVED = "observed"
# Kepler long cadence: 270 exposures of 6.02 s plus readout, 29.4244 minutes.
KEPLER_LONG_CADENCE_DAYS = 29.4244 / 1440.0


@dataclass(frozen=True)
class SearchProfile:
    """How the period search bounds itself and what counts as a detection.

    ``min_transit_events`` is the number of observed transits a candidate
    needs, and also sets the longest period searched (baseline / events).
    ``period_baseline`` is ``"span"`` (last minus first cadence) or
    ``"observed"`` (time actually covered by data, gaps left out).
    ``feature_cadence_days`` bins the detrended series to that cadence before
    the features and the detection statistics are measured; the period search
    and the detrending still run at the native cadence. ``None`` measures at
    the native cadence. ``min_mes_without_strongest_event`` is the MES a
    candidate must keep with its highest-SES event left out; ``None`` skips
    the test. ``keep_filled_duration`` stops the MES duration audit from
    halving a refit T14 whose outer half is still in transit (V-shaped
    eclipses); it is off by default so Kepler output is unchanged.
    ``prefer_shared_events_to_more_transits`` reorders the queued peaks so a
    peak with at most three transits is tried after any passing peak that
    claims one of the same transits with more of them.
    ``step_below_period_floor`` lets an accepted period step down to P/k below
    the 0.5 d search floor when the dips it skips are real
    (``extract_feats._skipped_dip_trials``).
    The optional final scan uses short-duration filters (``short_boxes``)
    or duration-dependent period spacing (``coherent_grid``), or both.
    """

    min_transit_events: int = 3
    period_baseline: str = PERIOD_BASELINE_SPAN
    feature_cadence_days: float | None = None
    min_mes_without_strongest_event: float | None = None
    keep_filled_duration: bool = False
    prefer_shared_events_to_more_transits: bool = False
    step_below_period_floor: bool = False
    short_boxes: bool = False
    coherent_grid: bool = False

    def __post_init__(self) -> None:
        if int(self.min_transit_events) < 2:
            raise ValueError("min_transit_events must be at least 2")
        if self.period_baseline not in (
            PERIOD_BASELINE_SPAN,
            PERIOD_BASELINE_OBSERVED,
        ):
            raise ValueError(
                f"period_baseline must be 'span' or 'observed', "
                f"got {self.period_baseline!r}"
            )
        cadence = self.feature_cadence_days
        if cadence is not None and not cadence > 0:
            raise ValueError("feature_cadence_days must be positive or None")


DEFAULT_PROFILE = SearchProfile()
# Two transits, as in the TESS SPOC search; the baseline is the observed time
# because sectors of one star can be years apart (TOI-270: ~190 d of data over
# a 2,660 d span, which the span rule searched out to 887 d).
# Kepler keeps the default (no leave-one-out test): it is unvalidated there.
# Features are measured at Kepler's long cadence so a TESS row means what a
# Kepler row means: the autocorrelation lags, points per transit, flux moments
# and outlier fractions all depend on the cadence, and 2-minute data would
# otherwise put every TESS row outside what a Kepler-trained model has seen.
TESS_PROFILE = SearchProfile(
    coherent_grid=True,
    min_transit_events=2,
    period_baseline=PERIOD_BASELINE_OBSERVED,
    feature_cadence_days=KEPLER_LONG_CADENCE_DAYS,
    # With two transits allowed, one deep systematic plus a noise dip passes
    # the 7.1 gate: 62 of 85 rows on the 20-star TOI test set matched nothing,
    # and about 25 of them kept less than MES 4 without their strongest event.
    # The matched TOIs kept 4.8 or more (6.3 for the lowest accepted one, the
    # two-transit TOI-4737.01). Two equal events at MES 7.1 keep 5.0.
    min_mes_without_strongest_event=4.0,
    keep_filled_duration=True,
    # Two planets in two sectors years apart: a period that pairs one transit
    # of each can out-score either planet. On TOI-1806, 13.22 d (3 events,
    # quick MES 10.4) was tried before 8.196 d (6 events, 10.1), and its mask
    # took the transits both real planets needed.
    prefer_shared_events_to_more_transits=True,
    # Seven TESS planets of 0.24 to 0.49 d were reported only at 2 to 5 times
    # their period. Off for Kepler, where it is unvalidated.
    step_below_period_floor=True,
    short_boxes=True,
)

_MISSION_PROFILES = {"tess": TESS_PROFILE}


def profile_for_mission(mission: str | None) -> SearchProfile:
    """The search profile for ``mission``; Kepler's rules for anything else."""
    key = str(mission).strip().casefold() if mission is not None else ""
    return _MISSION_PROFILES.get(key, DEFAULT_PROFILE)
