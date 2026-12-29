"""Labels decided by hand where the TOI table disagrees with the published planet.

``add_epoch_check`` measures a row against its TOI. When that ephemeris is old
it has drifted by hours, and a row on a confirmed planet fails; the TOI's
disposition can also lag the literature. ``DECISIONS_PATH`` lists the reviewed
rows by star, TOI and period, with the ephemeris the NASA Exoplanet Archive
gives for the planet (``period_days``, ``archive_t0_bjd``,
``archive_duration_hours``). ``scripts/relabel_archive_decisions`` applies it.
The format is that of ``utils/duplicate_tics``, whose helpers read it, and
``data_store.pack`` refuses a training store that contradicts it.
"""

from __future__ import annotations

from pathlib import Path

from . import duplicate_tics

DECISIONS_PATH = (
    Path(__file__).resolve().parents[2] / "data/targets/archive_planet_labels_20261229.csv"
)
REASON = "archive_decision"  # ``relabel_reason`` of a changed row


def load_decisions(path: Path | None = None) -> dict[str, list[dict]]:
    """Decisions by star; none when the file is missing."""
    return duplicate_tics.load_decisions(path or DECISIONS_PATH)
