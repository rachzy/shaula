import numpy as np
import pytest

from shaula import extract_feats as extract
from shaula.search_profile import TESS_PROFILE
from shaula.short_boxes import BOX_DAYS, trial_periods


def test_slow_modulation_does_not_steal_short_box_in_refinement(monkeypatch):
    # The long modulation is inside the ordinary +/-2% zoom, but many box
    # widths away in accumulated drift. Its raw power is deliberately higher.
    t = np.arange(0, 120, 2 / 1440)
    duration = BOX_DAYS[0]
    grid = trial_periods(t, TESS_PROFILE, duration)
    index = np.searchsorted(grid, 3.13)
    p = grid[index]
    y = 1 + 0.012 * np.sin(2 * np.pi * t / (p * 1.013))
    y += np.random.default_rng(20261227).normal(0, 0.0008, len(t))
    y[np.abs((t - 0.7 + p / 2) % p - p / 2) < duration / 2] -= 0.003
    hint = dict(
        period=p, t0=0.7, duration=duration, grid_index=index, log_step=np.log(grid[index + 1] / p)
    )
    monkeypatch.setattr(extract, "short_box_candidates", lambda *args: [hint])
    active = np.ones(t.size, dtype=bool)
    result = extract._short_box_recovery(t, y, active, [], TESS_PROFILE)
    assert result is not None
    assert abs(np.log(result["period_days"] / p)) <= hint["log_step"] / 2
    assert abs(np.log(result["duration_days"] / duration)) <= np.log(3) / 2
    assert abs(result["t0"] - 0.7) <= duration / 2


@pytest.mark.parametrize("edge", [True, False])
def test_boundary_or_lower_native_mes_keeps_proposal(monkeypatch, edge):
    t = np.arange(0, 27, 1 / 720)
    y = np.ones_like(t)
    hint = dict(period=2.0, t0=0.3, duration=1 / 24, log_step=0.001)
    moved = dict(hint, period=2.0002)
    monkeypatch.setattr(extract, "short_box_candidates", lambda *args: [hint])
    monkeypatch.setattr(extract, "refine_short_box", lambda *args: (moved, edge))
    monkeypatch.setattr(
        extract,
        "_quick_candidate_diagnostics",
        lambda t, y, h, gap_mask: dict(max_mes=16.0 if h == hint else 12.0, n_mes_events=6),
    )

    def measure(time, flux, **kwargs):
        assert kwargs["fixed_ephemeris"] and kwargs["candidate_hint"] == hint
        return (
            dict(period_days=2.0, t0=0.3, duration_days=1 / 24, max_mes=14.0),
            dict(n_mes_events=6, mes_without_strongest_event=11.0),
            None,
        )

    monkeypatch.setattr(extract, "_extract_single_candidate_from_arrays", measure)
    result = extract._short_box_recovery(t, y, np.ones(t.size, dtype=bool), [], TESS_PROFILE)
    assert result["period_days"] == 2.0
