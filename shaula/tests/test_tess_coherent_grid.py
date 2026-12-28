from dataclasses import replace

import numpy as np

from shaula.search_profile import DEFAULT_PROFILE, TESS_PROFILE
from shaula.short_boxes import short_box_candidates, trial_periods


def test_spacing_uses_elapsed_span_even_with_seasonal_gaps():
    t = np.concatenate([np.arange(27 * 720) / 720 + year * 365 for year in range(6)])
    short, long = [trial_periods(t, TESS_PROFILE, h / 24) for h in (1, 3)]
    assert TESS_PROFILE.coherent_grid and not DEFAULT_PROFILE.coherent_grid
    assert short[0] == long[0] == 0.5 and short[-1] == long[-1]
    assert np.ptp(t) * np.diff(np.log(short)).max() <= 1 / 24 + 1e-10
    assert 0 <= 3 * (len(long) - 1) - (len(short) - 1) <= 2


def test_short_dip_over_five_years_without_variability_filter():
    t = np.concatenate([np.arange(27 * 720) / 720 + year * 365 for year in range(6)])
    period = 4.18863
    rng = np.random.default_rng(20261227)
    f = 1 + rng.normal(0, 0.001, len(t))
    f[np.abs((t - 0.71 + period / 2) % period - period / 2) < 1 / 48] -= 0.001
    peaks = short_box_candidates(t, f, replace(TESS_PROFILE, short_boxes=False))
    assert any(abs(p["period"] / period - 1) * np.ptp(t) < 1 / 24 for p in peaks)
