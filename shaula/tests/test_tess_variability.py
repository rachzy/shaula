import numpy as np
import pytest

from shaula.search_profile import DEFAULT_PROFILE, TESS_PROFILE
from shaula.short_boxes import short_box_candidates


def test_only_tess_uses_short_boxes():
    assert TESS_PROFILE.short_boxes
    assert not DEFAULT_PROFILE.short_boxes


@pytest.mark.parametrize("duration", [1 / 24, 3 / 24])
def test_recover_short_train_under_slow_modulation(duration):
    t = np.arange(0, 84, 2 / 1440)
    period = 3.127
    y = 1 + 0.02 * np.sin(2 * np.pi * t / 3.75)
    y += np.random.default_rng(20261227).normal(0, 0.001, len(t))
    y[np.abs((t - 0.5 + period / 2) % period - period / 2) < duration / 2] -= 0.002
    peaks = short_box_candidates(t, y, TESS_PROFILE)
    assert any(
        abs(p["period"] - period) < 0.002
        and abs((p["t0"] - 0.5 + period / 2) % period - period / 2) < duration / 2
        for p in peaks
    )


def test_large_outliers_cannot_dominate_proposal_boxes():
    from shaula.short_boxes import _high_pass

    t = np.arange(24000) / 720
    y = 1 + np.random.default_rng(20261227).normal(0, 0.0002, len(t))
    y[13000:13012] -= 0.3
    _, residual = _high_pass(t, y, 1 / 96)
    assert np.abs(residual).max() < 0.001
