import numpy as np

from shaula.search_profile import TESS_PROFILE
from shaula.short_boxes import short_box_candidates


def test_empty_or_flat_inputs_produce_no_peaks():
    for n in (5, 12000):
        t = np.arange(n) / 720
        assert short_box_candidates(t, np.ones(n), TESS_PROFILE) == []


def test_supplement_checks_full_data_and_excludes_existing_periods(monkeypatch):
    import shaula.extract_feats as extract

    t = np.arange(15000) / 720
    y = np.ones_like(t)
    old = [dict(period_days=2.0)]
    hints = [dict(period=2.0, duration=0.04, t0=0.3), dict(period=3.47, duration=0.04, t0=0.5)]
    monkeypatch.setattr(extract, "short_box_candidates", lambda *args: hints)
    monkeypatch.setattr(
        extract, "_quick_candidate_diagnostics", lambda *a, **kw: dict(max_mes=15.0, n_mes_events=6)
    )

    def measure(time, flux, **kwargs):
        assert flux is y
        assert kwargs["candidate_hint"] == hints[1]
        return (
            dict(period_days=3.47, t0=0.5, duration_days=0.04, max_mes=13.0),
            dict(n_mes_events=6, mes_without_strongest_event=9.0),
            None,
        )

    monkeypatch.setattr(extract, "_extract_single_candidate_from_arrays", measure)
    result = extract._short_box_recovery(t, y, np.ones(len(t), dtype=bool), old, TESS_PROFILE)
    assert result["period_days"] == 3.47
    assert old == [dict(period_days=2.0)]
