from types import SimpleNamespace

import numpy as np
import pandas as pd

from shaula import ground
from shaula.ground_simulation import (
    Template,
    bin_window,
    generator,
    inject,
    observed_epochs,
    simulate,
    template,
)
from shaula.holdout import HOLDOUT_PATH, HoldoutGuard
from shaula.scripts.ground_pilot import allowed, donors

E = ground.Ephemeris(3, 0, 0.08, 0.02)
D = Template("sample", "1", -0.1, 0.1, 0.002, 1.36, 1.04, 0.01, 0.02, "qualifying", 0.25)


def rng(key="TIC1"):
    return generator(1, key, "file", 0, "pilot")


def test_seed_independent_of_schedule():
    before = rng().normal(size=10)
    assert not np.array_equal(before, rng("TIC2").normal(size=10))
    np.testing.assert_array_equal(before, rng().normal(size=10))


def test_guard_filters_before_donor_file_access(tmp_path):
    g = SimpleNamespace(groups={"TIC1", "KIC2", "TIC3"}, blocked={"KIC2"})
    pd.DataFrame(
        [
            dict(identifier=name, ids=ids, in_train="TIC1", holdout="", selected=True)
            for name, ids in [("eligible", "TIC1"), ("alias", "TIC1 KIC2"), ("unknown", "TIC8")]
        ]
    ).to_csv(tmp_path / "targets.csv", index=False)
    assert donors(tmp_path, g) == {"eligible": ["TIC1"]}
    guard = HoldoutGuard(HOLDOUT_PATH)
    assert not allowed(["KIC6922244"], guard)
    assert not allowed(["TIC123233041"], guard)
    assert not allowed(["KIC9896438"], guard)


def test_three_minute_cells_and_coarse_cadence():
    t = np.arange(30) / 1440
    b, y = bin_window(t, np.ones_like(t))
    np.testing.assert_allclose(np.median(np.diff(b)) * 1440, 3)
    np.testing.assert_allclose(y, 1)
    np.testing.assert_array_equal(bin_window(t[::10], t[::10])[0], t[::10])


def test_gaps_are_not_fabricated_and_only_observed_cycles_used():
    t = np.r_[np.arange(-0.1, 0.1, 1 / 720), np.arange(8.9, 9.1, 1 / 720)]
    np.testing.assert_array_equal(observed_epochs(t, E), [0, 3])
    night, params = inject(t, np.ones_like(t), 0, D, rng())
    assert night.time.max() < 0.1
    assert params["red_sigma"] > 0 and params["white_sigma"] > 0
    assert np.ptp(night.airmass) > 0
    assert template("sample", night, E) is not None


def test_stitch_qualifying_and_measure_noise_singly(monkeypatch):
    t = np.arange(-0.2, 15.2, 1 / 720)
    roles = iter(["noise", "qualifying", "other", "noise", "qualifying"])
    monkeypatch.setattr(ground, "night_quality", lambda *args: dict(role=next(roles)))
    monkeypatch.setattr(
        ground,
        "extract_at_ephemeris",
        lambda nights, eph, star: dict(n_ground_nights=len(nights), period=eph.period),
    )
    log, rows = simulate(t, np.ones_like(t), E, None, [D] * 5, rng())
    assert len({n["cycle"] for n in log}) == 5
    assert [(role, ix, r["n_ground_nights"]) for role, ix, r in rows] == [
        ("qualifying", [1, 4], 2),
        ("noise", [0], 1),
        ("noise", [3], 1),
    ]
    assert all(r["period"] == E.period for _, _, r in rows)


def test_frozen_quality_and_extraction():
    t = np.arange(-0.11, 0.11, 1 / 720)
    y = 1 - 0.02 * (abs(t) < 0.035)
    log, rows = simulate(t, y, E, None, [D, D], rng())
    assert len(log) == 1
    assert rows[0][0] == "qualifying"
    assert rows[0][2]["n_ground_nights"] == 1
    assert abs(rows[0][2]["depth_mean_per_transit"] - 0.02) < 0.004


def test_pilot_exports_match_sources():
    """Offline integrity check of the sealed-off pilot artefacts."""
    from shaula.scripts.ground_pilot import OUT

    guard = HoldoutGuard(HOLDOUT_PATH)
    sources = pd.read_csv(OUT / "sources.csv").set_index(["source_file", "row"])
    index = pd.read_csv(OUT / "index.csv")
    nights = pd.read_csv(OUT / "nights.csv")
    assert allowed(set(sources.star), guard)
    assert sources.index.is_unique
    assert set(sources.index) == set(zip(index.source_file, index.source_row, strict=True))
    assert not nights.duplicated(["source_file", "source_row", "cycle"]).any()
    assert set(index.role) <= {"noise", "neither", "qualifying"}
    assert index.file.isna().equals(index.role.eq("neither"))
    for key, records in index.groupby("star"):
        name = f"rows/{key}_ground_20261223.csv"
        data = pd.read_csv(OUT / name)
        assert "n_ground_nights" in data
        assert not {"role", "source_file", "night_ids", "star"}.intersection(data.columns)
        outputs = records.dropna(subset=["file"])
        assert outputs.output_row.tolist() == list(range(len(data)))
        for record in outputs.itertuples():
            assert record.file == name
            source = sources.loc[(record.source_file, record.source_row)]
            result = data.iloc[int(record.output_row)]
            assert source.star == key
            for column in ["candidate_label", "fp_source", "matched_target"]:
                assert str(result[column]) == str(source[column])
            assert record.usable_nights == result.n_ground_nights
            assert np.isclose(result.period_days, source.period_days)
            assert np.isclose(result.duration_days, source.duration_days)
