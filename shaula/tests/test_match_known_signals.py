import csv

import pandas as pd
import pytest

from shaula.scripts.match_known_signals import (
    catalogue_rows,
    match_row,
    split_star,
    tce_flag,
)

ROW = dict(period_days=6.0, t0=2000.0, duration_hours=2.0)
REF = dict(**ROW, reference="A", kind="planet", sep_arcsec=1.0)


def check(row=ROW, **changes):
    return match_row(row, pd.DataFrame([REF | changes]))


def test_same_period_and_dip_time_is_known():
    result = check(t0=1994.0)
    assert (result.kind, result.reference, result.gap_hours) == ("known", "A", 0.0)


def test_two_rows_can_match_one_reference():
    refs = pd.DataFrame([REF | dict(t0=1999.0), REF])
    for period in (6.0, 12.0):
        assert match_row(ROW | dict(period_days=period), refs).kind == "known"


@pytest.mark.parametrize("ratio", [1 / 4, 2 / 3, 3 / 2, 5 / 4, 1 / 6])
def test_ratios_up_to_five_fifths(ratio):
    result = check(ROW | dict(period_days=6 * ratio, t0=2000.0 + 6 * ratio))
    assert result.kind == ("none" if ratio == 1 / 6 else "known")


def test_secondary_eclipse_matches_a_binary():
    assert check(kind="binary", t0=1997.0).kind == "known"
    assert check(kind="planet", t0=1997.0).kind == "possible"
    assert check(kind="binary", t0=1997.0, secondary=1999.0).kind == "possible"


def test_period_only_is_possible():
    result = check(t0=2000.0 - 10 / 24)
    assert result.kind == "possible"
    assert result.gap_hours == pytest.approx(10.0)
    assert check(ROW | dict(period_days=6.13)).kind == "none"


def test_uncertain_dip_time_is_possible():
    assert check(t0=200.0, period_err=0.001).kind == "possible"
    assert check(t0=200.0, period_err=0.00001).kind == "known"
    assert check(epoch_err=0.09).kind == "possible"


def test_reference_without_epoch_is_possible_and_without_period_is_skipped():
    assert check(t0=None).kind == "possible"
    assert check(period_days=None).kind == "none"


def test_binaries_reach_two_arcmin_others_42_arcsec():
    assert check(sep_arcsec=42.0).kind == "known"
    assert check(sep_arcsec=42.1).kind == "none"
    assert check(kind="binary", sep_arcsec=120.0).kind == "known"
    assert check(kind="binary", sep_arcsec=120.1).kind == "none"


def test_tce_is_a_separate_warning():
    assert tce_flag(ROW, pd.DataFrame([REF]), False) == "yes"
    assert tce_flag(ROW, pd.DataFrame([REF | dict(t0=1999.0)]), True) == "no"
    assert tce_flag(ROW, pd.DataFrame(), False) == "unchecked"


def test_gaia_epochs_and_uncertainty():
    frame = pd.DataFrame(
        [
            dict(
                Source="123",
                TimeRef=2002.5,
                Freq=0.5,
                e_Freq=0.001,
                PhaseE1=0.1,
                PhaseE2=0.8,
                e_PhaseE1=0.02,
                e_PhaseE2=0.03,
            )
        ]
    )
    a = catalogue_rows("gaia", frame).iloc[0]
    assert a.t0 == pytest.approx(200.2, abs=0.0003)
    assert a.secondary == pytest.approx(201.6, abs=0.0003)
    assert a.period_err == pytest.approx(0.004)


def split(tmp_path, extra=""):
    path = tmp_path / "TIC123_20261227.csv"
    path.write_text("period_days,t0,duration_hours\n6,2000,2\n" + extra)
    batch = tmp_path / "1"
    matches, links = split_star(path, batch, pd.DataFrame([REF]), pd.DataFrame([REF]), True)
    return batch, path.name, matches, links


def test_links_point_back_after_row_zero_is_removed(tmp_path):
    extra = "6.000000000000001,2000.1234567890124,2\n35,1990,1\n"
    batch, name, matches, links = split(tmp_path, extra)
    assert [m["kind"] for m in matches] == ["known", "possible", "none"]
    assert matches[0]["tess_tce"] == "yes"
    assert links[0] == dict(
        survivor_file=name,
        survivor_row=0,
        original_file=name,
        original_row=1,
        period_days="6.000000000000001",
        t0="2000.1234567890124",
    )
    assert links[1]["original_row"] == 2
    assert (batch / "survivors" / name).read_text() == "period_days,t0,duration_hours\n" + extra
    with (batch / "set_aside" / name).open() as stream:
        assert len(list(csv.DictReader(stream))) == 1


def test_star_with_no_rows_left_writes_no_survivor_file(tmp_path):
    batch, name, _, links = split(tmp_path)
    assert not links and not (batch / "survivors" / name).exists()
    assert (batch / "set_aside" / name).exists()


def test_bjd_and_btjd_conventions_and_error_bounds():
    frame = pd.DataFrame(
        [
            dict(
                toi=5,
                pl_tranmid=2459000.0,
                pl_orbper=6.0,
                pl_trandurh=2.0,
                pl_orbpererr1=0.001,
                pl_orbpererr2=-0.002,
                pl_tranmiderr1=0.01,
                pl_tranmiderr2=-0.02,
            )
        ]
    )
    r = catalogue_rows("toi", frame).iloc[0]
    assert (r.t0, r.period_err, r.epoch_err) == (2000.0, 0.002, 0.02)
    assert check(t0=2459000.0).kind == "known"


def test_coverage_uses_bulk_filename_even_with_malformed_sector_label():
    from shaula.scripts.match_known_signals import covered_sectors

    files = ["tess1-s0030-s0030_dvr-tcestats.csv", "tess2-s0001-s0003_dvr-tcestats.csv"]
    assert covered_sectors(files) == {30}


def test_nearby_uses_vsx_j2000_and_exact_tic():
    from shaula.scripts.match_known_signals import nearby

    refs = pd.DataFrame(
        dict(
            source=["vsx", "gaia", "toi"],
            tic_id=[None, None, 123],
            ra=[50.0, 50.0, 30.0],
            dec=[10.0, 10.0, -10.0],
        )
    )
    around = nearby(refs, 123, (50.5, 10.0), (50.0, 10.0))
    assert around.source.tolist() == ["vsx", "toi"]
    assert around.sep_arcsec.tolist() == [0.0, 0.0]


def test_batch_accounts_for_empty_stars_and_checks_extraction_counts(tmp_path):
    import json

    from shaula.scripts.match_known_signals import run_batch

    cat = tmp_path / "catalogues"
    batch = tmp_path / "batches" / "1"
    extracted = tmp_path / "extracted"
    for directory in (cat, batch, extracted):
        directory.mkdir(parents=True)
    positions = "tic_id,ra,dec\n1,1,2\n2,90,30\n"
    (tmp_path / "pool.csv").write_text(positions)
    (cat / "tic-20261227.csv").write_text(positions)
    (cat / "known-20261227.csv").write_text("tic_id,ra,dec,kind,source\n3,1,2,binary,tesseb\n")
    (cat / "tesseb-20261227.csv").write_text(
        "tic_id,period,bjd0,period_uncert,bjd0_uncert\n3,6,2000,0,0\n"
    )
    (batch / "stars.csv").write_text("star,original_file\nTIC1,TIC1.csv\nTIC2,TIC2.csv\n")
    (extracted / "TIC1.csv").write_text("period_days,t0,duration_hours\n6,1997,2\n40,2000,2\n")
    (extracted / "TIC2.csv").write_text("\n")
    state = {"TIC1": dict(sector_ids=[1], rows=2), "TIC2": dict(sector_ids=[3], rows=0)}
    (tmp_path / "stars.json").write_text(json.dumps(state))
    run_batch(tmp_path, 1)
    matches = pd.read_csv(batch / "matches.csv")
    assert matches.kind.tolist() == ["known", "none"]
    assert matches.tess_tce.tolist() == ["unchecked", "unchecked"]
    assert pd.read_csv(batch / "row_links.csv").original_row.tolist() == [1]
    (extracted / "TIC1.csv").write_text("\n")
    with pytest.raises(ValueError, match="TIC1"):
        run_batch(tmp_path, 1)


@pytest.mark.parametrize("name", ["RRAB", "RRC", "DCEP", "DSCT|GDOR|SXPHE", "M", "SRD", "BCEP"])
def test_pulsations_use_tight_period_only_out_to_two_arcmin(name):
    ref = dict(kind="variable", variable_type=name, t0=1998.0, sep_arcsec=120.0)
    match = check(**ref)
    assert match.kind == "known" and match.gap_hours is None
    assert check(ROW | dict(period_days=12.0059), **ref).kind == "known"
    assert check(ROW | dict(period_days=12.0061), **ref).kind == "none"
    assert check(**(ref | dict(sep_arcsec=120.01))).kind == "none"


@pytest.mark.parametrize("name", ["ROT", "BY", "RS", "VAR", None])
def test_other_periodic_variables_are_possible_even_with_an_epoch_match(name):
    assert check(kind="variable", variable_type=name).kind == "possible"


def test_vsx_type_survives_loading(tmp_path):
    from shaula.scripts.match_known_signals import load_references

    (tmp_path / "known-20261227.csv").write_text("tic_id,ra,dec,kind,source\n,2,3,variable,vsx\n")
    (tmp_path / "vsx-field-20261227.csv").write_text("OID,Type,Period,Epoch\n88,RRAB,6,2459000\n")
    refs = load_references(tmp_path)
    assert refs.variable_type.tolist() == ["RRAB"]
