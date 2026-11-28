"""Withheld fp_subtype tags on rows matching a TOI false positive."""

from ..scripts.add_fp_subtype import tag_csv


def test_rows_on_a_listed_toi_get_its_subtype_and_others_stay_empty(tmp_path):
    path = tmp_path / "TIC1_20261110.csv"
    path.write_text(
        "period_days,matched_target,fp_source\n"
        "3.0,TOI-1.01,toi:fp\n"
        "1.5,TOI-1.01,\n"
        "7.123456789012345,,unmatched\n"
    )
    assert tag_csv(path, {"TOI-1.01": ("NEB", "strong")}) == 2
    assert path.read_text().splitlines() == [
        "period_days,matched_target,fp_source,fp_subtype,fp_subtype_strength",
        "3.0,TOI-1.01,toi:fp,NEB,strong",
        "1.5,TOI-1.01,,NEB,strong",
        "7.123456789012345,,unmatched,,",
    ]
    # A second run rewrites in place instead of adding columns again.
    assert tag_csv(path, {"TOI-1.01": ("EB", "weak")}) == 2
    assert path.read_text().splitlines()[1] == "3.0,TOI-1.01,toi:fp,EB,weak"
