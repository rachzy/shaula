"""Grade fang predictions on the sealed blind TOI set (gate 4).

usage: python grade_blind.py predictions.csv [out_dir]
predictions.csv is `fang predict` output over the blind extraction; it keeps every
candidate column, so labels come from Shaula's own matching (candidate_label, fp_source).
"""
import json, sys
from pathlib import Path
import pandas as pd

pred = pd.read_csv(sys.argv[1])
# Stars with a TOI that has no period cannot be matched; dropped before scoring (rule set 2026-12-15).
excl = Path(__file__).with_name("excluded_stars.csv")
if excl.exists():
    pred = pred[~pred["star_id"].astype(str).isin(set(pd.read_csv(excl).star_id))].reset_index(drop=True)
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
flag = pred["prediction"].astype(str).str.upper().eq("POTENTIAL")
lab = pred["candidate_label"].astype(str)
src = pred.get("fp_source", pd.Series("", index=pred.index)).fillna("").astype(str)
labelled = lab.isin(["CONFIRMED", "FALSE-POSITIVE"])
toi_rows = lab.eq("CONFIRMED") | src.str.startswith("toi:")

def block(mask):
    f, pos = flag & mask, lab.eq("CONFIRMED") & mask
    tp, fp = int((f & pos).sum()), int((f & ~pos).sum())
    return {"rows": int(mask.sum()), "planets": int(pos.sum()), "flagged": tp + fp, "tp": tp, "fp": fp,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / pos.sum() if pos.sum() else None}

res = {"all_labelled": block(labelled), "toi_matched_only": block(labelled & toi_rows),
       "unknown_rows_flagged": int((flag & ~labelled).sum())}
g = res["all_labelled"]
res["gate4_pass"] = bool(g["flagged"] >= 50 and g["precision"] is not None and g["precision"] >= 0.95)
out.mkdir(parents=True, exist_ok=True)
(out / "blind_metrics.json").write_text(json.dumps(res, indent=1))
cols = [c for c in ["star_id", "source_file", "period_days", "matched_target", "candidate_label", "fp_source",
                    "potential_probability", "decision_threshold"] if c in pred.columns]
pred[flag & labelled & lab.ne("CONFIRMED")][cols].to_csv(out / "blind_false_flags.csv", index=False)
print(json.dumps(res, indent=1))
