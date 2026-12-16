import sys, glob, pandas as pd
toi = pd.read_csv(sys.argv[1])
shaula = sys.argv[2]
feat = pd.read_parquet(f"{shaula}/data/store/features")
train_tids = set(feat.star[feat.star.str.startswith("TIC")].str[3:].astype(int))
print("TOIs", len(toi), "stars", toi.tid.nunique())
print(toi.tfopwg_disp.fillna("none").value_counts().to_string())
toi["rowupdate"] = pd.to_datetime(toi.rowupdate)
print("rowupdate by month (last 8):"); print(toi.rowupdate.dt.to_period("M").value_counts().sort_index().tail(8).to_string())
toi["in_train"] = toi.tid.isin(train_tids)
print(pd.crosstab(toi.tfopwg_disp.fillna("none"), toi.in_train))
# snapshot of Shaula's TOI reference tables vs now
snap = pd.concat([pd.read_csv(f) for f in glob.glob(f"{shaula}/data/toi/*.csv")])
snap["toi"] = snap.target.str.replace("TOI-", "", regex=False)
now = toi.assign(toi=toi.toi.astype(str))
m = snap.merge(now[["toi","tfopwg_disp"]], on="toi", how="left")
print("Shaula snapshot TOIs", len(snap)); print(pd.crosstab(m.disposition, m.tfopwg_disp.fillna("gone")))
unseen = toi[~toi.in_train]
dec = unseen[unseen.tfopwg_disp.isin(["CP","KP","FP","FA"])]
print("unseen-star decided TOIs:", dec.tfopwg_disp.value_counts().to_dict(), "stars", dec.tid.nunique())
print("decided rowupdate since 2026-11-01:", dec[dec.rowupdate>="2026-11-01"].tfopwg_disp.value_counts().to_dict())
print("unseen PC/APC:", unseen.tfopwg_disp.isin(["PC","APC"]).sum())
