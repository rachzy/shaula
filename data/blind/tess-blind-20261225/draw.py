"""Take tranche 2 from the frozen order: hosts from rank 23, FP/FA-only stars from rank 29.

Nothing is redrawn. `ranked_pool.csv`, `excluded_stars.csv` and the TOI snapshot are byte-identical to
tess-blind-20261222. `skipped_stars.csv` lists every star passed over in rank order, with its reason.
"""
from pathlib import Path

import pandas as pd

from shaula.scripts import build_toi_targets as b

root = Path(__file__).resolve().parent
toi = pd.read_csv(root / "toi_snapshot_20261222.csv")
pool = pd.read_csv(root / "ranked_pool.csv")
skipped = set(pd.read_csv(root / "skipped_stars.csv").tid)
left = pool[~pool.tid.isin(skipped)]
hosts = left[(left.group == "confirmed_host") & (left["rank"] >= 23)].sort_values("rank").tid.tolist()
fps = left[(left.group == "toi_fp") & (left["rank"] >= 29)].sort_values("rank").tid.tolist()
chosen = hosts + fps[: 150 - len(hosts)]
assert len(set(chosen)) == 150
targets = b.build_targets(
    toi[toi.tid.isin(chosen)],
    host_limit=None,
    fp_limit=None,
    min_planets=1,
    seed=20261222,
    toi_dir=root / "toi",
)
targets = targets.set_index("target").loc[[b.tic_target(i) for i in chosen]].reset_index()
targets.to_csv(root / "targets_blind.csv", index=False)
print(len(hosts), len(chosen) - len(hosts), len(targets))
