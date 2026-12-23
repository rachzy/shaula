"""Reproduce the fixed order from the snapshot and frozen exclusion ledger."""
from pathlib import Path
import numpy as np
import pandas as pd
from shaula.scripts import build_toi_targets as b

root = Path(__file__).resolve().parent
toi = pd.read_csv(root / 'toi_snapshot_20261222.csv')
excluded = pd.read_csv(root / 'excluded_stars.csv').star_id
pool = toi[~toi.tid.isin(excluded.str[3:].astype(int))]
assert pool.pl_orbper.gt(0).all()
rng = np.random.default_rng(20261222)
hosts = b.planet_host_tids(pool)
only = pool.tfopwg_disp.isin(['FP', 'FA']).groupby(pool.tid).all()
fps = [i for i in b.false_positive_tids(pool) if only[i]]
order = []
chosen = []
for group, ids, limit in [('confirmed_host', hosts, 22), ('toi_fp', fps, 28)]:
    ranked = rng.permutation(ids).tolist()
    order.extend((group, k, tid) for k, tid in enumerate(ranked, 1))
    chosen.extend(ranked[:limit])
assert len(set(chosen)) == 50
pd.DataFrame(order, columns=['group','rank','tid']).to_csv(root/'ranked_pool.csv',index=False)
selected = pool[pool.tid.isin(chosen)]
targets = b.build_targets(selected, host_limit=None, fp_limit=None, min_planets=1,
                          seed=20261222, toi_dir=root/'toi')
targets.set_index('target').loc[[b.tic_target(i) for i in chosen]].reset_index().to_csv(
    root/'targets_blind.csv', index=False)
print(len(hosts), len(fps), targets.group.value_counts().to_dict(),
      selected.tfopwg_disp.value_counts().to_dict())
