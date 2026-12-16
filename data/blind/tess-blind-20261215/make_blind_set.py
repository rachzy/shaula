"""Build the sealed blind TOI set: stars Fang has never seen, sampled like Shaula's training pulls."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from shaula.scripts import build_toi_targets as b

toi_csv, shaula, out, n_hosts, n_fp, seed = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
toi = pd.read_csv(toi_csv)
feat = pd.read_parquet(shaula / "data/store/features")
seen = set(feat.star[feat.star.str.startswith("TIC")].str[3:].astype(int))
seen |= {int(p.name[3:].split("-")[0]) for p in (shaula / "data/toi").glob("TIC*-toi.csv")}
unseen = toi[~toi.tid.astype(int).isin(seen)]
hosts, fps = b.planet_host_tids(unseen), b.false_positive_tids(unseen)
print(f"seen stars {len(seen)}; unseen pool: {len(hosts)} planet hosts, {len(fps)} FP/FA-only stars")
out.mkdir(parents=True, exist_ok=True)
targets = b.build_targets(unseen, host_limit=n_hosts, fp_limit=n_fp, min_planets=1, seed=seed, toi_dir=out / "toi")
targets["reference"] = "data/toi/" + targets.target.str.replace("TIC ", "TIC") + "-toi.csv"
targets.to_csv(out / "targets_blind.csv", index=False)
sel = unseen[unseen.tid.astype(int).isin(targets.target.str[4:].astype(int))]
print(targets.group.value_counts().to_dict(), "TOIs:", sel.tfopwg_disp.value_counts().to_dict())
files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
manifest = {"toi_snapshot": Path(toi_csv).name, "seed": seed, "host_limit": n_hosts, "fp_limit": n_fp,
            "excluded_seen_stars": len(seen), "pool_hosts": len(hosts), "pool_fp_only": len(fps),
            "sha256": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
(out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
