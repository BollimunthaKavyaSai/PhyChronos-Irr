"""R1-6: extended-budget deep baselines (DLinear-long, PatchTST-long) vs Chronos-2, the TSFM ensemble and their default-budget runs.
Same paired sector x day block bootstrap as stats_bootstrap.py (B = 2000), on the common 1,711-origin set."""
import re, numpy as np, pandas as pd
import config as C
import e2_panel as P
from stats_bootstrap import boot

truth = {z: P.hourly(z)["sm"] for z in C.PRIMARY_SECTORS}
names = ["Chronos-2", "TSFM-Ensemble", "DLinear", "PatchTST", "DLinear-long", "PatchTST-long", "TiRex"]
per = {}
for n in names:
    f = P.PRED_DIR / f"{n}.csv.gz"
    if not f.exists():
        continue
    d = pd.read_csv(f, parse_dates=["origin"])
    d["y"] = [truth[z].get(o + pd.Timedelta(hours=int(h))) for z, o, h in zip(d.sector, d.origin, d.h)]
    d = d.dropna(subset=["y"])
    per[n] = d.assign(ae=(d.point - d.y).abs()).groupby(["sector", "origin"])["ae"].mean()
ref_common = pd.read_csv(P.PRED_DIR / "Chronos-2.csv.gz", parse_dates=["origin"])
common = None
for s in per.values():
    common = s.index if common is None else common.intersection(s.index)
blocks = np.array([f"{z}_{o.date()}" for z, o in common])
rows = []
for m in ["DLinear-long", "PatchTST-long"]:
    if m not in per:
        continue
    for ref in ["Chronos-2", "TSFM-Ensemble", "TiRex", m.replace("-long", "")]:
        d = per[m].reindex(common).values - per[ref].reindex(common).values
        mu, lo, hi, p = boot(d, blocks)
        rows.append(dict(model=m, reference=ref, n=len(common), MAE=per[m].reindex(common).mean(), MAE_ref=per[ref].reindex(common).mean(),
                         dMAE=mu, ci_lo=lo, ci_hi=hi, p=p))
R = pd.DataFrame(rows)
R.to_csv(C.RESULTS / "rev1" / "deep_long_bootstrap.csv", index=False)
print(R.round(3).to_string(index=False))
# convergence log of the extended runs
rc = []
for l in open(C.RESULTS / "rev1" / "runlogs" / "deep_long_par.log", encoding="utf-8", errors="ignore"):
    m = re.search(r"(\S+) fold (\d): train (\d+) val (\d+) best val ([0-9.]+) epochs (\d+)", l)
    if m:
        rc.append(dict(model=m[1] + "-long", fold=int(m[2]), best_val_mse=float(m[5]), epochs=int(m[6])))
pd.DataFrame(rc).to_csv(C.RESULTS / "rev1" / "deep_convergence_long.csv", index=False)
print(pd.DataFrame(rc))
