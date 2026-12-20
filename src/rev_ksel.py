"""Risk-margin selection on the calibration window (fold-0 test window, before the evaluation window).

Rule (results/rev1/kappa_selection_rule.txt, fixed before any BPT/RACER calibration result existed):
among grid values whose calibration-window stress hours (sectors 1, 2, 4, 5) are at most those of the farm rule
with corrected thresholds on the same window, take the one with the least water; if none qualifies, take the
value with the fewest stress hours (ties: least water). Output: results/rev1/kappa_selection.csv
"""
import glob
import re

import pandas as pd

import config as C

OUT = C.RESULTS / "rev1"
NAME = {"A": "A", "L": "A-ind", "C": "C"}

rows = []
# totals from the hourly calibration-window logs (one file per plant, controller, margin and sector)
for f in glob.glob(str(OUT / "logs" / "*_cal_s*.csv.gz")):
    m = re.search(r"([AC])_(.+)_k(-?\d+(?:\.\d+)?)_rev(\w)_cal_s(\d)\.csv\.gz$", f.replace("\\", "/"))
    if not m:
        continue
    d = pd.read_csv(f)
    rows.append(dict(plant=NAME[m[4]], kappa=float(m[3]), controller=m[2], sector=int(m[5]),
                     water_L=d.liters.sum(), stress_h=int((d.theta < d.MADP).sum())))
R = pd.DataFrame(rows)
R = R.groupby(["plant", "controller", "kappa"]).filter(lambda g: set(g.sector) == set(C.PRIMARY_SECTORS))
rows = R.groupby(["plant", "controller", "kappa"], as_index=False)[["water_L", "stress_h"]].sum().to_dict("records")
D = pd.DataFrame(rows).drop_duplicates(["plant", "controller", "kappa"])
D.sort_values(["plant", "controller", "kappa"]).to_csv(OUT / "kappa_calibration_sweep.csv", index=False)

sel = []
for p, g in D.groupby("plant"):
    ref = g[g.controller == "Hysteresis-MADP"].stress_h.min()
    for c, h in g[~g.controller.isin(["Hysteresis", "Hysteresis-MADP"])].groupby("controller"):
        q = h[h.stress_h <= ref]
        pick = (q.sort_values(["water_L", "kappa"]).iloc[0] if len(q)
                else h.sort_values(["stress_h", "water_L"]).iloc[0])
        sel.append(dict(plant=p, controller=c, ref_stress_h=ref, kappa=pick.kappa, cal_water_L=pick.water_L,
                        cal_stress_h=pick.stress_h, qualified=bool(len(q)), grid=",".join(f"{k:g}" for k in sorted(h.kappa))))
S = pd.DataFrame(sel)
S.to_csv(OUT / "kappa_selection.csv", index=False)
print(S.to_string(index=False))
