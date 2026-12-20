"""Revision R1-10b: moisture distribution of retained vs excluded candidate forecast origins (benchmark folds 0-3)."""
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
import config as C
import e2_panel as P

rows, allr, alle = [], [], []
for z in C.PRIMARY_SECTORS:
    h = P.hourly(z); sm = h["sm"]; smf = P.sm_filled(h); t_ = C.THRESH[z]
    for f in P.folds(z, h):
        keep = set(P.origins(z, h, f))
        for t in pd.date_range(f["test_start"], f["test_end"] - pd.Timedelta(hours=1), freq=f"{P.ORIGIN_EVERY_H}h"):
            if t not in smf.index:
                continue
            w = smf.loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=P.H)]
            irr = h["liters"].loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=P.H)].fillna(0).sum() > 0
            rows.append(dict(sector=z, fold=f["fold"], origin=t, retained=t in keep, start_obs=not pd.isna(sm.get(t)),
                             theta0=float(smf.loc[t]), mean24=float(w.mean()), below_madp=float((w < t_["MADP"]).mean()),
                             irrigated24=bool(irr)))
D = pd.DataFrame(rows)
D.to_csv(C.RESULTS / "rev1" / "origin_shift.csv", index=False)
g = D.groupby(["sector", "retained"]).agg(n=("theta0", "size"), theta0=("theta0", "mean"), mean24=("mean24", "mean"),
                                          below_madp=("below_madp", "mean"), irrigated24=("irrigated24", "mean"))
print(g.round(3).to_string())
tot = D.groupby("retained").agg(n=("theta0", "size"), theta0=("theta0", "mean"), q10=("theta0", lambda x: x.quantile(.1)),
                                q50=("theta0", "median"), q90=("theta0", lambda x: x.quantile(.9)),
                                below_madp=("below_madp", "mean"), irrigated24=("irrigated24", "mean"))
print(tot.round(3).to_string())
ks = ks_2samp(D[D.retained].theta0, D[~D.retained].theta0)
print("share excluded", round(1 - D.retained.mean(), 3), "KS", round(ks.statistic, 3), "p", ks.pvalue)
# sector-standardised shift (moisture relative to the sector's MADP) removes the sector-mix effect
D["rel"] = D.apply(lambda r: r.theta0 - C.THRESH[r.sector]["MADP"], axis=1)
print("theta0 - MADP: retained", round(D[D.retained].rel.mean(), 2), "excluded", round(D[~D.retained].rel.mean(), 2))
print("within-sector KS:", {z: round(ks_2samp(d[d.retained].theta0, d[~d.retained].theta0).statistic, 3) for z, d in D.groupby("sector") if (~d.retained).sum() > 5})
