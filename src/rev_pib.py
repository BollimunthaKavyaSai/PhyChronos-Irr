"""Revision R1-5d: how well the reconstructed behaviour policy pi_b (farm hysteresis rolled forward on the fold-1 physics
model, as used by BPT) matches the logged irrigation. One 24-h decision window per day at 06:00, folds 1-3."""
import numpy as np, pandas as pd
import config as C
import e2_panel as P
import e3_hybrid as HY
import e8b_forecaster_mpc as M
from e3_physics import hourly_with_et0

rows = []
for z in C.PRIMARY_SECTORS:
    h = hourly_with_et0(z)
    for c in P.COVS_PAST:
        h[c] = h[c].interpolate(limit_area="inside").ffill().bfill()
    fl = P.folds(z, h)
    ctx = dict(bucket=HY.load_bucket(z, 1))
    for t in pd.date_range(fl[1]["test_start"].normalize() + pd.Timedelta(hours=6), fl[3]["test_end"] - pd.Timedelta(hours=24), freq="1D"):
        if t not in h.index:
            continue
        lit = M.behaviour_policy(z, h, t, ctx)
        logged = h["liters"].loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=24)].fillna(0).values
        rows.append(dict(sector=z, day=t, pib_L=lit.sum(), log_L=logged.sum(), pib_on=lit.sum() > 0, log_on=logged.sum() > 0,
                         theta0=float(h["sm_f"].loc[t]), below_start=float(h["sm_f"].loc[t]) < C.THRESH[z]["start"]))
D = pd.DataFrame(rows)
D.to_csv(C.RESULTS / "rev1" / "pib_reconstruction.csv", index=False)
out = []
for z, d in list(D.groupby("sector")) + [("all", D)]:
    tp = (d.pib_on & d.log_on).sum(); fp = (d.pib_on & ~d.log_on).sum(); fn = (~d.pib_on & d.log_on).sum()
    out.append(dict(sector=z, days=len(d), logged_days=int(d.log_on.sum()), pib_days=int(d.pib_on.sum()),
                    agreement=round(float((d.pib_on == d.log_on).mean()), 3),
                    precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / max(tp + fn, 1), 3),
                    logged_L=round(d.log_L.sum()), pib_L=round(d.pib_L.sum()), bias_pct=round(100 * (d.pib_L.sum() / max(d.log_L.sum(), 1) - 1), 1),
                    daily_MAE_L=round(float((d.pib_L - d.log_L).abs().mean()), 1),
                    r_daily=round(float(np.corrcoef(d.pib_L, d.log_L)[0, 1]), 3) if d.pib_L.std() > 0 and d.log_L.std() > 0 else np.nan))
O = pd.DataFrame(out)
O.to_csv(C.RESULTS / "rev1" / "pib_summary.csv", index=False)
print(O.to_string(index=False))
