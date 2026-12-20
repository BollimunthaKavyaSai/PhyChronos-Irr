"""R1-17: simulator validation with per-trajectory errors and pooled block-bootstrap CIs (blocks = origin days)."""
import numpy as np, pandas as pd, torch
import config as C
import e2_panel as P
import e8_control as E8
from e8_control import hourly_with_et0, fit_bucket, fit_sim_b, sim_b_features, H
import physics as PH

rows = []
for z in C.PRIMARY_SECTORS:
    h = hourly_with_et0(z)
    a, b = P.season_window(z)
    f3 = P.folds(z, h)[3]
    bA = fit_bucket(z, h, a, f3["train_end"])
    sB = fit_sim_b(h, f3["train_end"])
    ts = [t for t in P.origins(z, h, f3)]
    keep, th0, I, E, Y = PH.arrays(h, ts)
    with torch.no_grad():
        pa = bA(th0, I, E).numpy()
    for i in range(len(keep)):
        th, lit_hist, tr = float(th0[i]), [0.0, 0.0], []
        for k in range(H):
            lit = float(I[i, PH.NPAST + k])
            X = sim_b_features(np.array([th]), np.array([lit]), np.array([float(E[i, k, 0])]),
                               np.array([(keep[i] + pd.Timedelta(hours=k + 1)).hour]), np.array([sum(lit_hist[-2:]) + lit]))
            th = float(np.clip(th + sB.predict(X)[0], 0, 100)); lit_hist.append(lit); tr.append(th)
        y = Y.numpy()[i]
        rows.append(dict(sector=z, origin=keep[i], day=str(pd.Timestamp(keep[i]).date()),
                         A=np.nanmean(np.abs(pa[i] - y)), B=np.nanmean(np.abs(np.array(tr) - y)), Pers=np.nanmean(np.abs(float(th0[i]) - y))))
D = pd.DataFrame(rows)
D.to_csv(C.RESULTS / "rev1" / "simval_trajectories.csv", index=False)
rng = np.random.default_rng(42)
out = []
for lab, g in [("pooled", D)] + [(f"S{k}", g) for k, g in D.groupby("sector")]:
    days = g.day.unique()
    by = {d: g[g.day == d] for d in days}
    res = {"set": lab, "trajectories": len(g), "days": len(days), "A": g.A.mean(), "B": g.B.mean(), "Persistence": g.Pers.mean()}
    for m in ["A", "B"]:
        bs = []
        for _ in range(2000):
            s = pd.concat([by[d] for d in rng.choice(days, len(days))])
            bs.append(s[m].mean() - s.Pers.mean())
        res[f"{m}-Pers"] = g[m].mean() - g.Pers.mean()
        res[f"{m}-Pers CI"] = f"[{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"
    out.append(res)
O = pd.DataFrame(out)
O.to_csv(C.RESULTS / "rev1" / "simval_bootstrap.csv", index=False)
print(O.round(3).to_string(index=False))
