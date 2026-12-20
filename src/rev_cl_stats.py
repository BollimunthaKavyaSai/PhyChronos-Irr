"""Revision R1-2b: uncertainty of closed-loop water and stress. Paired moving-block bootstrap over sector-days
(blocks of 7 days resampled within each sector, same days for both controllers), 2,000 replicates, 95 % percentile CIs
for the controller-minus-reference difference in water (%) and stress hours, plus the share of replicates where the
difference is < 0 (one-sided bootstrap p = share >= 0)."""
import sys, glob, re
import numpy as np, pandas as pd
import config as C

LOG = C.RESULTS / "rev1" / "logs"
B, BL = 2000, 7
rng = np.random.default_rng(C.SEED)


def daily(plant, ctrl, tag):
    fs = sorted(glob.glob(str(LOG / f"{plant}_{ctrl}_{tag}_s*.csv.gz")))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f, parse_dates=["ts"]) for f in fs])
    d["day"] = d.ts.dt.normalize()
    d["stress"] = (d.theta < d.MADP).astype(int)
    return d.groupby(["sector", "day"]).agg(water=("liters", "sum"), stress=("stress", "sum")).reset_index()


def boot_idx(days):
    n = len(days); nb = int(np.ceil(n / BL))
    starts = rng.integers(0, max(n - BL + 1, 1), size=(B, nb))
    return (starts[:, :, None] + np.arange(BL)[None, None, :]).reshape(B, -1)[:, :n]


def compare(plant, ref, ctrls, tag="k0_rev", sectors=None, label="", reftag=None, name=None, ctags=None):
    """ctags: optional {controller: log tag} for controllers run at their own (selected) margin."""
    R = daily(plant, ref, tag)
    if R is None and reftag:
        R = daily(plant, ref, reftag)
    out = []
    for c in ctrls:
        X = daily(plant, c, (ctags or {}).get(c, tag))
        if X is None or R is None:
            continue
        M = R.merge(X, on=["sector", "day"], suffixes=("_r", "_c"))
        if sectors is not None:
            M = M[M.sector.isin(sectors)]
        wr = np.zeros(B); wc = np.zeros(B); sr = np.zeros(B); sc = np.zeros(B)
        for z, d in M.groupby("sector"):
            d = d.sort_values("day").reset_index(drop=True)
            I = boot_idx(d.day.values)
            wr += d.water_r.values[I].sum(1); wc += d.water_c.values[I].sum(1)
            sr += d.stress_r.values[I].sum(1); sc += d.stress_c.values[I].sum(1)
        dw = 100 * (wc / wr - 1); ds = sc - sr
        Wr, Wc, Sr, Sc = M.water_r.sum(), M.water_c.sum(), M.stress_r.sum(), M.stress_c.sum()
        out.append(dict(plant=name or plant, set=label, reference=ref, controller=c, water_ref_L=round(Wr), water_L=round(Wc),
                        dWater_pct=round(100 * (Wc / Wr - 1), 1), dWater_lo=round(np.percentile(dw, 2.5), 1), dWater_hi=round(np.percentile(dw, 97.5), 1),
                        p_water=round(float((dw >= 0).mean()), 4), stress_ref_h=int(Sr), stress_h=int(Sc), dStress_h=int(Sc - Sr),
                        dStress_lo=int(np.percentile(ds, 2.5)), dStress_hi=int(np.percentile(ds, 97.5)), p_stress=round(float((ds >= 0).mean()), 4)))
    return out


if __name__ == "__main__":
    ctrls = ["Chronos-2", "Physics", "Chronos-BPT", "Ensemble-BPT", "RACER-Irr", "EDML", "Fixed-interval", "Hysteresis-MADP", "Hysteresis"]
    runs = [("A", "k0_revA", None, "A"), ("A", "k0_revL", None, "A-ind"), ("C", "k0_revC", None, "C"),
            ("A", "k0_revA_wx", "k0_revA", "A, weather-forecast error"), ("A", "k0_revA_pib", "k0_revA", "A, calibrated pi_b"),
            ("A", "k0_revL_pib", "k0_revL", "A-ind, calibrated pi_b"), ("C", "k3_revC", "k0_revC", "C, kappa=+3")]
    res = []
    for plant, tag, reftag, name in runs:
        for ref in ["Hysteresis", "Hysteresis-MADP", "Chronos-2", "Physics"]:
            for sec, lab in [(None, "all four sectors"), ([1, 2, 4], "sectors 1, 2, 4"), ([5], "sector 5")]:
                res += compare(plant, ref, [c for c in ctrls if c != ref], tag, sec, lab, reftag, name)
    R = pd.DataFrame(res)
    R.to_csv(C.RESULTS / "rev1" / "closed_loop_bootstrap.csv", index=False)
    print(R[R.reference.isin(["Hysteresis", "Hysteresis-MADP"])].to_string(index=False))
