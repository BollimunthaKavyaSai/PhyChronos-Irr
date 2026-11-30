"""Recompute Chronos-2+cov forecasts at origins whose EC covariate gap is open at the origin, using the strictly causal
context (P.causal_ctx inside run_chronos2), and splice them into the benchmark predictions and the training-origin cache.
Only these origins change: closed gaps were already filled from past data only."""
import pandas as pd
import config as C
import e2_panel as P
import e3_hybrid as HY
from e2_foundation import run_chronos2, CTX

H = P.H


def prepared(z):
    h = P.hourly(z)
    h["sm_f"] = P.sm_filled(h)
    for c in P.COVS_PAST:
        h[c] = h[c].interpolate(limit_area="inside").ffill().bfill()
    return h


def recompute(df, label):
    hs = {z: prepared(z) for z in C.PRIMARY_SECTORS}
    keys = df[["sector", "fold", "origin"]].drop_duplicates()
    aff = keys[[bool(hs[z]["ec_isnan"].get(t, False)) for z, t in zip(keys.sector, keys.origin)]]
    print(label, "origins:", len(keys), "affected:", len(aff), flush=True)
    if aff.empty:
        return df, 0
    items = [(z, k, t, hs[z].loc[t - pd.Timedelta(hours=CTX - 1): t], hs[z].loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=H)])
             for z, k, t in zip(aff.sector, aff.fold, aff.origin)]
    new = pd.concat(run_chronos2(items, True), ignore_index=True)
    idx = df.set_index(["sector", "origin"]).index
    drop = idx.isin(pd.MultiIndex.from_frame(aff[["sector", "origin"]]))
    out = pd.concat([df[~drop], new[df.columns]], ignore_index=True).sort_values(["sector", "fold", "origin", "h"])
    return out, len(aff)


def main():
    f = P.PRED_DIR / "Chronos-2+cov.csv.gz"
    test = pd.read_csv(f, parse_dates=["origin"])
    test2, n1 = recompute(test, "benchmark")
    test2.to_csv(f, index=False)
    cache = pd.read_csv(HY.CACHE, parse_dates=["origin"])
    cache2, n2 = recompute(cache, "cache")
    cache2.to_csv(HY.CACHE, index=False)
    print("recomputed", n1, "benchmark and", n2, "cache origins")


if __name__ == "__main__":
    main()


def splice_e6():
    """Same correction for the E6/E6b Chronos caches on fault-corrupted contexts."""
    from e3_physics import hourly_with_et0
    from e6_faults import perturb, chronos_preds, spaced
    from e6b_fault_aug import CACHE as AUG, SCEN_CACHE, phase_groups, FAULTS
    aug = pd.read_csv(AUG, parse_dates=["origin"])
    keep, new = [], []
    for z in C.PRIMARY_SECTORS:
        h0 = hourly_with_et0(z)
        for ph, ts in phase_groups(z, h0).items():
            aff = [t for t in ts if bool(h0["ec_isnan"].get(t, False))]
            if not aff:
                continue
            hp = perturb(h0, ts, FAULTS[ph % 4])
            c = chronos_preds(z, hp, aff)
            c["sector"], c["phase"] = z, ph
            new.append(c)
            keep.append((z, ph, set(aff)))
    drop = pd.Series(False, index=aug.index)
    for z, ph, aff in keep:
        drop |= (aug.sector == z) & (aug.phase == ph) & aug.origin.isin(aff)
    print("aug cache rows replaced:", int(drop.sum()) // P.H, "origins", flush=True)
    pd.concat([aug[~drop]] + [n[aug.columns] for n in new], ignore_index=True).to_csv(AUG, index=False)
    sc = pd.read_csv(SCEN_CACHE, parse_dates=["origin"])
    keep, new = [], []
    for z, f, _, orig in P.all_tasks():
        if not orig:
            continue
        h0 = hourly_with_et0(z)
        ts6 = spaced(orig)
        aff = [t for t in ts6 if bool(h0["ec_isnan"].get(t, False))]
        if not aff:
            continue
        for scen in sc.scenario.unique():
            hs = perturb(h0, ts6, scen)
            c = chronos_preds(z, hs, aff)
            c["sector"], c["fold"], c["scenario"] = z, f["fold"], scen
            new.append(c)
            keep.append((z, f["fold"], scen, set(aff)))
    drop = pd.Series(False, index=sc.index)
    for z, k, scen, aff in keep:
        drop |= (sc.sector == z) & (sc.fold == k) & (sc.scenario == scen) & sc.origin.isin(aff)
    print("scenario cache rows replaced:", int(drop.sum()) // P.H, "origin-scenarios", flush=True)
    pd.concat([sc[~drop]] + [n[sc.columns] for n in new], ignore_index=True).to_csv(SCEN_CACHE, index=False)
