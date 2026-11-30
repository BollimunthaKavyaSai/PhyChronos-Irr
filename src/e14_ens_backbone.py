"""E14: five-TSFM ensemble as the backbone of the fusion head (PhyChronos-Irr-Ens, RACER-Irr-Ens).

The fusion heads need backbone quantiles at every in-season origin (training and test). Chronos-2 with covariates is
already cached for all origins (e3_hybrid.chronos_all); this script runs the other four members (Chronos-2 univariate,
TiRex, Moirai-2.0, TimesFM-2.5) at the same in-season origins and stores them. ens_all() then averages the five members
level by level, exactly as the equal-weight ensemble of E13 does on the test origins (no learned weights).

usage: python e14_ens_backbone.py <chronos2|tirex|moirai2|timesfm>
"""
import sys
import pandas as pd
import config as C
import e2_panel as P
import e3_hybrid as HY
from e2_foundation import run_chronos2, run_tirex, run_moirai2, run_timesfm, CTX

H = P.H
OUT = C.RESULTS / "e14"
MEMBERS = {"chronos2": ("Chronos-2", lambda it: run_chronos2(it, False)), "tirex": ("TiRex", run_tirex),
           "moirai2": ("Moirai-2.0", run_moirai2), "timesfm": ("TimesFM-2.5", run_timesfm)}


def season_items():
    items = []
    for z in C.PRIMARY_SECTORS:
        h = P.hourly(z)
        h["sm_f"] = P.sm_filled(h)
        for c in P.COVS_PAST:
            h[c] = h[c].interpolate(limit_area="inside").ffill().bfill()
        for t in HY.season_origins(z, h):
            ctx = h.loc[t - pd.Timedelta(hours=CTX - 1): t]
            if len(ctx) < CTX:
                # early-season origins have less than 512 h of history: left-pad with the first observed value (past data only)
                full = pd.date_range(t - pd.Timedelta(hours=CTX - 1), t, freq="h")
                ctx = ctx.reindex(full).bfill()
            items.append((z, -1, t, ctx, h.loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=H)]))
    return items


def ens_all():
    """Equal-weight five-member ensemble quantiles at all in-season and test origins (cached)."""
    cache = OUT / "ensemble_all_origins.csv.gz"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["origin"])
    key = ["sector", "origin", "h"]
    qc = ["point"] + [f"q{q}" for q in P.QUANTILES]
    frames = [HY.chronos_all()[key + qc]]
    for m, (name, _) in MEMBERS.items():
        a = pd.read_csv(OUT / f"{m}_season.csv.gz", parse_dates=["origin"])
        b = pd.read_csv(P.PRED_DIR / f"{name}.csv.gz", parse_dates=["origin"])
        frames.append(pd.concat([a, b]).drop_duplicates(key)[key + qc])
    idx = None
    for f in frames:
        k = pd.MultiIndex.from_frame(f[key])
        idx = k if idx is None else idx.intersection(k)
    vals = [f.set_index(key).loc[idx, qc].values for f in frames]
    ens = pd.DataFrame(sum(vals) / len(vals), index=idx, columns=qc).reset_index()
    ens.insert(1, "fold", -1)
    ens.to_csv(cache, index=False)
    return ens


if __name__ == "__main__":
    m = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    name, fn = MEMBERS[m]
    items = season_items()
    print(f"{name}: {len(items)} in-season origins", flush=True)
    pd.concat(fn(items), ignore_index=True).to_csv(OUT / f"{m}_season.csv.gz", index=False)
    print("saved", flush=True)
