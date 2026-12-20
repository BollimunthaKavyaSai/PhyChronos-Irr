"""E8b: forecaster-in-the-loop irrigation control.  Same optimiser, different forecasters.

Hypothesis: a forecaster whose prediction responds correctly to the planned irrigation (action-aware)
makes better decisions than a more accurate but action-insensitive one.

Controller (identical for every forecaster): each day at 06:00 choose a daily dose D from
{0,30,60,120,180,240,360,480,720} min (delivered from 06 h at <= 60 min/h, i.e. within 06-18 h).  For each candidate the forecaster
returns 24-h quantiles; the lower bound L_h is the 10 % quantile (P(theta >= L_h) ~ 0.9).
Chance-constrained rule: minimise violation V(D) = sum_h relu(MADP - L_h); among candidates with
V <= min V + 0.5 choose the least water.
Forecasters: Physics (dual-store fitted on training data; L = point - one-sided split-conformal margin
from fold-0 residuals) | Chronos-2+cov (dose enters as future 'liters' covariate) | PhyChronos-Irr
(fusion head trained on fold-1 training origins) | PhyChronos-Delta (hybrid quantiles at u = 0 plus
the physics action effect p_u - p_0: data-driven baseline + mechanistic intervention effect).  Reference: Hysteresis (farm policy).
Plants A (physics) and B (XGBoost transition model) from e8_control.  Evaluation window = folds 1-3.
Usage: python e8b_forecaster_mpc.py [--noise]
"""
import sys
import numpy as np
import pandas as pd
import torch
import config as C
import e2_panel as P
import physics as PH
import e3_hybrid as HY
import e8_control as E8
from e3_physics import hourly_with_et0
from e2_foundation import CTX

H = 24
DOSES = [0, 30, 60, 120, 180, 240, 360, 480, 720]
NOISE = "--noise" in sys.argv
CTRLS = (sys.argv[sys.argv.index("--ctrls") + 1].split(",") if "--ctrls" in sys.argv
         else ["Hysteresis", "Physics", "Chronos-2", "PhyChronos-Irr", "PhyChronos-Delta", "Chronos-BPT", "RACER-Irr"])
KAPPA = float(sys.argv[sys.argv.index("--kappa") + 1]) if "--kappa" in sys.argv else 0.0   # extra safety margin (points)
PLANTS = sys.argv[sys.argv.index("--plants") + 1].split(",") if "--plants" in sys.argv else ["A", "B"]
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
WXNOISE = "--wxnoise" in sys.argv     # day-ahead weather-forecast error seen by the controller only (plant uses observed weather)
CALIB = "--calib" in sys.argv       # run on the fold-0 test window (before the evaluation window) for risk-margin selection
PIB_CAL = "--pib-cal" in sys.argv     # sensitivity: scale pi_b volume by logged/reconstructed ratio of the fold-0 test window (pre-evaluation)
PLANT_C = "--plant-c" in sys.argv     # third simulator: single store, linear PWP-FC stress, calibrated before the evaluation window
LOGDIR = C.RESULTS / "rev1" / "logs"
OUT = C.RESULTS / "e8"
rng = np.random.default_rng(C.SEED)
_pipe = None


def pipe():
    global _pipe
    if _pipe is None:
        from chronos import Chronos2Pipeline
        _pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    return _pipe


def chronos_batch(hs, t, cands):
    """Chronos-2+cov quantiles [K,H,9] for candidate future-liters vectors."""
    ctx = P.causal_ctx(hs.loc[t - pd.Timedelta(hours=CTX - 1): t])
    fut = hs.loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=H)]
    cr, fr = [], []
    for k, lit in enumerate(cands):
        c = pd.DataFrame({"item_id": str(k), "timestamp": ctx.index, "target": ctx["sm_f"].values})
        for cv in P.COVS_PAST:
            c[cv] = ctx[cv].values
        f = pd.DataFrame({"item_id": str(k), "timestamp": fut.index})
        for cv in P.COVS_FUTURE:
            f[cv] = lit if cv == "liters" else fut[cv].values
        cr.append(c); fr.append(f)
    out = pipe().predict_df(pd.concat(cr), future_df=pd.concat(fr), prediction_length=H,
                            quantile_levels=P.QUANTILES, validate_inputs=False)
    return np.stack([np.sort(out[out.item_id == str(k)].sort_values("timestamp")[[str(x) for x in P.QUANTILES]].values, 1)
                     for k in range(len(cands))]).astype(np.float32)


_ens = {}


def ens_members():
    if not _ens:
        import timesfm
        from tirex import load_model
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
        tf = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        tf.compile(timesfm.ForecastConfig(max_context=CTX, max_horizon=H * 2, normalize_inputs=True,
                                          use_continuous_quantile_head=True, fix_quantile_crossing=True))
        _ens["timesfm"] = tf
        _ens["tirex"] = load_model("NX-AI/TiRex", device="cpu", backend="torch")
        _ens["moirai"] = Moirai2Forecast(module=Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small"),
                                         prediction_length=H, context_length=CTX, target_dim=1,
                                         feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
    return _ens


def chronos_uni(hs, t):
    ctx = hs.loc[t - pd.Timedelta(hours=CTX - 1): t]
    c = pd.DataFrame({"item_id": "0", "timestamp": ctx.index, "target": ctx["sm_f"].values})
    out = pipe().predict_df(c, prediction_length=H, quantile_levels=P.QUANTILES, validate_inputs=False)
    return np.sort(out.sort_values("timestamp")[[str(x) for x in P.QUANTILES]].values, 1).astype(np.float32)


def ensemble_q(hs, t, cands):
    """Equal-weight ensemble of the five zero-shot TSFMs (as in E13): Chronos-2, Chronos-2+cov, TiRex, Moirai-2.0, TimesFM-2.5."""
    m = ens_members()
    x = hs.loc[t - pd.Timedelta(hours=CTX - 1): t, "sm_f"].values[-CTX:].astype(np.float32)
    qs = [chronos_uni(hs, t), chronos_batch(hs, t, cands[:1])[0]]
    q, _ = m["tirex"].forecast(context=torch.tensor(x[None]), prediction_length=H)
    qs.append(np.sort(np.asarray(q)[0], 1))
    qs.append(np.sort(np.asarray(m["moirai"].predict(x[None]))[0].T, 1))
    _, qt = m["timesfm"].forecast(horizon=H, inputs=[x])
    qs.append(np.sort(qt[0, :H, 1:10], 1))
    return np.mean(qs, 0).astype(np.float32)


def phys_margin(z):
    d = pd.read_csv(P.PRED_DIR / "GH-DualStore(physics).csv.gz", parse_dates=["origin"])
    d = d[(d.sector == z) & (d.fold == 0)].copy()
    y = P.hourly(z)["sm"]
    d["y"] = y.reindex(d["origin"] + pd.to_timedelta(d["h"], unit="h")).values
    d = d.dropna(subset=["y"])
    return d.assign(r=d.point - d.y).groupby("h")["r"].quantile(0.9).clip(lower=0).reindex(range(1, H + 1)).fillna(0).values


def train_fold1_head(z, h, cdf, bucket, tr_end):
    avail = set(cdf.loc[cdf.sector == z, "origin"])
    tr = [t for t in HY.season_origins(z, h) if t <= tr_end - pd.Timedelta(hours=H) and t in avail]
    _, x, c, p, y = HY.build_xy(z, h, tr, cdf, bucket, True)
    return HY.train_head(x, c, p, y)[0]


def lower_bounds(kind, z, hs, t, cands, ctx):
    """Return [K,H] lower bounds and [K,H] medians for each candidate."""
    if kind == "Physics":
        out = []
        for lit in cands:
            hh = hs.copy()
            hh.loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=H), "liters"] = lit
            _, th0, I, E, _ = PH.arrays(hh, [t])
            with torch.no_grad():
                out.append(ctx["bucket"](th0, I, E)[0].numpy())
        med = np.array(out)
        return med - ctx["margin"][None], med
    if kind == "RACER-Irr":
        # counterfactual-trained head: Chronos at the no-irrigation plan, physics/feature paths per candidate
        cq = chronos_batch(hs, t, cands[:1])[0]
        cdf = P.pred_frame(z, 0, t, cq[:, 4], cq).assign(sector=z)
        lo, med = [], []
        for lit in cands:
            hh = hs.copy()
            hh.loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=H), "liters"] = lit
            keep, x, c, p, _ = HY.build_xy(z, hh, [t], cdf, ctx["bucket"], True)
            with torch.no_grad():
                q, _ = ctx["racer"](x, c, p)
            lo.append(q[0, :, 0].numpy()); med.append(q[0, :, 4].numpy())
        return np.array(lo), np.array(med)
    if kind == "Ensemble-BPT":
        cq = ensemble_q(hs, t, cands)
        u_beh = behaviour_policy(z, hs, t, ctx)
        _, med_p = lower_bounds("Physics", z, hs, t, cands + [u_beh], ctx)
        shift = med_p[:-1] - med_p[-1:]
        return cq[None, :, 0] + shift, cq[None, :, 4] + shift
    if kind == "Chronos-BPT":
        # Behaviour-Policy Transport: the FM forecast is read as the outcome under the logged (behaviour)
        # policy; physics transports it to candidate action u:  q(u) = q_FM + p(u) - p(u_beh).
        cq = chronos_batch(hs, t, cands[:1])[0]
        u_beh = behaviour_policy(z, hs, t, ctx)
        _, med_p = lower_bounds("Physics", z, hs, t, cands + [u_beh], ctx)
        shift = med_p[:-1] - med_p[-1:]
        return cq[None, :, 0] + shift, cq[None, :, 4] + shift
    if kind == "PhyChronos-Delta":
        cq = chronos_batch(hs, t, cands[:1])
        cdf = P.pred_frame(z, 0, t, cq[0][:, 4], cq[0]).assign(sector=z)
        hh = hs.copy()
        hh.loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=H), "liters"] = 0.0
        keep, x, c, p, _ = HY.build_xy(z, hh, [t], cdf, ctx["bucket"], True)
        with torch.no_grad():
            q0 = ctx["head"](x, c, p)[0][0].numpy()
        _, med_p = lower_bounds("Physics", z, hs, t, cands, ctx)
        eff = med_p - med_p[:1]
        return q0[None, :, 0] + eff, q0[None, :, 4] + eff
    cq = chronos_batch(hs, t, cands)
    if kind == "Chronos-2":
        return cq[:, :, 0], cq[:, :, 4]
    lo, med = [], []
    for k, lit in enumerate(cands):
        hh = hs.copy()
        hh.loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=H), "liters"] = lit
        cdf = P.pred_frame(z, 0, t, cq[k][:, 4], cq[k]).assign(sector=z)
        keep, x, c, p, _ = HY.build_xy(z, hh, [t], cdf, ctx["bucket"], True)
        with torch.no_grad():
            q, _ = ctx["head"](x, c, p)
        lo.append(q[0, :, 0].numpy()); med.append(q[0, :, 4].numpy())
    return np.array(lo), np.array(med)


def behaviour_policy(z, hs, t, ctx):
    """Roll the farm's logged hysteresis rule (start/stop thresholds, 06-18 h, 60 min/h) forward on the
    physics model from the current state; returns the implied 24-h liters vector."""
    t_ = C.THRESH[z]
    lit = np.zeros(H)
    hh = hs.copy()
    fut = hh.loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=H)].index
    _, th0, I, E, _ = PH.arrays(hh, [t])
    th = float(th0[0])
    valve = bool(hh["liters"].get(t, 0) > 0)
    for j in range(H):
        hour = (t + pd.Timedelta(hours=j)).hour
        if th < t_["start"]:
            valve = True
        if th >= t_["stop"]:
            valve = False
        lit[j] = 60 * t_["flow"] * ctx.get("pib_scale", 1.0) if (valve and 6 <= hour < 18) else 0.0
        I2 = I.clone()
        I2[0, PH.NPAST:] = torch.tensor(lit, dtype=torch.float32)
        with torch.no_grad():
            th = float(ctx["bucket"](th0, I2, E)[0, j])
    return lit


def wx_perturb(hs, ts, z):
    """Controller's view of the next 24 h with day-ahead forecast errors. Same seed per (sector, day) for every controller,
    so comparisons stay paired. Errors: ET0 and radiation x(1+e), e~N(0,0.2); temperature +N(0,1.5) degC;
    humidity +N(0,8) %; wind x(1+N(0,0.3)). Magnitudes follow typical day-ahead NWP errors."""
    g = np.random.default_rng([C.SEED, z, ts.dayofyear])
    e_et, e_t, e_h, e_w = g.normal(0, 0.2), g.normal(0, 1.5), g.normal(0, 8), g.normal(0, 0.3)
    hh = hs.copy()
    fut = slice(ts + pd.Timedelta(hours=1), ts + pd.Timedelta(hours=H))
    hh.loc[fut, "et0"] = hh.loc[fut, "et0"] * max(0.0, 1 + e_et)
    if "weather_radiation" in hh:
        hh.loc[fut, "weather_radiation"] = hh.loc[fut, "weather_radiation"] * max(0.0, 1 + e_et)
    if "weather_temp" in hh:
        hh.loc[fut, "weather_temp"] = hh.loc[fut, "weather_temp"] + e_t
    if "weather_humidity" in hh:
        hh.loc[fut, "weather_humidity"] = (hh.loc[fut, "weather_humidity"] + e_h).clip(0, 100)
    if "weather_wind_speed" in hh:
        hh.loc[fut, "weather_wind_speed"] = hh.loc[fut, "weather_wind_speed"] * max(0.0, 1 + e_w)
    return hh


def run(z, plant_kind, ctrl, h, plant_model, ctx):
    a, b = P.season_window(z)
    fl = P.folds(z, h)
    ev_start, ev_end = (fl[0]["test_start"], fl[0]["test_end"]) if CALIB else (fl[1]["test_start"], fl[3]["test_end"])
    plant = E8.Plant(plant_kind, plant_model, z, NOISE)
    t_ = C.THRESH[z]
    flow = t_["flow"]
    idx = h.loc[ev_start:ev_end].index
    et0 = h["et0"].reindex(idx).fillna(0).values
    hs = h.copy()
    th = float(h["sm_f"].loc[ev_start])
    valve, day_min, log, decisions = False, 0, [], []
    for k, ts in enumerate(idx):
        ok = 6 <= ts.hour < 18
        if ctrl == "Fixed-interval":
            u = float(min(60, ctx["fixed_min"])) if ts.hour == 8 else 0.0
        elif ctrl == "EDML":
            if ts.hour == 6:
                from e2_baselines import features
                x = features(hs, pd.DatetimeIndex([ts]), np.array([H])).iloc[0]
                x["sm"] = th
                day_min = E8.edml_choose(ctx["edml"], x, flow, z)
            u = float(min(60, day_min)) if ok else 0.0
            day_min = max(0, day_min - u)
        elif ctrl == "Hysteresis-MADP":
            # farm rule with agronomically consistent thresholds: start at MADP, stop at FC (changes sector 5 only)
            if th < t_["MADP"]:
                valve = True
            if th >= t_["FC"]:
                valve = False
            u = 60.0 if (valve and ok) else 0.0
        elif ctrl == "Hysteresis":
            if th < t_["start"]:
                valve = True
            if th >= t_["stop"]:
                valve = False
            u = 60.0 if (valve and ok) else 0.0
        else:
            if ts.hour == 6 and k > 0:
                cands = []
                for D in DOSES:
                    lit = np.zeros(H)
                    rem = D
                    for j in range(H):            # future index j <-> sim step ts + j
                        m = min(60, rem); lit[j] = m * flow; rem -= m
                    cands.append(lit)
                lo, med = lower_bounds(ctrl, z, wx_perturb(hs, ts, z) if WXNOISE else hs, ts, cands, ctx)
                V = np.maximum(t_["MADP"] + KAPPA - lo, 0).sum(1)
                okc = np.where(V <= V.min() + 0.5)[0]
                day_min = DOSES[int(okc.min())]
                decisions.append(dict(ts=ts, dose=day_min, V=float(V[okc.min()])))
            u = float(min(60, day_min)) if ok else 0.0
            day_min = max(0, day_min - u)
        liters = u * flow
        th_next = plant.step(th, liters, et0[k], ts.hour)
        # write the simulated history into the controller's view (probe = plant state)
        nxt = ts + pd.Timedelta(hours=1)
        if nxt in hs.index:
            hs.loc[nxt, ["sm", "sm_f"]] = th_next
            hs.loc[nxt, "liters"] = liters
            if "sm_obs_frac" in hs:
                hs.loc[nxt, "sm_obs_frac"] = 1.0
        log.append(dict(ts=ts, theta=th, liters=liters))
        th = th_next
    L = pd.DataFrame(log)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    L.assign(sector=z, MADP=t_["MADP"]).to_csv(LOGDIR / f"{plant_kind}_{ctrl}_k{KAPPA:g}{TAG}{'_wx' if WXNOISE else ''}{'_pib' if PIB_CAL else ''}{'_cal' if CALIB else ''}_s{z}.csv.gz", index=False)
    return dict(sector=z, plant=plant_kind, controller=ctrl, noise=NOISE, kappa=KAPPA, perturb=PERTURB, water_L=L.liters.sum(),
                stress_h=int((L.theta < t_["MADP"]).sum()), danger_h=int((L.theta < t_["PWP"]).sum()),
                excess_h=int((L.theta > t_["FC"]).sum()),
                optimal_frac=float(((L.theta >= t_["MADP"]) & (L.theta < t_["FC"])).mean()),
                drainage=plant.drain, hours=len(L), n_decisions=len(decisions),
                mean_dose_min=float(np.mean([d["dose"] for d in decisions])) if decisions else np.nan)


PLANT_LOSO = "--plant-loso" in sys.argv
PLANT_SINGLE = "--plant-single" in sys.argv     # structurally different plant: single-store bucket, full season
PERTURB = sys.argv[sys.argv.index("--perturb") + 1] if "--perturb" in sys.argv else ""
LOSO_FITS = {}



def q10_claim(key):
    """Work-sharing guard for run_queue10: skip a job another lane has already started."""
    import os
    d = C.RESULTS / "q10" / "claims"
    d.mkdir(parents=True, exist_ok=True)
    f = d / key
    try:
        fd = os.open(str(f), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        return True
    except FileExistsError:
        print(f"skip {key}: claimed by another lane", flush=True)
        return False

def main():
    if TAG.startswith("_rev") and not q10_claim("rev1" + TAG + ("_wx" if WXNOISE else "") + ("_pib" if PIB_CAL else "") + ("_cal" if CALIB else "") + ("_k%g" % KAPPA) + "_" + "+".join(CTRLS)):
        return
    if (TAG.startswith("_sens_") or "racerchrono" in TAG or "plantloso" in TAG) and not q10_claim("q13_e8b" + TAG + ("_noise" if NOISE else "")):
        return
    torch.manual_seed(C.SEED)
    if PLANT_LOSO:
        for o in C.PRIMARY_SECTORS:
            ho = hourly_with_et0(o)
            ao, bo = P.season_window(o)
            LOSO_FITS[o] = E8.fit_bucket(o, ho, ao, bo)
            print("plant fit", o, {k: round(v, 3) for k, v in PH.params_dict(LOSO_FITS[o]).items()}, flush=True)
    cdf = HY.chronos_all()
    rows = []
    for z in C.PRIMARY_SECTORS:
        h = hourly_with_et0(z)
        for c in P.COVS_PAST:
            h[c] = h[c].interpolate(limit_area="inside").ffill().bfill()
        a, b = P.season_window(z)
        fl = P.folds(z, h)
        tr_end = fl[1]["train_end"]
        bucket = HY.load_bucket(z, 1)
        if PERTURB:
            # physics-model error for BPT: scale (k*f) or set (k=v) one fold-1 parameter, clipped to its bounds
            prm = PH.params_dict(bucket)
            for item in PERTURB.split(","):
                if "*" in item:
                    k, f = item.split("*"); prm[k] = prm[k] * float(f)
                else:
                    k, v = item.split("="); prm[k] = float(v)
                lo, hi = PH.BOUNDS[k]
                prm[k] = float(min(max(prm[k], lo + 1e-3 * (hi - lo)), hi - 1e-3 * (hi - lo)))
            print("perturbed physics", z, {k: round(v, 3) for k, v in prm.items()}, flush=True)
            bucket = PH.Bucket(z, init=prm)
        ctx = dict(bucket=bucket, margin=phys_margin(z))
        if PIB_CAL:
            lg = rc = 0.0
            for t0 in pd.date_range(fl[0]["test_start"].normalize() + pd.Timedelta(hours=6), fl[0]["test_end"] - pd.Timedelta(hours=24), freq="1D"):
                if t0 in h.index:
                    rc += behaviour_policy(z, h, t0, ctx).sum()
                    lg += h["liters"].loc[t0 + pd.Timedelta(hours=1): t0 + pd.Timedelta(hours=H)].fillna(0).sum()
            ctx["pib_scale"] = float(np.clip(lg / rc, 0.05, 1.0)) if rc > 0 else 1.0
            print("pib_scale", z, round(ctx["pib_scale"], 3), "logged", lg, "reconstructed", rc, flush=True)
        if any(c in CTRLS for c in ("PhyChronos-Irr", "PhyChronos-Delta")):
            ctx["head"] = train_fold1_head(z, h, cdf, bucket, tr_end)
        if "RACER-Irr" in CTRLS:
            import e12_racer as RC
            from e6b_fault_aug import build_cache
            lim = tr_end - pd.Timedelta(hours=H)
            avail = set(cdf.loc[cdf.sector == z, "origin"])
            tr = [t for t in HY.season_origins(z, h) if t <= lim and t in avail]
            X, Cq, Pp, Y, CF = RC.assemble(z, h, tr, cdf, build_cache(), bucket, lim)
            ctx["racer"] = RC.train_racer(X, Cq, Pp, Y, CF, z, True, RC.assemble.last_T)
        if "EDML" in CTRLS or "Fixed-interval" in CTRLS:
            ctx["edml"] = E8.fit_edml(h, a, tr_end)
            ctx["fixed_min"] = h.loc[a:tr_end, "irr_min"].sum() / max((tr_end - a).days, 1)
        if PLANT_LOSO:
            # independently calibrated plant: median full-season parameters of the OTHER sectors,
            # with this sector's agronomic thresholds; no data of the target sector are used
            others = [PH.params_dict(LOSO_FITS[o]) for o in C.PRIMARY_SECTORS if o != z]
            med = {k: float(np.median([d[k] for d in others])) for k in others[0]}
            plants = {"A": PH.Bucket(z, init=med)}
        else:
            plants = ({"C": E8.fit_bucket(z, h, a, fl[1]["test_start"], "linstress")} if PLANT_C else
                      {"S": E8.fit_bucket(z, h, a, b, "single")} if PLANT_SINGLE else {"A": E8.fit_bucket(z, h, a, b), "B": E8.fit_sim_b(h)})
        for pk, pm in plants.items():
            if pk not in PLANTS:
                continue
            for ctrl in CTRLS:
                r = run(z, pk, ctrl, h, pm, ctx)
                rows.append(r)
                print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
                pd.DataFrame(rows).to_csv(OUT / f"e8b_results{'_noise' if NOISE else ''}{TAG}{'_wx' if WXNOISE else ''}{'_pib' if PIB_CAL else ''}{'_cal' if CALIB else ''}_k{KAPPA:g}.csv" if CALIB else OUT / f"e8b_results{'_noise' if NOISE else ''}{TAG}{'_wx' if WXNOISE else ''}{'_pib' if PIB_CAL else ''}.csv", index=False)
    R = pd.DataFrame(rows)
    print(R.groupby(["plant", "controller"])[["water_L", "stress_h", "danger_h", "optimal_frac"]]
          .agg({"water_L": "sum", "stress_h": "sum", "danger_h": "sum", "optimal_frac": "mean"}).round(2).to_string())


if __name__ == "__main__":
    main()
