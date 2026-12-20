"""Build the revision closed-loop tables (main table, Table S16, Table S22) from the hourly logs."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import config as C, rev_cl_stats as S
OUTB = C.ROOT / "paper" / "build"
NAMES = {"Hysteresis": "Farm rule (logged thresholds)", "Hysteresis-MADP": "Farm rule (corrected thresholds)", "Fixed-interval": "Fixed interval",
         "EDML": "EDML (XGBoost)", "Chronos-2": "CC + Chronos-2+cov", "Physics": "CC + physics (conformal)",
         "Chronos-BPT": "CC + Chronos-BPT (proposed)", "Ensemble-BPT": "CC + Ensemble-BPT (proposed)", "RACER-Irr": "CC + RACER-Irr (proposed)"}
CTRL = list(NAMES)
RUNS = [("A", "k0_revA", None, "A"), ("A", "k0_revL", None, "A-ind"), ("C", "k0_revC", None, "C")]
EXTRA = [("A", "k0_revA_wx", "k0_revA", "A, weather-forecast error"), ("A", "k0_revA_pib", "k0_revA", "A, rescaled π_b"),
         ("A", "k0_revL_pib", "k0_revL", "A-ind, rescaled π_b"), ("C", "k3_revC", "k0_revC", "C, κ = +3"), ("C", "k-3_revC", "k0_revC", "C, κ = −3")]


def fmt(x): return f"{x:,.0f}"


rows, s16, boot = [], [], []
for plant, tag, reftag, name in RUNS + EXTRA:
    have = [c for c in CTRL if S.daily(plant, c, tag) is not None]
    if not have:
        continue
    for ref in ["Hysteresis", "Hysteresis-MADP"]:
        for sec, lab in [(None, "all"), ([1, 2, 4], "S1+S2+S4"), ([5], "S5")]:
            boot += S.compare(plant, ref, [c for c in have if c != ref], tag, sec, lab, reftag, name)
    for c in have:
        d = S.daily(plant, c, tag)
        g = d.groupby("sector").agg(w=("water", "sum"), s=("stress", "sum"))
        s16.append([name, NAMES[c]] + [f"{fmt(g.w.get(z, np.nan))} / {fmt(g.s.get(z, np.nan))}" for z in [1, 2, 4, 5]])
B = pd.DataFrame(boot)
B.to_csv(C.RESULTS / "rev1" / "closed_loop_bootstrap.csv", index=False)


def cell(plant, ctrl, lab, ref="Hysteresis"):
    r = B[(B.plant == plant) & (B.controller == ctrl) & (B.set == lab) & (B.reference == ref)]
    return None if r.empty else r.iloc[0]


main = []
for _, _, _, name in RUNS:
    for c in CTRL:
        a = cell(name, c, "all")
        if c == "Hysteresis":
            a0 = cell(name, "Hysteresis-MADP", "all")
            if a0 is None:
                continue
            w, st = a0.water_ref_L, a0.stress_ref_h
            s124 = cell(name, "Hysteresis-MADP", "S1+S2+S4").stress_ref_h; s5 = cell(name, "Hysteresis-MADP", "S5").stress_ref_h
            main.append([name, NAMES[c], f"{w/1000:.1f}", "–", fmt(st), "–", fmt(s124), fmt(s5)])
            continue
        if a is None:
            continue
        b124, b5 = cell(name, c, "S1+S2+S4"), cell(name, c, "S5")
        main.append([name, NAMES[c], f"{a.water_L/1000:.1f}", f"{a.dWater_pct:+.0f} [{a.dWater_lo:+.0f}, {a.dWater_hi:+.0f}]",
                     fmt(a.stress_h), f"{a.dStress_h:+,} [{a.dStress_lo:+,}, {a.dStress_hi:+,}]", fmt(b124.stress_h), fmt(b5.stress_h)])
M = pd.DataFrame(main, columns=["Plant", "Controller", "Water (m³)", "Δ water vs logged farm rule, % [95 % CI]", "Stress h",
                                "Δ stress h vs logged farm rule [95 % CI]", "Stress h S1+S2+S4", "Stress h S5"])


def md(df, key, cap):
    return f"[[TAB:{key}|{cap}]]\n| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n" + \
        "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))


(OUTB / "rev_main_table.md").write_text(md(M, "clmain", "Closed-loop results on the three simulated plants at the predetermined margin κ = 0 (totals over sectors 1, 2, 4 and 5 unless stated). CC = the same chance-constrained planner driven by the named forecaster. Differences relative to the farm rule with logged thresholds, with 95 % paired moving-block bootstrap intervals over sector-days (7-day blocks, B = 2000). No controller entered the danger zone (θ < PWP) on plants A and A-ind."), encoding="utf-8")
(OUTB / "supp_S16.md").write_text(md(pd.DataFrame(s16, columns=["Plant / scenario", "Controller", "Sector 1 water (L) / stress h", "Sector 2", "Sector 4", "Sector 5"]), "persectorall",
                                     "Per-sector closed-loop results for all plants and scenarios (water in litres / stress hours below MADP)."), encoding="utf-8")
Bs = B.copy()
Bs["Δ water % [CI]"] = [f"{a:+.1f} [{b:+.1f}, {c:+.1f}]" for a, b, c in zip(B.dWater_pct, B.dWater_lo, B.dWater_hi)]
Bs["Δ stress h [CI]"] = [f"{a:+,} [{b:+,}, {c:+,}]" for a, b, c in zip(B.dStress_h, B.dStress_lo, B.dStress_hi)]
Bs = Bs[["plant", "set", "reference", "controller", "water_L", "Δ water % [CI]", "p_water", "stress_h", "Δ stress h [CI]", "p_stress"]]
Bs.columns = ["Plant / scenario", "Sectors", "Reference", "Controller", "Water (L)", "Δ water % [CI]", "p (water)", "Stress h", "Δ stress h [CI]", "p (stress)"]
Bs["Reference"] = Bs["Reference"].map(lambda x: "logged" if x == "Hysteresis" else "corrected")
(OUTB / "supp_S22.md").write_text(md(Bs, "clboot", "Paired moving-block bootstrap comparisons of every controller with the farm rule with logged and with corrected thresholds (sector-day blocks of 7 days, B = 2000). p = one-sided bootstrap p-value, the share of replicates in which the controller is not better."), encoding="utf-8")
print(M.to_string(index=False))

# ---- margins selected on the calibration window (fold-0 test window; rule in results/rev1/kappa_selection_rule.txt)
KS = C.RESULTS / "rev1" / "kappa_selection.csv"
if KS.exists():
    ks = pd.read_csv(KS)
    PL = {"A": ("A", "_revA"), "A-ind": ("A", "_revL"), "C": ("C", "_revC")}
    sel, bsel = [], []
    for name, (plant, suf) in PL.items():
        k = ks[ks.plant == name].set_index("controller").kappa.to_dict()
        if not k:
            continue
        ctags = {c: f"k{v:g}{suf}" for c, v in k.items()}
        if any(S.daily(plant, c, t) is None for c, t in ctags.items()):
            continue
        base = f"k0{suf}"
        for ref, rtag in [("Hysteresis", base), ("Hysteresis-MADP", base), ("Physics", ctags["Physics"])]:
            for sec, lab in [(None, "all"), ([1, 2, 4], "S1+S2+S4"), ([5], "S5")]:
                bsel += S.compare(plant, ref, [c for c in ctags if c != ref], rtag, sec, lab, None, name, ctags)
    if bsel:
        BS = pd.DataFrame(bsel)
        BS.to_csv(C.RESULTS / "rev1" / "closed_loop_bootstrap_selected.csv", index=False)
        def g(n, c, ref, lab="all"):
            r = BS[(BS.plant == n) & (BS.controller == c) & (BS.reference == ref) & (BS.set == lab)]
            return None if r.empty else r.iloc[0]
        for name in PL:
            if g(name, "Physics", "Hysteresis-MADP") is None:
                continue
            r0 = g(name, "Physics", "Hysteresis-MADP")
            sel.append([name, NAMES["Hysteresis-MADP"], "–", f"{r0.water_ref_L/1000:.1f}", fmt(r0.stress_ref_h), "–", "–", "–", "–"])
            for c in ["Physics", "Chronos-BPT", "Ensemble-BPT", "RACER-Irr"]:
                a, p_ = g(name, c, "Hysteresis-MADP"), g(name, c, "Physics")
                kk = ks[(ks.plant == name) & (ks.controller == c)].kappa.iloc[0]
                row = [name, NAMES[c], f"{kk:+g}" if kk else "0", f"{a.water_L/1000:.1f}", fmt(a.stress_h),
                       f"{a.dWater_pct:+.0f} [{a.dWater_lo:+.0f}, {a.dWater_hi:+.0f}]", f"{a.dStress_h:+,} [{a.dStress_lo:+,}, {a.dStress_hi:+,}]"]
                row += (["–", "–"] if p_ is None else
                        [f"{p_.dWater_pct:+.0f} [{p_.dWater_lo:+.0f}, {p_.dWater_hi:+.0f}]", f"{p_.dStress_h:+,} [{p_.dStress_lo:+,}, {p_.dStress_hi:+,}]"])
                sel.append(row)
        SEL = pd.DataFrame(sel, columns=["Plant", "Controller", "κ", "Water (m³)", "Stress h", "Δ water vs corrected farm rule, % [CI]",
                                         "Δ stress h vs corrected farm rule [CI]", "Δ water vs physics planner, % [CI]", "Δ stress h vs physics planner [CI]"])
        (OUTB / "rev_sel_table.md").write_text(md(SEL, "clsel", "Closed-loop results at the risk margin κ selected for each planner on the calibration window before the evaluation window (Section 2.11; totals over sectors 1, 2, 4 and 5). Differences relative to the farm rule with corrected thresholds and to the physics planner at its own selected margin, with 95 % paired moving-block bootstrap intervals over sector-days (7-day blocks, B = 2000)."), encoding="utf-8")
        print(SEL.to_string(index=False))
