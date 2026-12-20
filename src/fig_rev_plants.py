"""Revision figure: water-stress plane on plants A, A-ind and C side by side (kappa = 0; extra kappa points where run)."""
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import glob, re
import pandas as pd
import config as C, rev_cl_stats as S
KS = C.RESULTS / "rev1" / "kappa_selection.csv"
SEL = pd.read_csv(KS) if KS.exists() else pd.DataFrame(columns=["plant", "controller", "kappa"])
PNAME = {"revA": "A", "revL": "A-ind", "revC": "C"}
FIG = C.ROOT / "paper" / "figures"
plants = [("(a) Plant A: same model family, full-season calibration", "A", "revA"),
          ("(b) Plant A-ind: parameters of the other sectors", "A", "revL"),
          ("(c) Plant C: single store, linear stress, pre-window calibration", "C", "revC")]
style = {"Hysteresis": ("Farm rule, logged thresholds", "s", "#555555"), "Hysteresis-MADP": ("Farm rule, corrected thresholds", "D", "#000000"),
         "Fixed-interval": ("Fixed interval", "v", "#999999"), "EDML": ("EDML (XGBoost)", "^", "#8c564b"),
         "Chronos-2": ("Chronos-2+cov planner", "X", "#d62728"), "Physics": ("Physics planner", "o", "#1f77b4"),
         "Chronos-BPT": ("Chronos-BPT (proposed)", "P", "#2ca02c"), "Ensemble-BPT": ("Ensemble-BPT (proposed)", "*", "#006d2c"),
         "RACER-Irr": ("RACER-Irr (proposed)", "h", "#9467bd")}
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (title, pk, tag) in zip(axes, plants):
    for c, (lab, mk, col) in style.items():
        pts = []
        ks = sorted({re.search(r"_k(-?[\d.]+)_" + tag + r"_s\d", f).group(1) for f in glob.glob(str(C.RESULTS / "rev1" / "logs" / f"{pk}_{c}_k*_{tag}_s*.csv.gz"))
                     if re.search(r"_k(-?[\d.]+)_" + tag + r"_s\d", f)}, key=float)
        for k in ks:
            d = S.daily(pk, c, f"k{k}_{tag}")
            if d is not None and d.sector.nunique() == 4:
                pts.append((float(k), d.water.sum() / 1000, d.stress.sum()))
        if not pts:
            continue
        pts.sort()
        ax.plot([p[1] for p in pts], [p[2] for p in pts], marker=mk, color=col, ms=12 if mk == "*" else 8, lw=1, ls="--", label=lab)
        q = SEL[(SEL.plant == PNAME[tag]) & (SEL.controller == c)]
        ksel = float(q.kappa.iloc[0]) if len(q) else None
        off = {"Physics": (8, -12), "Chronos-BPT": (8, 6), "Ensemble-BPT": (-38, 9), "RACER-Irr": (8, -2)}.get(c, (5, 4))
        for k, w, s in pts:
            if ksel is not None and k == ksel and k != 0:
                ax.annotate(f"κ={k:+g}", (w, s), textcoords="offset points", xytext=off, fontsize=8, color=col, weight="bold")
            if ksel is not None and k == ksel:
                ax.plot([w], [s], marker="o", ms=17, mfc="none", mec=col, mew=1.6)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("Total water applied, sectors 1, 2, 4, 5 (m³)")
    ax.set_ylabel("Stress hours (θ < MADP), sectors 1, 2, 4, 5")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
h, l = axes[0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h.append(Line2D([], [], marker="o", ms=12, mfc="none", mec="k", ls="")); l.append("margin selected before the evaluation window")
fig.legend(h, l, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
fig.tight_layout(rect=(0, 0.11, 1, 1))
fig.savefig(FIG / "fig_rev_plants.png", dpi=200)
print("saved")
