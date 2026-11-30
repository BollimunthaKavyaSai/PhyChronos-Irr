"""Replace the RACER-Irr rows of the closed-loop result files by the rerun with chronological early-stopping validation."""
import pandas as pd
import config as C

D = C.RESULTS / "e8"
PAIRS = [("e8b_results_racerchrono.csv", "e8b_results.csv"),
         ("e8b_results_noise_racerchrono.csv", "e8b_results_noise.csv"),
         ("e8b_results_racerchrono_k1.5.csv", "e8b_results_k1.5.csv"),
         ("e8b_results_racerchrono_k3.csv", "e8b_results_k3.csv"),
         ("e8b_results_plantloso_racerchrono.csv", "e8b_results_plantloso.csv"),
         ("e8b_results_plantloso_racerchrono_k3.csv", "e8b_results_plantloso_racer_k3.csv")]
for new, old in PAIRS:
    n = pd.read_csv(D / new)
    o = pd.read_csv(D / old)
    keep = o[o.controller != "RACER-Irr"]
    out = pd.concat([keep, n[n.controller == "RACER-Irr"]], ignore_index=True)[o.columns.intersection(n.columns)]
    out.to_csv(D / old, index=False)
    print(old, "RACER rows replaced:", int((n.controller == "RACER-Irr").sum()))
