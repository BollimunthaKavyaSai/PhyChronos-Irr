#!/usr/bin/env bash
# One-click reproduction of all closed-loop results of revision 1 (Linux; run from src/).
# Environment: pip install -r requirements-lock-linux.txt  (Python 3.12)
# Outputs: results/rev1/logs (hourly logs), results/e8 (per-run totals), results/rev1/*.csv,
#          paper/build/rev_main_table.md, rev_sel_table.md, supp_S16.md, supp_S22.md, paper/figures/fig_rev_plants.png
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
ALL=Hysteresis,Hysteresis-MADP,Fixed-interval,EDML,Chronos-2,Physics,Chronos-BPT,Ensemble-BPT,RACER-Irr
BPT=Chronos-BPT,Ensemble-BPT,RACER-Irr
REF=Physics,Hysteresis,Hysteresis-MADP

# 1. three plants at the predetermined margin kappa = 0
$PY e8b_forecaster_mpc.py --plants A --ctrls $ALL --tag _revA                  # plant A
$PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls $ALL --tag _revL     # plant A-ind
$PY e8b_forecaster_mpc.py --plant-c --plants C --ctrls $ALL --tag _revC        # plant C

# 2. scenarios: weather-forecast error, rescaled behaviour policy, margins on plant C
$PY e8b_forecaster_mpc.py --plants A --ctrls Physics,Chronos-2,Chronos-BPT,Ensemble-BPT --wxnoise --tag _revA
$PY e8b_forecaster_mpc.py --plants A --ctrls Chronos-BPT,Ensemble-BPT --pib-cal --tag _revA
$PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Chronos-BPT,Ensemble-BPT --pib-cal --tag _revL
$PY e8b_forecaster_mpc.py --plant-c --plants C --ctrls $BPT --kappa 3 --tag _revC
$PY e8b_forecaster_mpc.py --plant-c --plants C --ctrls Physics --kappa -3 --tag _revC

# 3. risk-margin selection on the calibration window (fold-0 test window, before the evaluation window)
for k in -6 -4.5 -3 -1.5 0 1.5 3; do
  $PY e8b_forecaster_mpc.py --calib --plants A --ctrls $REF --kappa $k --tag _revA
  $PY e8b_forecaster_mpc.py --calib --plant-loso --plants A --ctrls $REF --kappa $k --tag _revL
  $PY e8b_forecaster_mpc.py --calib --plant-c --plants C --ctrls $REF --kappa $k --tag _revC
done
for k in 0 1.5 3 4.5 6; do
  $PY e8b_forecaster_mpc.py --calib --plants A --ctrls $BPT --kappa $k --tag _revA
  $PY e8b_forecaster_mpc.py --calib --plant-loso --plants A --ctrls $BPT --kappa $k --tag _revL
  $PY e8b_forecaster_mpc.py --calib --plant-c --plants C --ctrls $BPT --kappa $k --tag _revC
done
$PY rev_ksel.py                                   # writes results/rev1/kappa_selection.csv

# 4. evaluation window at the selected margins
$PY - <<'EOF' > /tmp/sel_jobs.sh
import pandas as pd
S = pd.read_csv("../results/rev1/kappa_selection.csv")
S = S[S.kappa != 0]
flag = {"A": "--plants A --tag _revA", "A-ind": "--plant-loso --plants A --tag _revL", "C": "--plant-c --plants C --tag _revC"}
for (p, k), g in S.groupby(["plant", "kappa"]):
    print(f"$PY e8b_forecaster_mpc.py {flag[p]} --ctrls {','.join(sorted(g.controller))} --kappa {k:g}")
EOF
source /tmp/sel_jobs.sh

# 5. tables, bootstrap intervals and figure
$PY rev_tables.py
$PY fig_rev_plants.py
$PY rev_simval.py
$PY rev_pib.py
$PY rev_shift.py
