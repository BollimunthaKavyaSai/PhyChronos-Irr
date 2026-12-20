#!/bin/bash
# Revision round 1: every closed-loop run with hourly logs (results/rev1/logs), new controllers, third simulator,
# weather-forecast noise, behaviour-policy check and longer-trained deep baselines. Run from src/ with CAUSAL_EC=1.
PY=${PY:-python}
L=../results/rev1/runlogs
ALL=Hysteresis,Hysteresis-MADP,Fixed-interval,EDML,Physics,Chronos-2,Chronos-BPT,RACER-Irr,Ensemble-BPT
$PY rev_pib.py > $L/pib.log 2>&1
$PY e8b_forecaster_mpc.py --plants A --ctrls $ALL --tag _revA > $L/revA.log 2>&1
$PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls $ALL --tag _revL > $L/revL.log 2>&1
$PY e8b_forecaster_mpc.py --plant-c --plants C --ctrls $ALL --tag _revC > $L/revC.log 2>&1
$PY e8b_forecaster_mpc.py --plants A --ctrls Physics,Chronos-2,Chronos-BPT,Ensemble-BPT --wxnoise --tag _revA > $L/revA_wx.log 2>&1
$PY e8b_forecaster_mpc.py --plant-c --plants C --ctrls Chronos-BPT,Ensemble-BPT,RACER-Irr --kappa 3 --tag _revC > $L/revC_k3.log 2>&1
$PY e8b_forecaster_mpc.py --plant-c --plants C --ctrls Physics --kappa -3 --tag _revC > $L/revC_km3.log 2>&1
$PY e8b_forecaster_mpc.py --plants A --ctrls Chronos-BPT,Ensemble-BPT --pib-cal --tag _revA > $L/revA_pib.log 2>&1
$PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Chronos-BPT,Ensemble-BPT --pib-cal --tag _revL > $L/revL_pib.log 2>&1
DEEP_EPOCHS=100 DEEP_PATIENCE=10 DEEP_SUFFIX=-long $PY e2_deep.py DLinear PatchTST > $L/deep_long.log 2>&1
echo REV1_DONE > $L/done.txt
