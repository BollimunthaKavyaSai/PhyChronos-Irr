#!/usr/bin/env bash
cd "$(dirname "$0")"
export CAUSAL_EC=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1
PY=../.venv/Scripts/python
L=../results/q13
$PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Fixed-interval,Hysteresis,EDML,Physics,Chronos-2,Chronos-BPT,RACER-Irr --tag _plantloso > $L/ploso_D2.log 2>&1
for k in 1.5 3; do $PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Chronos-BPT --kappa $k --tag _plantloso_k$k > $L/ploso_k${k}_D2.log 2>&1; done
$PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls RACER-Irr --kappa 3 --tag _plantloso_racer_k3 > $L/ploso_racer_k3_D2.log 2>&1
$PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Ensemble-BPT --tag _plantloso_ensbpt > $L/ploso_ens_k0_D2.log 2>&1
$PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Ensemble-BPT --kappa 3 --tag _plantloso_ensbpt_k3 > $L/ploso_ens_k3_D2.log 2>&1
for p in "beta=0.9" "beta=0.2" "r=0.9" "r=0.2" "d*2" "d*0.5" "c*1.4" "c*0.7" "alpha*2" "alpha*0.5"; do t=$(echo "$p" | tr '*=' 'xe'); $PY e8b_forecaster_mpc.py --plants A --ctrls Chronos-BPT --perturb "$p" --tag "_sens_$t" > $L/sens_${t}_D2.log 2>&1; done
echo D2_DONE >> $L/status
