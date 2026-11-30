#!/usr/bin/env bash
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1
PY=../.venv/Scripts/python
L=../results/q12
( $PY e8b_forecaster_mpc.py --ctrls RACER-Irr --tag _racerchrono > $L/cl_main_F.log 2>&1
  $PY e8b_forecaster_mpc.py --plants A --ctrls RACER-Irr --kappa 3 --tag _racerchrono_k3 > $L/cl_k3_F.log 2>&1 ) &
( $PY e8b_forecaster_mpc.py --noise --plants A --ctrls RACER-Irr --tag _racerchrono > $L/cl_noise_F.log 2>&1
  $PY e8b_forecaster_mpc.py --plants A --ctrls RACER-Irr --kappa 1.5 --tag _racerchrono_k1.5 > $L/cl_k1.5_F.log 2>&1 ) &
( $PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls RACER-Irr --tag _plantloso_racerchrono > $L/cl_ploso_F.log 2>&1
  $PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls RACER-Irr --kappa 3 --tag _plantloso_racerchrono_k3 > $L/cl_ploso_k3_F.log 2>&1 ) &
wait
echo FAST_DONE >> $L/status
