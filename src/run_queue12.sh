#!/usr/bin/env bash
# (1) five-TSFM ensemble backbone for the fusion heads (E14); (2) RACER-Irr with chronological early-stopping validation.
# Original preprocessing (CAUSAL_EC unset), so all other reported results stay comparable.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1
PY=../.venv/Scripts/python
L=../results/q12
mkdir -p $L
lane1() { $PY e14_ens_backbone.py tirex > $L/tirex.log 2>&1; $PY e14_ens_backbone.py moirai2 > $L/moirai2.log 2>&1; echo L1_DONE >> $L/status; }
lane2() { $PY e14_ens_backbone.py chronos2 > $L/chronos2.log 2>&1; $PY e14_ens_backbone.py timesfm > $L/timesfm.log 2>&1; echo L2_DONE >> $L/status; }
lane3() {
  for v in main nocf nomono noband nocaus nosat nofa; do $PY e12_racer.py $v > $L/e12_$v.log 2>&1; done
  $PY e8b_forecaster_mpc.py --ctrls RACER-Irr --tag _racerchrono > $L/cl_main.log 2>&1
  $PY e8b_forecaster_mpc.py --noise --plants A --ctrls RACER-Irr --tag _racerchrono > $L/cl_noise.log 2>&1
  for k in 1.5 3; do $PY e8b_forecaster_mpc.py --plants A --ctrls RACER-Irr --kappa $k --tag _racerchrono_k$k > $L/cl_k$k.log 2>&1; done
  $PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls RACER-Irr --tag _plantloso_racerchrono > $L/cl_ploso.log 2>&1
  $PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls RACER-Irr --kappa 3 --tag _plantloso_racerchrono_k3 > $L/cl_ploso_k3.log 2>&1
  echo L3_DONE >> $L/status
}
lane4() {
  until grep -q L1_DONE $L/status 2>/dev/null && grep -q L2_DONE $L/status 2>/dev/null; do sleep 120; done
  $PY -c "from e14_ens_backbone import ens_all; print(len(ens_all()))" > $L/ens_all.log 2>&1
  $PY e3_hybrid.py --backbone-ens --name PhyChronos-Irr-Ens > $L/phy_ens.log 2>&1
  $PY e12_racer.py ens > $L/racer_ens.log 2>&1
  echo L4_DONE >> $L/status
}
lane1 & lane2 & lane3 & lane4 & wait
echo QUEUE12_DONE >> $L/status
