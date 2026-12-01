#!/usr/bin/env bash
# Full rerun with strictly causal EC filling (CAUSAL_EC=1) of every experiment that uses EC.
cd "$(dirname "$0")"
export CAUSAL_EC=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1
PY=../.venv/Scripts/python
L=../results/q13
mkdir -p $L
SENS=("alpha*0.5" "alpha*2" "c*0.7" "c*1.4" "d*0.5" "d*2" "r=0.2" "r=0.9" "beta=0.2" "beta=0.9")
laneA() {
  $PY e2_deep.py DLinear PatchTST iTransformer TimeXer TiDE TSMixer LSTM > $L/deep.log 2>&1
  $PY e3_hybrid.py > $L/hyb.log 2>&1
  $PY e3_hybrid.py --no-physics --name Abl-noPhysics > $L/hyb_nophys.log 2>&1
  $PY e3_hybrid.py --no-fault --name Abl-noFault > $L/hyb_nofault.log 2>&1
  $PY e3_hybrid.py --single --name Abl-singleStore > $L/hyb_single.log 2>&1
  $PY e3_hybrid.py --backbone-ens --name PhyChronos-Irr-Ens > $L/phy_ens.log 2>&1
  $PY e12_racer.py ens > $L/racer_ens.log 2>&1
  $PY e6_faults.py > $L/e6.log 2>&1
  $PY e6b_fault_aug.py > $L/e6b.log 2>&1
  $PY e6b_fault_aug.py --no-physics > $L/e6b_nophys.log 2>&1
  $PY e3b_action_sensitivity.py > $L/e3b.log 2>&1
  $PY e3c_dose_response.py > $L/e3c.log 2>&1
  $PY e5_generalization.py > $L/e5.log 2>&1
  $PY e10_data_efficiency.py > $L/e10.log 2>&1
  echo A_DONE >> $L/status
}
laneB() {
  for v in main nocf nomono noband nocaus nosat nofa; do $PY e12_racer.py $v > $L/e12_$v.log 2>&1; done
  echo B_DONE >> $L/status
}
laneC() {
  $PY e8b_forecaster_mpc.py > $L/cl_main.log 2>&1
  $PY e8b_forecaster_mpc.py --noise --plants A --ctrls Hysteresis,Physics,Chronos-2,Chronos-BPT,RACER-Irr > $L/cl_noise.log 2>&1
  for k in 1.5 3; do $PY e8b_forecaster_mpc.py --plants A --ctrls Chronos-BPT,RACER-Irr --kappa $k --tag _k$k > $L/cl_k$k.log 2>&1; done
  $PY e8b_forecaster_mpc.py --plants A --ctrls Ensemble-BPT --tag _ensbpt > $L/ens_k0.log 2>&1
  $PY e8b_forecaster_mpc.py --plants A --ctrls Ensemble-BPT --kappa 3 --tag _ensbpt_k3 > $L/ens_k3.log 2>&1
  echo C_DONE >> $L/status
}
laneD() {
  until grep -q B_DONE $L/status 2>/dev/null; do sleep 120; done
  $PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Fixed-interval,Hysteresis,EDML,Physics,Chronos-2,Chronos-BPT,RACER-Irr --tag _plantloso > $L/ploso.log 2>&1
  for k in 1.5 3; do $PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Chronos-BPT --kappa $k --tag _plantloso_k$k > $L/ploso_k$k.log 2>&1; done
  $PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls RACER-Irr --kappa 3 --tag _plantloso_racer_k3 > $L/ploso_racer_k3.log 2>&1
  $PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Ensemble-BPT --tag _plantloso_ensbpt > $L/ploso_ens_k0.log 2>&1
  $PY e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Ensemble-BPT --kappa 3 --tag _plantloso_ensbpt_k3 > $L/ploso_ens_k3.log 2>&1
  for p in "${SENS[@]}"; do t=$(echo "$p" | tr '*=' 'xe'); $PY e8b_forecaster_mpc.py --plants A --ctrls Chronos-BPT --perturb "$p" --tag "_sens_$t" > $L/sens_$t.log 2>&1; done
  echo D_DONE >> $L/status
}
laneA & laneB & laneC & laneD & wait
echo Q13_DONE >> $L/status
