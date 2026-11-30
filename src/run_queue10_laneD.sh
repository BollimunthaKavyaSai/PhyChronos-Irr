#!/usr/bin/env bash
# Extra lane: starts when lane A of run_queue10 has finished and takes jobs from the END of lane B's list.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1
PY=../.venv/Scripts/python
L=../results/q10
until grep -q LANE_A_DONE $L/status 2>/dev/null; do sleep 120; done
for v in nofa nosat nocaus noband nomono nocf; do $PY e12_racer.py $v > $L/e12_${v}_D.log 2>&1; done
for p in "beta=0.9" "beta=0.2" "r=0.9" "r=0.2" "d*2" "d*0.5" "c*1.4" "c*0.7" "alpha*2" "alpha*0.5"; do
  t=$(echo "$p" | tr '*=' 'xe')
  $PY e8b_forecaster_mpc.py --plants A --ctrls Chronos-BPT --perturb "$p" --tag "_sens_$t" > $L/sens_${t}_D.log 2>&1
done
echo LANE_D_DONE >> $L/status
