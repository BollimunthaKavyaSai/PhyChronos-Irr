#!/usr/bin/env bash
# One-click reproduction of the data audit (C1) and the forecasting experiments (E1-E7, E9-E14) in the order of README.md.
# Run from src/. Environment: pip install -r requirements-lock-linux.txt (Python 3.12). Set CAUSAL_EC=1 (as for all results).
set -e
export CAUSAL_EC=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
PY=${PY:-python}
$PY build_dataset.py && $PY fetch_weather.py                      # corrected dataset (C1)
$PY e1_reproduce.py && $PY e1_reproduce.py --season              # E1
$PY e2_baselines.py
for m in chronos2 chronos2cov timesfm moirai2 tirex; do $PY e2_foundation.py $m; done
$PY e2_deep.py
DEEP_EPOCHS=100 DEEP_PATIENCE=10 DEEP_SUFFIX=-long $PY e2_deep.py DLinear PatchTST   # extended-budget baselines
$PY e3_physics.py && $PY e3_hybrid.py
for v in --no-physics --no-fault --single; do $PY e3_hybrid.py $v; done              # E9 ablations
$PY e3b_action_sensitivity.py && $PY e3c_dose_response.py && $PY e4_identifiability.py
$PY e5_generalization.py && $PY e6_faults.py && $PY e6b_fault_aug.py && $PY e6b_fault_aug.py --no-physics
$PY e7_conformal.py && $PY e10_data_efficiency.py && $PY e11_external.py
for v in full nocf nomono noband nocaus nosat nofa; do $PY e12_racer.py $v; done
$PY e13_ensemble.py
for b in chronos2 tirex moirai2 timesfm; do $PY e14_ens_backbone.py $b; done
$PY e3_hybrid.py --backbone-ens --name PhyChronos-Irr-Ens && $PY e12_racer.py ens
$PY e2_eval.py && $PY stats_bootstrap.py && $PY rev_deeplong.py
