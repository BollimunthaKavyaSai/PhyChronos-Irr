$PY e8b_forecaster_mpc.py --plants A --tag _revA --ctrls Chronos-BPT,RACER-Irr --kappa 1.5 > $L/sel_A_k1.5_qf.log 2>&1
$PY e8b_forecaster_mpc.py --plants A --tag _revA --ctrls Ensemble-BPT --kappa 3 > $L/sel_A_k3_qf.log 2>&1
$PY e8b_forecaster_mpc.py --plant-loso --plants A --tag _revL --ctrls RACER-Irr --kappa 1.5 > $L/sel_A-ind_k1.5_qf.log 2>&1
$PY e8b_forecaster_mpc.py --plant-loso --plants A --tag _revL --ctrls Chronos-BPT,Ensemble-BPT --kappa 3 > $L/sel_A-ind_k3_qf.log 2>&1
$PY e8b_forecaster_mpc.py --plant-c --plants C --tag _revC --ctrls Chronos-BPT,Ensemble-BPT,RACER-Irr --kappa 1.5 > $L/sel_C_k1.5_qf.log 2>&1
