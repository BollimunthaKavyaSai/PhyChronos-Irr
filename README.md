# PhyChronos-Irr: implementation, data and results

This repository contains the code, datasets and outputs for the paper *Physics-Guided Correction of Time-Series Foundation Models for Irrigation Decisions under Policy Confounding, Evaluated in Greenhouse Simulation* (MDPI AgriEngineering, manuscript agriengineering-4792053, revision 1). The release used in the revised paper is tagged `v1.1-revision1`.

All irrigation-decision results come from simulation; no field trial was performed.

Contributions as numbered in the revised paper:
- **C1** – data audit and leakage-free rolling-origin benchmark (24 models, 1,711 forecast origins).
- **C2** – diagnosis of policy confounding: forecasters fitted to logs of a threshold rule do not respond correctly to other doses.
- **C3** – two physics-guided corrections: Behaviour-Policy Transport (BPT, training-free) and RACER-Irr (counterfactual training under physical-consistency constraints), with the PhyChronos-Irr fusion head as implementation vehicle.

## Folder layout

| Path | Contents |
|---|---|
| `src/` | All implementation code (one script per experiment; see the table below) |
| `data/raw/primary_c837v6p8ph/extracted/` | Main dataset: Arnesano greenhouse, 2025, Mendeley Data https://doi.org/10.17632/c837v6p8ph.2 |
| `data/raw/secondary/cjb4vy4mzj/` | External-farm dataset, Mendeley Data https://data.mendeley.com/datasets/cjb4vy4mzj |
| `data/processed/` | Corrected hourly data produced by `build_dataset.py` (`zone_1..5.csv`) and `fetch_weather.py` (`era5_hourly_extra.csv`) |
| `results/` | All experiment outputs (CSV files and logs); `results/e2/preds/` holds every model's forecasts |
| `paper/figures/` | All figures used in the manuscript |
| `external/Time-Series-Library/` | Third-party library used for the deep baselines (github.com/thuml/Time-Series-Library) |
| `requirements.txt` | Python packages used |
| `src/requirements-lock-linux.txt` | Exact pinned environment of the revision runs (Python 3.12.3, CPU-only PyTorch, Ubuntu/WSL) |
| `results/rev1/` | Revision 1 closed-loop results: hourly logs of every run, bootstrap tables, risk-margin calibration sweep and selection |

## Setup

Use Python 3.11 or 3.12. To reproduce the revision runs exactly, install the pinned environment instead: `pip install -r src/requirements-lock-linux.txt` (Python 3.12.3; no GPU is needed).

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
```

The foundation models are downloaded automatically from Hugging Face on first use:
- `amazon/chronos-2`
- `google/timesfm-2.5-200m-pytorch`
- `Salesforce/moirai-2.0-R-small`
- `NX-AI/TiRex`

After the first download, set `HF_HUB_OFFLINE=1` to run offline. Run every script from inside `src/`. The scripts find all paths relative to this folder.

Set `CAUSAL_EC=1` for every run. With this setting, an EC (electrical conductivity) gap that is still open at a forecast origin is forward-filled from the last observation instead of being interpolated towards a later reading, so no model input uses information from after the origin. All results in the paper were produced with `CAUSAL_EC=1`; `src/run_queue13.sh` reruns every affected experiment in this mode.

## Scripts

| Step / experiment | Script(s) | Main outputs |
|---|---|---|
| Configuration (paths, agronomic thresholds, seed) | `config.py` | – |
| C1: corrected dataset (data audit) | `build_dataset.py`, `fetch_weather.py` | `data/processed/` |
| E1: protocol audit / EDML reproduction | `e1_reproduce.py [--season]` | `results/e1/` |
| E2: forecasting benchmark | `e2_panel.py` (protocol), `e2_baselines.py`, `e2_foundation.py <chronos2\|chronos2cov\|timesfm\|moirai2\|tirex>`, `e2_deep.py <models>`, `e2_eval.py` | `results/e2/` |
| E3: dual-store physics model | `physics.py`, `e3_physics.py` | `results/e3/params_*.csv` |
| C3: PhyChronos-Irr fusion head (+ E9 ablations) | `e3_hybrid.py [--no-physics] [--no-fault] [--single]` | `results/e2/preds/` |
| E3b/E3c: action sensitivity, dose-response | `e3b_action_sensitivity.py`, `e3c_dose_response.py` | `results/e3/` |
| E4: identifiability | `e4_identifiability.py` | `results/e3/e4_*.csv` |
| E5: unseen sector, post-season | `e5_generalization.py` | `results/e5/` |
| E6: sensor faults, fault augmentation | `e6_faults.py`, `e6b_fault_aug.py [--no-physics]` | `results/e6/` |
| E7: conformal calibration | `e7_conformal.py <models>` | `results/e7/` |
| E8: closed-loop control (simulators, reference controllers) | `e8_control.py --validate`, `e8_refs.py` | `results/e8/` |
| C2/C3: same planner with different forecasters, BPT (C3), risk sweep, process noise | `e8b_forecaster_mpc.py [--ctrls ...] [--plants A] [--kappa k] [--noise] [--tag t]`, `e8b_summary.py`, `e8_pareto.py` | `results/e8/` |
| E8: plant A-ind, calibrated on the other sectors (main result in revision 1) | `e8b_forecaster_mpc.py --plant-loso --plants A --ctrls Fixed-interval,Hysteresis,EDML,Physics,Chronos-2,Chronos-BPT,RACER-Irr --tag _plantloso` | `results/e8/e8b_results_plantloso*.csv` (Table 7 and Table S16); add `--kappa k` for the risk sweep |
| E8: sensitivity of BPT to physics-model errors | `e8b_forecaster_mpc.py --plants A --ctrls Chronos-BPT --perturb alpha*0.5 --tag _sens_alphax0.5` (also `alpha*2`, `c*0.7`, `c*1.4`, `d*0.5`, `d*2`, `r=0.2`, `r=0.9`, `beta=0.2`, `beta=0.9`) | `results/e8/e8b_results_sens_*.csv` (Table S18) |
| E13: Ensemble-BPT (BPT on the five-TSFM ensemble) | `e13_ensemble.py` (benchmark and bootstrap), `run_queue9.sh` (closed loop, `--ctrls Ensemble-BPT`) | `results/e2/e13_ensemble_stats.csv`, `results/e2/preds/TSFM-Ensemble.csv.gz`, `results/e8/e8b_results_*ensbpt*.csv` |
| E14: ensemble backbone for the fusion heads | `e14_ens_backbone.py <chronos2|tirex|moirai2|timesfm>`, then `e3_hybrid.py --backbone-ens --name PhyChronos-Irr-Ens` and `e12_racer.py ens` | `results/e14/`, `results/e2/preds/PhyChronos-Irr-Ens.csv.gz`, `results/e2/preds/RACER-Irr-Ens.csv.gz` |
| E10: data efficiency | `e10_data_efficiency.py` | `results/e10_data_efficiency.csv` |
| E11: external farm | `e11_external.py` | `results/e11/` |
| E12: RACER-Irr (C3) and component ablations (chronological early-stopping split; closed-loop reruns merged with `merge_racer_chrono.py`) | `e12_racer.py [full\|nocf\|nomono\|noband\|nocaus\|nosat\|nofa]`, then `e2_eval.py` | `results/e12/racer_dose.csv`, `results/e2/e12_ablation_metrics.csv`, `results/e2/preds/` |
| Statistics (block bootstrap) | `stats_bootstrap.py` | `results/stats_*.csv` |
| Figures | `figures.py`, `fig_architecture.py`, `fig_clear.py`, `fig_review.py`, `fig_rev_plants.py` | `paper/figures/` |
| Job queues used on the 8 GB machine | `run_queue*.sh` | logs in `results/` |

## Where the proposed methods are implemented
- **Behaviour-Policy Transport (BPT):** in `src/e8b_forecaster_mpc.py`, function `behaviour_policy` and the controller `Chronos-BPT` in `lower_bounds`.
- **RACER-Irr:** in `src/e12_racer.py`, functions `cf_set`, `racer_loss` and `train_racer`.
- **PhyChronos-Irr fusion head:** in `src/e3_hybrid.py`, class `Head`.
- **Dual-store soil-water model:** in `src/physics.py`, class `Bucket`.

The random seed is 42 throughout.

## Suggested order to reproduce everything
1. `build_dataset.py`, then `fetch_weather.py`.
2. `e1_reproduce.py` and `e1_reproduce.py --season`.
3. `e2_baselines.py`, `e2_foundation.py` (one call per model), `e2_deep.py`, then `e3_physics.py` and `e3_hybrid.py`.
4. `e3b`, `e3c`, `e4`, `e5`, `e6`, `e6b`, `e7`, `e10`, `e11` and `e12`, then `e2_eval.py` and `stats_bootstrap.py`.
5. `e8_control.py --validate`, `e8_refs.py`, `e8b_forecaster_mpc.py` (the runs described in the paper), `e8b_summary.py` and `e8_pareto.py`.
6. `figures.py`, `fig_architecture.py` and `fig_rev_plants.py`.
7. Revision 1 closed-loop runs and tables: `bash run_revision1.sh` (see below).

Datasets: CC BY 4.0, by their original authors (see the Data Availability Statement in the paper).

## Revision 1 (release `v1.1-revision1`)

The revision adds the following, all reproducible with `bash src/run_revision1.sh` (run from `src/`); the forecasting pipeline is reproduced in README order by `bash src/run_forecasting.sh`.

| Addition | Script | Output |
|---|---|---|
| Three simulated plants: A (full-season fit), A-ind (`--plant-loso`, parameters of the other sectors) and C (`--plant-c`, single store, linear stress, calibrated before the evaluation window) | `e8b_forecaster_mpc.py` | `results/rev1/logs/`, `results/rev1/closed_loop_bootstrap*.csv` |
| Farm rule with corrected thresholds (Hysteresis-MADP) | `e8b_forecaster_mpc.py` | same |
| Paired moving-block bootstrap over sector-days (7-day blocks, B = 2000) | `rev_cl_stats.py`, `rev_tables.py` | `results/rev1/closed_loop_bootstrap*.csv` |
| Risk margin selected on the fold-0 test window before the evaluation window (`--calib`); rule fixed in `results/rev1/kappa_selection_rule.txt` | `rev_ksel.py` | `results/rev1/kappa_calibration_sweep.csv`, `results/rev1/kappa_selection.csv` |
| Weather-forecast error (`--wxnoise`) and behaviour-policy rescaling (`--pib-cal`) | `e8b_forecaster_mpc.py`, `rev_pib.py` | `results/rev1/` |
| Simulator validation with day-level bootstrap, origin-shift analysis, extended-budget deep baselines | `rev_simval.py`, `rev_shift.py`, `rev_deeplong.py` | `results/rev1/` |
| Revision figure (three plants) | `fig_rev_plants.py` | `paper/figures/fig_rev_plants.png` |

### Main results of revision 1

Totals over sectors 1, 2, 4 and 5 in three simulated plants (A: full-season calibration; A-ind: parameters of the other sectors; C: single store, linear stress, calibrated before the evaluation window). Water in m³ / stress hours below MADP. Proposed planners at the risk margin κ selected on the fold-0 window before the evaluation window (`results/rev1/kappa_selection.csv`).

| Controller | Plant A | Plant A-ind | Plant C |
|---|---|---|---|
| Farm rule (logged) | 51.9 / 1,366 | 54.7 / 1,391 | 43.7 / 1,366 |
| Farm rule (corrected thresholds) | 57.0 / 65 | 66.7 / 287 | 49.0 / 100 |
| Physics planner (selected κ) | 40.9 / 84 | 52.9 / 270 | 29.9 / 91 |
| Chronos-2 planner, no correction | 2.4 / 3,928 | 10.4 / 4,081 | 0.1 / 4,652 |
| Ensemble-BPT (proposed) | 37.6 / 75 | 40.9 / 272 | 22.4 / 139 |
| Chronos-BPT (proposed) | 36.4 / 176 | 41.8 / 272 | 24.1 / 157 |
| RACER-Irr (proposed) | 35.5 / 507 | 39.7 / 272 | 23.6 / 118 |

- BPT ends the under-irrigation of the foundation-model planner on all three plants (stress hours −58 % to −89 % at κ = 0).
- Against the farm's logged rule, the proposed planners use 24–49 % less water with 859–1,291 fewer stress hours (all 95 % block-bootstrap intervals exclude zero).
- Against the farm rule with corrected thresholds they use 34–54 % less water; Ensemble-BPT has equal stress on plant A (+10 h, interval includes zero), fewer stress hours on plant A-ind (−15 h) and more on plant C (+39 h).
- Forecasting: the five-model TSFM ensemble has the lowest MAE (2.993 points, horizons 1–24 h) of 24 models; deep baselines are resource-constrained (see the paper, Section 2.12).

Full intervals: `results/rev1/closed_loop_bootstrap*.csv`.
