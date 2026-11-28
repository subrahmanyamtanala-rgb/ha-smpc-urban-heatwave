# HA-SMPC: heatwave-aware scenario MPC for an urban residence with PV, battery and V2B

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24624783.svg)](https://doi.org/10.5281/zenodo.24624783)

Code and data accompanying the manuscript *"When does a stochastic outage reserve pay off? Scenario-based model predictive control of residential cooling with battery and vehicle-to-building support during urban heatwaves"* (submitted to *Energy and Buildings*).

## Contents

| File | Purpose |
|---|---|
| `data/era5_vizag_raw.txt` | Hourly ERA5-Land air temperature and ERA5 irradiance for the 20 Visakhapatnam heatwave events (2005-2024), compact encoding with checksums |
| `era5_events.py` | Event table (`paper/tab_era5.tex`) and figure (`fig_era5.pdf`) |
| `hwsmpc.py` | Models (boundary-condition chain, 2R2C envelope, AC, PV, battery, EV), HA-SMPC and benchmark controllers, Kalman filter, real-time dispatch, metrics |
| `run_experiments.py` | Monte-Carlo closed-loop study (Cases A and B, ablations, scenario-count sensitivity, no-UHI counterfactual) |
| `run_revision.py` | Revision experiments: seeds 11-20, DMPC-rural, risk/outage sensitivity, outage patterns C/D, mismatch, COP slope, UHI strength, comfort limits, timing |
| `analyse_revision.py` | Paired-bootstrap statistics, sensitivity tables, `fig_risk.pdf`, `fig_robust.pdf` |
| `rerun_rbc.py` | Re-runs the rule-based baseline after retuning |
| `refmodel.py` | Independent 12-state finite-volume model of the same construction (alternative plant) |
| `validate_building.py` | 2R2C vs 12-state model: free-floating, cooling replay, cooling-loss tests; grey-box identification |
| `run_stress.py` | Harsher conditions (ERA5 + 1.5 K, ERA5 + 3 K, uninsulated archetype; 20 realisations) with DMPC + back-off, DMPC + battery reserve and risk-parameter variants |
| `analyse_stress.py` | Tables `tab_stress`, `tab_stress_stats` and `fig_stress.pdf` |
| `run_stress2.py` | Follow-up stress tests: night outages outside the DR window, reserve size and penalty, back-off + reserve, battery capacity |
| `analyse_stress2.py` | Tables `tab_stress_night` (paper) and `tab_stress_design` (Supplementary) |
| `run_revision2.py` | Second-round experiments: 12-state plant, uninsulated archetype (10 realisations), constructed heatwave (not used in the paper), dispatch order, terminal values, comfort weight, condenser increments, 0.5 K back-off |
| `eplus_validate.py` | Builds an EnergyPlus 24.1 model of the residence; open-loop comparison of all reduced models with EnergyPlus |
| `eplus_identify.py` | Identifies the 2R2C parameters from EnergyPlus data (realisation 2) and tests on realisation 1 |
| `cosim_eplus.py` | Closed-loop co-simulation with EnergyPlus as the thermal plant (EnergyPlus Python API) |
| `analyse_eplus.py` | Tables, paired statistics and figure for the co-simulation |
| `audit_implementation.py` | 35 automated checks that the code implements the published equations; reproducibility check |
| `make_graphical_abstract.py` | Graphical abstract (`paper/figures/graphical_abstract.pdf/.png`) from the result summaries |
| `make_figures.py` | Figures (`paper/figures/*.pdf`), LaTeX result tables and `results/summary.json` |
| `results/metrics.jsonl` | Metrics per run, seeds 1-10 |
| `results/metrics_rev.jsonl` | Metrics per run, first revision (526 runs) |
| `results/metrics_rev2.jsonl` | Metrics per run, second revision (440 runs) |
| `results/metrics_eplus.jsonl` | Metrics per closed-loop EnergyPlus co-simulation run |
| `results/traj_*.npz` | Closed-loop trajectories for seed 1 |

## Reproduce

```bash
pip install numpy scipy matplotlib cvxpy highspy
python era5_events.py
python run_experiments.py 10      # ~25 min on 2 CPU cores
python rerun_rbc.py
python run_revision.py            # ~95 min on 2 CPU cores
python run_revision2.py           # ~75 min
python run_stress.py               # ~2.5 h
python analyse_stress.py
python run_stress2.py              # ~1 h
python analyse_stress2.py
python validate_building.py
# EnergyPlus 24.1 (Linux tarball from github.com/NREL/EnergyPlus/releases) unpacked so that ../eplus/EP/energyplus exists
python eplus_validate.py
python eplus_identify.py
python cosim_eplus.py 20          # ~45 min
python cosim_eplus.py 20 backoff  # ~15 min
python make_figures.py
python sync_tables.py   # fills the generated tables in paper/ (manuscript source not included)
python analyse_revision.py
python analyse_eplus.py
python audit_implementation.py    # all checks must print PASS
```

## Notes on the data

**Weather** is reanalysis for Visakhapatnam, India: ERA5-Land 2-m air temperature (0.1 deg, 17.70N 83.20E) and ERA5
global horizontal irradiance (0.25 deg, 17.75N 83.25E), hourly, retrieved from the Open-Meteo historical-weather API
on 8 Nov 2026. For each pre-monsoon season (Apr-Jun) 2005-2024 the hottest four consecutive days were found by the
mean daily maximum; a 10-day window starting two days earlier is stored. Realisation i uses year 2004 + i.
`hwsmpc.WEATHER = 'synthetic'` restores the constructed heatwave of the earlier version.

Encoding in `data/era5_vizag_raw.txt`: per hour four base-36 characters, `round(10*T)-150` and `GHI` (W/m2), two
characters each; the checksum on every line is sum(7*a + g) and is verified on load.

Load, EV behaviour and plant perturbations are **synthetic**. The urban-heat-island and condenser-microclimate
increments are parametric models informed by the literature, not CFD or mesoscale model output.

Python 3.13, cvxpy 1.9.3, HiGHS 1.15.1.

## Licence and data attribution

Code: MIT licence (see `LICENSE`). Simulation results and derived data: CC BY 4.0.
The weather series in `data/` contain modified Copernicus Climate Change Service information (ERA5 and ERA5-Land, 2005-2024),
retrieved through the Open-Meteo archive API. Neither the European Commission nor ECMWF is responsible for any use of this information.

## Manuscript

The scripts write figures to `paper/figures/` and LaTeX table bodies to `paper/tab_*.tex`. The manuscript source itself is not part of this repository.

## Citation

Please cite the archived release: S. Tanala, HA-SMPC: code and data, version 1.0.0, Zenodo, 2026. https://doi.org/10.5281/zenodo.24624783
