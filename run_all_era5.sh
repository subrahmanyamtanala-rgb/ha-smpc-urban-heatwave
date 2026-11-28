#!/bin/bash
# Stages used to regenerate all results with ERA5 weather (each stage < 2.5 h on 2 cores); run 1-5, 7 and 8, then 6
set -e
case "$1" in
  1) python3 run_experiments.py 10 && python3 rerun_rbc.py ;;
  2) python3 run_revision.py ;;
  3) python3 validate_building.py && rm -f results/metrics_rev2.jsonl && python3 run_revision2.py ;;
  4) python3 eplus_validate.py && python3 eplus_identify.py && python3 cosim_eplus.py 20 ;;
  5) python3 cosim_eplus.py 20 backoff && python3 cosim_eplus.py 10 tlo23 ;;
  7) rm -f results/metrics_stress.jsonl && python3 run_stress.py ;;
  8) rm -f results/metrics_stress2.jsonl && python3 run_stress2.py ;;
  6) python3 era5_events.py && python3 make_figures.py && python3 analyse_revision.py && python3 analyse_eplus.py \
     && python3 analyse_stress.py && python3 analyse_stress2.py && python3 sync_tables.py && python3 audit_implementation.py && (cd paper && ./build.sh) ;;
esac
