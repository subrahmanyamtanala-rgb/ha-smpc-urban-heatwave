"""Harsher conditions: when does the outage reserve pay off?  (results/metrics_stress.jsonl)

Conditions (realisations 1-20)
  era5+1.5   ERA5 air temperature shifted by +1.5 K (delta-method morphing; irradiance unchanged)
  era5+3     ERA5 air temperature shifted by +3.0 K
  uninsul    uninsulated archetype (4 TR) with the observed ERA5 weather

Case B for the full controller set, Case A for DMPC, DMPC + back-off and HA-SMPC.
Benchmarks added for a fair comparison: DMPC with a 0.5 K back-off and DMPC with a
rule-based battery reserve (>= 7 kWh in the DR window on heatwave days).
"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
import hwsmpc
from hwsmpc import Realisation, simulate, metrics, P
from run_revision import OUTAGES, ALLC
from run_revision2 import ARCH2

COND = {'era5+1.5': (1.5, {}), 'era5+3': (3.0, {}), 'uninsul': (0.0, ARCH2)}
VARIANTS = {                     # label: (controller, parameter overrides)
    'RBC': ('RBC', {}),
    'DMPC': ('DMPC', {}),
    'DMPC+bo': ('DMPC', {'backoff': 0.5}),
    'DMPC+res': ('DMPC', {'reserve_b': 7.0}),
    'HA-SMPC': ('HA-SMPC', {}),
    'HA-SMPC+bo': ('HA-SMPC', {'backoff': 0.5}),
    'HA-SMPC p0.1': ('HA-SMPC', {'p_out': 0.1}),
    'HA-SMPC p0.5': ('HA-SMPC', {'p_out': 0.5}),
    'SMPC-noCVaR': ('SMPC-noCVaR', {}),
    'SMPC-noV2B': ('SMPC-noV2B', {}),
}


def job(args):
    cond, case, var, seed = args
    shift, over0 = COND[cond]
    name, over1 = VARIANTS[var]
    over = {**over0, **over1}
    saved = {k: P.get(k) for k in over}
    saved_shift = hwsmpc.T_SHIFT
    P.update(over); hwsmpc.T_SHIFT = shift
    try:
        mk, kw = ALLC[name]
        R = Realisation(seed, outages=OUTAGES[case])
        t = time.time()
        lg = simulate(mk(), R, **kw)
        m = metrics(lg, R)
    finally:
        P.update(saved); hwsmpc.T_SHIFT = saved_shift
    m.update(cond=cond, case=case, var=var, ctrl=name, seed=seed, over=over, shift=shift, wall_s=time.time() - t)
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in m.items()}


def jobs():
    J = []
    for s in range(1, 21):
        for c in COND:
            J += [(c, 'B', v, s) for v in VARIANTS]
            J += [(c, 'A', v, s) for v in ('DMPC', 'DMPC+bo', 'HA-SMPC')]
    return sorted(J, key=lambda j: 0 if 'SMPC' in j[2] else 1)


if __name__ == '__main__':
    J = jobs()
    done = set()
    try:
        for l in open('results/metrics_stress.jsonl'):
            r = json.loads(l); done.add((r['cond'], r['case'], r['var'], int(r['seed'])))
    except FileNotFoundError:
        pass
    J = [j for j in J if j not in done]
    if len(sys.argv) > 1:
        J = J[:int(sys.argv[1])]
    t0 = time.time()
    with Pool(2) as pool, open('results/metrics_stress.jsonl', 'a') as f:
        for i, r in enumerate(pool.imap_unordered(job, J)):
            f.write(json.dumps(r) + '\n'); f.flush()
            print(f'{i + 1}/{len(J)} {r["cond"]} {r["case"]} {r["var"]} s{r["seed"]} {r["wall_s"]:.0f}s '
                  f'disc={r["discomfort_Kh"]:.2f} uns={r["unserved_kwh"]:.2f} [{time.time() - t0:.0f}s]', flush=True)
