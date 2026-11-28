"""Follow-up to run_stress.py (results/metrics_stress2.jsonl).

  N        two unannounced night outages outside the DR window: days 4 and 5, 23:30-03:30
  rsweep   rule-based reserve of 3, 5 and 9 kWh (7 kWh is in metrics_stress.jsonl)
  bores    DMPC with both the 0.5 K back-off and the 7 kWh reserve, Cases A and B
  wres     reserve penalty 10 and 160 INR/kWh per step (nominal 40)
  batt     uninsulated archetype with a 5 or 15 kWh battery (reserve 70 % of capacity)
"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
import hwsmpc
from hwsmpc import Realisation, simulate, metrics, P, SPD
from run_revision import OUTAGES, ALLC
from run_stress import COND as COND0

OUT_N = [(3 * SPD + 47, 4 * SPD + 7), (4 * SPD + 47, 5 * SPD + 7)]
OUTS = {**OUTAGES, 'N': OUT_N}
COND = {'era5': (0.0, {}), **COND0}


def batt(E):
    return {'E_b': E, 'Eb_min': 0.1 * E, 'Eb_max': 0.95 * E}


V = {
    'DMPC': ('DMPC', {}), 'DMPC+bo': ('DMPC', {'backoff': 0.5}), 'DMPC+res': ('DMPC', {'reserve_b': 7.0}),
    'DMPC+bo+res': ('DMPC', {'backoff': 0.5, 'reserve_b': 7.0}),
    'HA-SMPC': ('HA-SMPC', {}), 'HA-SMPC p0.5': ('HA-SMPC', {'p_out': 0.5}),
    'DMPC+res3': ('DMPC', {'reserve_b': 3.0}), 'DMPC+res5': ('DMPC', {'reserve_b': 5.0}),
    'DMPC+res9': ('DMPC', {'reserve_b': 9.0}),
    'DMPC+res w10': ('DMPC', {'reserve_b': 7.0, 'w_res': 10.0}), 'DMPC+res w160': ('DMPC', {'reserve_b': 7.0, 'w_res': 160.0}),
}
for E in (5.0, 15.0):
    V[f'DMPC Eb{E:.0f}'] = ('DMPC', batt(E))
    V[f'DMPC+res Eb{E:.0f}'] = ('DMPC', {**batt(E), 'reserve_b': 0.7 * E})
    V[f'HA-SMPC Eb{E:.0f}'] = ('HA-SMPC', batt(E))


def job(args):
    cond, case, var, seed = args
    shift, over0 = COND[cond]
    name, over1 = V[var]
    over = {**over0, **over1}
    saved = {k: P.get(k) for k in over}
    saved_shift = hwsmpc.T_SHIFT
    P.update(over); hwsmpc.T_SHIFT = shift
    try:
        mk, kw = ALLC[name]
        R = Realisation(seed, outages=OUTS[case])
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
        for c in ('era5', 'era5+3', 'uninsul'):
            J += [(c, 'N', v, s) for v in ('DMPC', 'DMPC+res', 'DMPC+bo+res', 'HA-SMPC', 'HA-SMPC p0.5')]
        for c in ('era5+3', 'uninsul'):
            J += [(c, 'B', v, s) for v in ('DMPC+res3', 'DMPC+res5', 'DMPC+res9', 'DMPC+res w10', 'DMPC+res w160')]
        for c in ('era5+1.5', 'era5+3', 'uninsul'):
            J += [(c, k, 'DMPC+bo+res', s) for k in ('A', 'B')]
        J += [('uninsul', 'B', f'{p} Eb{E}', s) for E in (5, 15) for p in ('DMPC', 'DMPC+res', 'HA-SMPC')]
    return sorted(J, key=lambda j: 0 if 'SMPC' in j[2] else 1)


if __name__ == '__main__':
    J = jobs()
    done = set()
    try:
        for l in open('results/metrics_stress2.jsonl'):
            r = json.loads(l); done.add((r['cond'], r['case'], r['var'], int(r['seed'])))
    except FileNotFoundError:
        pass
    J = [j for j in J if j not in done]
    if len(sys.argv) > 1:
        J = J[:int(sys.argv[1])]
    print(len(J), 'jobs', flush=True)
    t0 = time.time()
    with Pool(2) as pool, open('results/metrics_stress2.jsonl', 'a') as f:
        for i, r in enumerate(pool.imap_unordered(job, J)):
            f.write(json.dumps(r) + '\n'); f.flush()
            print(f'{i + 1}/{len(J)} {r["cond"]} {r["case"]} {r["var"]} s{r["seed"]} {r["wall_s"]:.0f}s '
                  f'disc={r["discomfort_Kh"]:.2f} uns={r["unserved_kwh"]:.2f} [{time.time() - t0:.0f}s]', flush=True)
