"""Monte-Carlo closed-loop experiments.  Usage: python run_experiments.py [n_seeds]"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
from hwsmpc import (Realisation, RBC, MPC, simulate, metrics, SPD)

OUT_B = [(3 * SPD + 28, 3 * SPD + 34),    # day 4, 14:00-17:00 (EV away)
         (4 * SPD + 37, 4 * SPD + 46)]    # day 5, 18:30-23:00 (EV at home)

CTRL = {
    'RBC':        (lambda: RBC(), dict(v2b=False)),
    'DMPC':       (lambda: MPC(S=1, cvar=False, risk_outage=False, name='DMPC'), {}),
    'HA-SMPC':    (lambda: MPC(S=8, name='HA-SMPC'), {}),
    'SMPC-noCVaR':(lambda: MPC(S=8, cvar=False, name='SMPC-noCVaR'), {}),
    'SMPC-noV2B': (lambda: MPC(S=8, v2b=False, name='SMPC-noV2B'), dict(v2b=False)),
    'SMPC-rural': (lambda: MPC(S=8, urban_model=False, name='SMPC-rural'), {}),
    'PF-MPC':     (lambda: MPC(S=1, cvar=False, risk_outage=False, name='PF-MPC'), dict(oracle=True)),
}
EXTRA = {
    'HA-SMPC-S4':  (lambda: MPC(S=4, name='S4'), {}),
    'HA-SMPC-S16': (lambda: MPC(S=16, name='S16'), {}),
    'RBC-ruralworld':     (lambda: RBC(), dict(v2b=False)),
    'HA-SMPC-ruralworld': (lambda: MPC(S=8, urban_model=False, name='rw'), {}),
}


def job(args):
    case, name, seed = args
    mk, kw = {**CTRL, **EXTRA}[name]
    urban = not name.endswith('ruralworld')
    R = Realisation(seed, outages=OUT_B if case == 'B' else (), urban=urban)
    t = time.time()
    lg = simulate(mk(), R, **kw)
    m = metrics(lg, R)
    m.update(case=case, ctrl=name, seed=seed, wall_s=time.time() - t)
    if seed == 1:
        np.savez(f'results/traj_{case}_{name}.npz', **{k: v for k, v in lg.items() if isinstance(v, np.ndarray)},
                 T_r=R.T_r[:len(lg['Tin'])], T_u=R.T_u[:len(lg['Tin'])], T_c=R.T_c[:len(lg['Tin'])],
                 G=R.G[:len(lg['Tin'])], ppv=R.ppv[:len(lg['Tin'])], base=R.base[:len(lg['Tin'])],
                 grid=R.grid[:len(lg['Tin'])])
    return {k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) and k not in ('case', 'ctrl') else v)
            for k, v in m.items()}


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    seeds = range(1, n + 1)
    jobs = [(c, nm, s) for s in seeds for c in ('A', 'B') for nm in CTRL]
    jobs += [('B', nm, s) for s in range(1, 5) for nm in ('HA-SMPC-S4', 'HA-SMPC-S16')]
    jobs += [('A', nm, s) for s in seeds for nm in ('RBC-ruralworld', 'HA-SMPC-ruralworld')]
    t0 = time.time()
    with Pool(2) as pool, open('results/metrics.jsonl', 'w') as f:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            f.write(json.dumps(r) + '\n'); f.flush()
            print(f'{i + 1}/{len(jobs)} {r["case"]} {r["ctrl"]} seed{r["seed"]} {r["wall_s"]:.0f}s '
                  f'cost={r["total_cost"]:.0f} disc={r["discomfort_Kh"]:.2f} [{time.time() - t0:.0f}s]', flush=True)
