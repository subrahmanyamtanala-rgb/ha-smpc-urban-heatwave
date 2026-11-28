"""Additional experiments requested in the technical review (written to results/metrics_rev.jsonl).

Groups
  main      seeds 11-20 for all controllers (Cases A, B) + DMPC-rural for seeds 1-20
  uhiworld  no-UHI counterfactual for seeds 11-20
  risk      outage-probability, CVaR-level and CVaR-weight sensitivity (Case B)
  pattern   alternative outage patterns: C = one 6-h evening outage, D = two consecutive evening outages
  mismatch  plant-model mismatch widened to +/-20 % (Case B)
  cop       AC performance slope x0.5 and x1.5 (plant and model, Case B)
  uhimag    weak / strong urban heat island (Case A)
  comfort   upper comfort limits raised by 1 K (Case A)
  timing    scenario-count timing with maximum solve time (Case B, seeds 1-4)
"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
import hwsmpc
from hwsmpc import Realisation, RBC, MPC, simulate, metrics, SPD, P
from run_experiments import OUT_B, CTRL, EXTRA

OUTAGES = {
    'A': (),
    'B': OUT_B,
    'C': [(4 * SPD + 34, 4 * SPD + 46)],                              # day 5, 17:00-23:00
    'D': [(3 * SPD + 38, 3 * SPD + 44), (4 * SPD + 38, 4 * SPD + 44)],  # days 4 and 5, 19:00-22:00
}
ALLC = {**CTRL, **EXTRA,
        'DMPC-rural': (lambda: MPC(S=1, cvar=False, risk_outage=False, urban_model=False, name='DMPC-rural'), {})}


def job(args):
    group, case, name, seed, over = args
    saved = {k: P.get(k) for k in over}
    P.update(over)
    try:
        mk, kw = ALLC[name]
        urban = not name.endswith('ruralworld')
        R = Realisation(seed, outages=OUTAGES[case], urban=urban)
        t = time.time()
        lg = simulate(mk(), R, **kw)
        m = metrics(lg, R)
    finally:
        P.update(saved)
    m.update(group=group, case=case, ctrl=name, seed=seed, over=over, wall_s=time.time() - t)
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in m.items()}


def jobs():
    J = []
    main7 = list(CTRL)
    for s in range(11, 21):
        for c in ('A', 'B'):
            J += [('main', c, n, s, {}) for n in main7]
        J += [('uhiworld', 'A', n, s, {}) for n in ('RBC-ruralworld', 'HA-SMPC-ruralworld')]
    for s in range(1, 21):
        J += [('main', c, 'DMPC-rural', s, {}) for c in ('A', 'B')]
    S10 = range(1, 11)
    for s in S10:
        for ov in ({'p_out': 0.1}, {'p_out': 0.5}, {'cvar_alpha': 0.9}, {'cvar_lam': 3.0},
                   {'out_dur_lo': 1, 'out_dur_hi': 4}, {'out_dur_lo': 4, 'out_dur_hi': 12}):
            J.append(('risk', 'B', 'HA-SMPC', s, ov))
        for c in ('C', 'D'):
            J += [('pattern', c, n, s, {}) for n in ('RBC', 'DMPC', 'HA-SMPC', 'SMPC-noV2B', 'PF-MPC')]
        J += [('mismatch', 'B', n, s, {'mismatch': 0.2}) for n in ('DMPC', 'HA-SMPC', 'PF-MPC')]
        for f in (0.5, 1.5):
            J += [('cop', 'B', n, s, {'cop_slope': P['cop_slope'] * f}) for n in ('DMPC', 'HA-SMPC')]
        for nm, ov in (('weak', {'U_night': 1.5, 'U_day': 0.4}), ('strong', {'U_night': 3.5, 'U_day': 1.2})):
            J += [('uhimag', 'A', n, s, dict(ov, tag=nm)) for n in ('DMPC', 'HA-SMPC', 'SMPC-rural')]
        J += [('comfort', 'A', n, s, {'T_up_day': 27.0, 'T_up_night': 28.0}) for n in ('DMPC', 'HA-SMPC')]
    for s in range(1, 5):
        J += [('timing', 'B', n, s, {}) for n in ('DMPC', 'HA-SMPC-S4', 'HA-SMPC', 'HA-SMPC-S16')]
    # heavy jobs first for better load balance
    heavy = lambda j: 0 if ('SMPC' in j[2] and 'D' != j[2][0]) else 1
    return sorted(J, key=heavy)


if __name__ == '__main__':
    P.setdefault('tag', None)
    J = jobs()
    t0 = time.time()
    with Pool(2) as pool, open('results/metrics_rev.jsonl', 'w') as f:
        for i, r in enumerate(pool.imap_unordered(job, J)):
            f.write(json.dumps(r) + '\n'); f.flush()
            print(f'{i + 1}/{len(J)} {r["group"]} {r["case"]} {r["ctrl"]} s{r["seed"]} {r["over"]} '
                  f'{r["wall_s"]:.0f}s [{time.time() - t0:.0f}s]', flush=True)
