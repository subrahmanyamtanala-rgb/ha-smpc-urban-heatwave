"""Second-round revision experiments (written to results/metrics_rev2.jsonl).

Groups (realisations 1-10)
  refplant   true plant = independent 12-state reference model (structural mismatch), controllers keep the 2R2C
  arch2      second archetype: uninsulated masonry dwelling, 4 TR air conditioning (plant and controller model)
  weather2   synthetic heatwave profile of the earlier version (constructed, hotter than the ERA5 events)
  dispatch   islanded dispatch order changed to battery -> AC reduction -> EV -> load
  terminal   terminal storage values v_b, v_ev scaled x0.5 and x1.5
  wcomf      comfort-violation weight w_c = 30 and 120 INR/(K h)
"""
import json, time
from multiprocessing import Pool
import numpy as np
import hwsmpc
from hwsmpc import Realisation, simulate, metrics, P, DT, NSIM
from run_revision import OUTAGES, ALLC
import refmodel

T_MAX2 = [37.0, 39.5, 40.5, 41.0, 41.5, 41.0, 40.0, 38.0, 37.0]
T_MIN2 = [29.0, 30.5, 31.5, 32.0, 32.5, 32.0, 31.0, 30.0, 29.0]
ARCH2 = {'H_win': 0.13, 'H_wo': 1.24, 'Q_rated': 14.0}


def ref_initial_state():
    """Cyclic (periodic) cooled state of the reference model from the HA-SMPC replay of realisation 1."""
    REF = refmodel.discrete(DT)
    X0R = refmodel.initial_state(25.0, 30.0)
    tr = np.load('results/traj_A_HA-SMPC.npz')
    qg = P['g_sol'] * tr['G'] + P['q_occ'] + P['f_int'] * (tr['base'] - tr['shed'])
    Tsa = hwsmpc.boundary_conditions(tr['T_r'], tr['G'], tr['T_u'] - tr['T_r'])[2]
    Ad, Bd, Ed = REF
    x = np.array(X0R, float)
    for _ in range(3):
        for k in range(NSIM):
            x = Ad @ x + Bd[:, 0] * tr['Qc'][k] + Ed @ np.array([tr['T_u'][k], Tsa[k], qg[k]])
    return x


_X0_CACHE = {}


def job(args):
    group, case, name, seed, over = args
    over = dict(over)
    special = {k: over.pop(k) for k in ('weather', 'plant') if k in over}
    saved = {k: P.get(k) for k in over}
    saved_T = (hwsmpc.T_MAX.copy(), hwsmpc.T_MIN.copy())
    P.update(over)
    saved_W = hwsmpc.WEATHER
    if special.get('weather') == 'syn':
        hwsmpc.WEATHER = 'synthetic'
    try:
        mk, kw = ALLC[name]
        R = Realisation(seed, outages=OUTAGES[case])
        if special.get('plant') == 'ref':
            Ad, Bd, Ed = refmodel.discrete(DT)
            if 'x0' not in _X0_CACHE:
                _X0_CACHE['x0'] = ref_initial_state()
            R.plant = (Ad, Bd, Ed, _X0_CACHE['x0'])
        t = time.time()
        lg = simulate(mk(), R, **kw)
        m = metrics(lg, R)
    finally:
        P.update(saved)
        hwsmpc.T_MAX[:] = saved_T[0]; hwsmpc.T_MIN[:] = saved_T[1]; hwsmpc.WEATHER = saved_W
    m.update(group=group, case=case, ctrl=name, seed=seed, over={**over, **special}, wall_s=time.time() - t)
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in m.items()}


def jobs():
    J = []
    for s in range(1, 11):
        for c in ('A', 'B'):
            J += [('refplant', c, n, s, {'plant': 'ref'}) for n in ('RBC', 'DMPC', 'HA-SMPC')]
            J += [('arch2', c, n, s, ARCH2) for n in ('RBC', 'DMPC', 'HA-SMPC')]
            J += [('weather2', c, n, s, {'weather': 'syn'}) for n in ('RBC', 'DMPC', 'HA-SMPC')]
        J += [('dispatch', 'B', n, s, {'disp_ev_before_ac': False}) for n in ('DMPC', 'HA-SMPC')]
        for f in (0.5, 1.5):
            J += [('terminal', 'B', n, s, {'v_b': P['v_b'] * f, 'v_ev': P['v_ev'] * f}) for n in ('DMPC', 'HA-SMPC')]
        for w in (30.0, 120.0):
            J += [('wcomf', 'B', n, s, {'w_comf': w}) for n in ('DMPC', 'HA-SMPC')]
        ID = json.load(open('results/building_validation.json'))['par_id']
        for c in ('A', 'B'):
            J += [('refplant_id', c, n, s, {'plant': 'ref', **ID}) for n in ('DMPC', 'HA-SMPC')]
        for c in ('A', 'B'):
            J += [('refplant_bo', c, n, s, {'plant': 'ref', 'backoff': 0.5}) for n in ('DMPC', 'HA-SMPC')]
            J += [('nominal_bo', c, n, s, {'backoff': 0.5}) for n in ('DMPC', 'HA-SMPC')]
        for f in (0.0, 2.0):
            J += [('condenser', 'B', n, s, {'dTc0': 1.0 * f, 'dTcG': 2.0 * f}) for n in ('DMPC', 'HA-SMPC')]
    return sorted(J, key=lambda j: 0 if 'SMPC' in j[2] else 1)


if __name__ == '__main__':
    import sys
    J = jobs()
    if len(sys.argv) > 1:
        J = [j for j in J if j[0] in sys.argv[1:]]
    t0 = time.time()
    with Pool(2) as pool, open('results/metrics_rev2.jsonl', 'a') as f:
        for i, r in enumerate(pool.imap_unordered(job, J)):
            f.write(json.dumps(r) + '\n'); f.flush()
            print(f'{i + 1}/{len(J)} {r["group"]} {r["case"]} {r["ctrl"]} s{r["seed"]} {r["wall_s"]:.0f}s [{time.time() - t0:.0f}s]',
                  flush=True)
