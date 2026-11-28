"""Grey-box identification of the five 2R2C parameters from EnergyPlus operative-temperature data.

Training: realisation 2 weather, pseudo-random cooling steps (0/3/6/9 kW, 2-h hold), EnergyPlus as data source.
Test: realisation 1, tests E1 (free-floating) and E2 (HA-SMPC cooling replay), scored on days 2-7.
Writes results/eplus_identification.json.
"""
import json, os
import numpy as np
from scipy.optimize import least_squares
from hwsmpc import P, NSIM, SPD, Realisation, thermal_matrices, boundary_conditions
import eplus_validate as ev

SHGC = json.load(open('results/eplus_validation.json'))['shgc']
keys = ['C_in', 'C_w', 'H_win', 'H_wo', 'H_iw']


def set_weather(seed):
    R = Realisation(seed)
    ev.Tu, ev.G = R.T_u[:NSIM], R.G[:NSIM]
    ev.gains_int = P['q_occ'] + P['f_int'] * R.base[:NSIM]
    ev.write_epw(os.path.join(ev.WORK, 'synthetic.epw'), Tu=ev.Tu, G=ev.G)
    Tsa = boundary_conditions(R.T_r[:NSIM], ev.G, ev.Tu - R.T_r[:NSIM])[2]
    return Tsa, P['g_sol'] * ev.G + ev.gains_int


def sim(par, Q, Tsa, qg):
    return ev.run_lin(*thermal_matrices({**P, **par}), [25.0, 29.0], Q, Tsa, qg)


rng = np.random.default_rng(7)
Qtr = np.repeat(rng.choice([0.0, 3.0, 6.0, 9.0], NSIM // 4), 4)
Tsa2, qg2 = set_weather(2)
Etr, _, nsev = ev.run_eplus('id_train', SHGC, Qtr)
y = Etr['op']


def resid(th):
    return (sim({k: float(np.exp(v)) for k, v in zip(keys, th)}, Qtr, Tsa2, qg2) - y)[SPD:]


x0 = np.log([P[k] for k in keys])
sol = least_squares(resid, x0, bounds=(np.log([0.05, 1, 0.01, 0.01, 0.05]), np.log([10, 100, 1, 5, 10])))
par_id = {k: float(np.exp(v)) for k, v in zip(keys, sol.x)}

# test on realisation 1
Tsa1, qg1 = set_weather(1)
tr = np.load('results/traj_A_HA-SMPC.npz')
E1, _, _ = ev.run_eplus('id_E1', SHGC, np.zeros(NSIM))
E2, _, _ = ev.run_eplus('id_E2', SHGC, tr['Qc'])
out = dict(par_nom={k: P[k] for k in keys}, par_id=par_id,
           train_rmse_nom=float(np.sqrt(np.mean(resid(x0) ** 2))), train_rmse_id=float(np.sqrt(np.mean(sol.fun ** 2))))
for nm, par in (('nominal', {}), ('identified', par_id)):
    out[nm] = dict(E1=ev.err(sim(par, np.zeros(NSIM), Tsa1, qg1), E1['op']),
                   E2=ev.err(sim(par, tr['Qc'], Tsa1, qg1), E2['op']))
    A = thermal_matrices({**P, **par})
    Ci, Cw, Hwin, Hwo, Hiw = ({**P, **par}[k] for k in keys)
    Ac = np.array([[-(Hwin + Hiw) / Ci, Hiw / Ci], [Hiw / Cw, -(Hwo + Hiw) / Cw]])
    out[nm]['tau_h'] = sorted(float(-1 / e) for e in np.linalg.eigvals(Ac).real)
    out[nm]['UA_kW'] = Hwin + 1 / (1 / Hwo + 1 / Hiw)
json.dump(out, open('results/eplus_identification.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
