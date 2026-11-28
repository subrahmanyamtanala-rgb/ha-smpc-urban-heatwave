"""Check of the 2R2C prediction model against the independent 12-state reference model (refmodel.py).

Tests (realisation 1 weather, nominal 2R2C parameters, days 2-7 scored to exclude initialisation):
  T1 free-floating week (no cooling)
  T2 replay of the closed-loop cooling trajectory of HA-SMPC, Case A
  T3 as T2 with cooling removed during the day-5 evening (18:30-23:00): indoor-temperature rise
Grey-box identification: the five 2R2C parameters are re-fitted to reference-model data from a different
realisation (seed 2) with a pseudo-random cooling input, then tested on T1-T3.
Writes results/building_validation.json, paper/figures/fig_bldval.pdf and the LaTeX table rows.
"""
import json
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hwsmpc import P, DT, SPD, NSIM, Realisation, thermal_matrices, boundary_conditions
import refmodel

from figstyle import FIGW, COL as COLS, OI, apply as _apply_style, h as _h, panel
_apply_style()


def run(Ad, Bd, Ed, x0, Qc, Tu, Tsa, qg, warm=2):
    """Simulate; the initial state is made cyclic by `warm` preliminary passes over the same week."""
    x = np.array(x0, float); out = np.zeros(len(Qc))
    for p in range(warm + 1):
        for k in range(len(Qc)):
            x = Ad @ x + Bd[:, 0] * Qc[k] + Ed @ np.array([Tu[k], Tsa[k], qg[k]])
            out[k] = x[0]
    return out


def inputs(seed):
    R = Realisation(seed)
    n = NSIM
    qg = P['g_sol'] * R.G[:n] + P['q_occ'] + P['f_int'] * R.base[:n]
    return R, R.T_u[:n], R.T_sa[:n], qg


def r2c(par):
    return thermal_matrices(par)


REF = refmodel.discrete(DT)
X0R = refmodel.initial_state(25.0, 30.0)
X02 = [25.0, 29.0]
SC = slice(SPD, NSIM)           # score days 2-7 (after cyclic warm-up)


def err(a, b):
    d = (a - b)[SC]
    return dict(rmse=float(np.sqrt(np.mean(d ** 2))), mae=float(np.mean(np.abs(d))), maxabs=float(np.max(np.abs(d))),
                bias=float(np.mean(d)))


def tests(par2):
    R, Tu, Tsa, qg = inputs(1)
    tr = np.load('results/traj_A_HA-SMPC.npz')
    qg_cl = P['g_sol'] * tr['G'] + P['q_occ'] + P['f_int'] * (tr['base'] - tr['shed'])
    Tsa_cl = boundary_conditions(tr['T_r'], tr['G'], tr['T_u'] - tr['T_r'])[2]
    A2 = r2c(par2)
    res = {}
    # T1
    z = np.zeros(NSIM)
    ref1 = run(*REF, X0R, z, Tu, Tsa, qg); m1 = run(*A2, X02, z, Tu, Tsa, qg)
    res['T1'] = err(m1, ref1)
    # T2
    Qc = tr['Qc']
    ref2 = run(*REF, X0R, Qc, tr['T_u'], Tsa_cl, qg_cl); m2 = run(*A2, X02, Qc, tr['T_u'], Tsa_cl, qg_cl)
    res['T2'] = err(m2, ref2)
    # T3
    Q3 = Qc.copy(); k0, k1 = 4 * SPD + 37, 4 * SPD + 46
    Q3[k0:k1] = 0.0
    ref3 = run(*REF, X0R, Q3, tr['T_u'], Tsa_cl, qg_cl); m3 = run(*A2, X02, Q3, tr['T_u'], Tsa_cl, qg_cl)
    res['T3'] = dict(rise_ref=float(ref3[k1 - 1] - ref3[k0 - 1]), rise_2r2c=float(m3[k1 - 1] - m3[k0 - 1]),
                     rate1h_ref=float(ref3[k0 + 1] - ref3[k0 - 1]), rate1h_2r2c=float(m3[k0 + 1] - m3[k0 - 1]),
                     peak_ref=float(ref3[k0:k1].max()), peak_2r2c=float(m3[k0:k1].max()))
    return res, dict(ref1=ref1, m1=m1, ref2=ref2, m2=m2, ref3=ref3, m3=m3, k0=k0, k1=k1)


# --------------------------------------------------------------- identification on seed 2 with PRBS cooling
R2, Tu2, Tsa2, qg2 = inputs(2)
rng = np.random.default_rng(7)
Qtr = np.repeat(rng.choice([0.0, 3.0, 6.0, 9.0], NSIM // 4), 4)
yref = run(*REF, X0R, Qtr, Tu2, Tsa2, qg2)
keys = ['C_in', 'C_w', 'H_win', 'H_wo', 'H_iw']


def resid(th):
    par = dict(P); par.update({k: float(np.exp(v)) for k, v in zip(keys, th)})
    return (run(*r2c(par), X02, Qtr, Tu2, Tsa2, qg2) - yref)[SC]


sol = least_squares(resid, np.log([P[k] for k in keys]), bounds=(np.log([0.05, 1, 0.01, 0.01, 0.05]), np.log([10, 100, 1, 5, 10])))
par_id = dict(P); par_id.update({k: float(np.exp(v)) for k, v in zip(keys, sol.x)})

res_nom, tr_nom = tests(dict(P))
res_id, tr_id = tests(par_id)
out = dict(nominal=res_nom, identified=res_id, train_rmse_id=float(np.sqrt(np.mean(sol.fun ** 2))),
           train_rmse_nom=float(np.sqrt(np.mean(resid(np.log([P[k] for k in keys])) ** 2))),
           par_nom={k: P[k] for k in keys}, par_id={k: par_id[k] for k in keys}, ref=refmodel.summary())
out['ref']['tau_h'] = [float(t) for t in out['ref']['tau_h']]
for nm, par in (('nominal', P), ('identified', par_id)):
    A = np.array([[-(par['H_win'] + par['H_iw']) / par['C_in'], par['H_iw'] / par['C_in']],
                  [par['H_iw'] / par['C_w'], -(par['H_wo'] + par['H_iw']) / par['C_w']]])
    out[nm]['tau_h'] = sorted(float(-1 / e) for e in np.linalg.eigvals(A).real)
json.dump(out, open('results/building_validation.json', 'w'), indent=1)

# table rows
rows = []
for lab, r in (('2R2C nominal', out['nominal']), ('2R2C identified from 12-state', out['identified'])):
    rows.append(f"{lab} & {r['T1']['rmse']:.2f} / {r['T1']['mae']:.2f} & {r['T2']['rmse']:.2f} / {r['T2']['mae']:.2f} & "
                f"{r['T2']['maxabs']:.2f} & {r['T3']['rate1h_2r2c']:.2f} & {r['T3']['rise_2r2c']:.2f} \\\\")
r = out['nominal']['T3']
rows.append(f"12-state reference & -- & -- & -- & {r['rate1h_ref']:.2f} & {r['rise_ref']:.2f} \\\\")
open('paper/tab_bldval.tex', 'w').write('\n'.join(rows) + '\n')

# figure
t = (np.arange(NSIM) * DT) / 24 + 1
fig, ax = plt.subplots(1, 2, figsize=(FIGW, _h(2.6)))
ax[0].plot(t, tr_nom['ref1'], 'k', lw=1.2, label='12-state reference')
ax[0].plot(t, tr_nom['m1'], color=OI['vermillion'], lw=0.9, label='2R2C nominal')
ax[0].plot(t, tr_id['m1'], color=OI['blue'], ls='--', lw=0.9, label='2R2C identified from 12-state')
ax[0].set_xlabel('Day'); ax[0].set_ylabel(r'$T_{in}$ (°C)'); ax[0].set_title('Free-floating (no cooling)', fontsize=9)
ax[0].legend(loc='upper left')
k0, k1 = tr_nom['k0'], tr_nom['k1']
sl = slice(4 * SPD + 20, 5 * SPD + 10)
ax[1].axvspan(t[k0], t[k1], color='k', alpha=0.12, lw=0)
ax[1].plot(t[sl], tr_nom['ref3'][sl], 'k', lw=1.2)
ax[1].plot(t[sl], tr_nom['m3'][sl], color=OI['vermillion'], lw=0.9)
ax[1].plot(t[sl], tr_id['m3'][sl], color=OI['blue'], ls='--', lw=0.9)
ax[1].set_xlabel('Day'); ax[1].set_ylabel(r'$T_{in}$ (°C)'); ax[1].set_title('Cooling replay with evening cooling loss', fontsize=9)
for a, lab in zip(ax, 'ab'):
    a.text(0.97, 0.06, f'({lab})', transform=a.transAxes, ha='right', fontweight='bold')
fig.tight_layout(); fig.savefig('paper/figures/fig_bldval.pdf'); plt.close(fig)
print(json.dumps({k: out[k] for k in ('nominal', 'identified', 'train_rmse_nom', 'train_rmse_id', 'par_id')}, indent=1))
