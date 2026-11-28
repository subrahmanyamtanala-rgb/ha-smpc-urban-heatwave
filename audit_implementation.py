"""Implementation audit: checks that the code implements the equations printed in the manuscript.

Each check prints PASS/FAIL with the measured error; results go to results/implementation_audit.json and
paper/tab_audit.tex.  Equation numbers refer to the revised manuscript.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
import hwsmpc
from hwsmpc import (P, DT, SPD, NSIM, T_MAX, uhi_increment, cop, q_max, pv_power, thermal_matrices, MPC,
                    Realisation, dispatch, simulate, metrics, RBC)

CHECKS = []


def check(name, eq, value, tol, note=''):
    ok = bool(abs(value) <= tol)
    CHECKS.append(dict(name=name, eq=eq, value=float(value), tol=tol, ok=ok, note=note))
    print(f"{'PASS' if ok else 'FAIL'}  {eq:10s} {name:70s} {value:.3e}  (tol {tol:g}) {note}")


# ------------------------------------------------------------- Eqs. (2)-(3): UHI increment and night weight
h = np.arange(SPD) * DT
dU = uhi_increment(T_MAX, SPD * 9)
d4 = dU[4 * SPD:5 * SPD]                       # hottest nominal day (T_max = 44.5 C)
kappa = 1 + P['uhi_gamma'] * (T_MAX[4] - P['T_ref'])
w = (d4 / kappa - P['U_day']) / (P['U_night'] - P['U_day'])
check('w(02:00) = 1', 'Eq. (3)', w[4] - 1.0, 1e-12)
check('w = 0 for 12:00-16:00', 'Eq. (3)', np.abs(w[(h >= 12) & (h <= 16)]).max(), 1e-12)
check('0 <= w <= 1 over the day (max violation)', 'Eq. (3)', max(0, -w.min(), w.max() - 1), 1e-12)
check('Night increment for a 44.5 C daily maximum = 1.39 x 2.5 K', 'Eq. (2)', d4[4] - 1.39 * 2.5, 1e-9,
      f'value {d4[4]:.3f} K')
dmax = np.abs(np.array([np.cos(np.pi * min(abs(((hh - 2) + 12) % 24 - 12) / 10, 1)) for hh in h]) -
              (2 * w - 1)).max()
check('Code weight equals (1+cos(pi min(delta/10,1)))/2 at all half-hours', 'Eq. (3)', dmax, 1e-12)

# ------------------------------------------------------------- Eq. (9): COP and capacity
check('COP(35 C) = COP_ref', 'Eq. (9)', cop(np.array([35.0]))[0] - P['COP_ref'], 1e-12)
check('COP(48 C) = 3.6(1-0.022*13)', 'Eq. (9)', cop(np.array([48.0]))[0] - 3.6 * (1 - 0.022 * 13), 1e-12)
check('Q_max(48 C) = 10.5(1-0.011*13)', 'Eq. (9)', q_max(np.array([48.0]))[0] - 10.5 * (1 - 0.011 * 13), 1e-12)

# ------------------------------------------------------------- Eq. (10): PV
G, Ta = 800.0, 40.0
Tcell = Ta + (P['noct'] - 20) / 800 * G
check('PV power formula', 'Eq. (10)', pv_power(np.array([G]), np.array([Ta]))[0]
      - P['P_pv'] * G / 1000 * (1 - P['beta_pv'] * (Tcell - 25)) * P['eta_bos'], 1e-12)

# ------------------------------------------------------------- Eqs. (6)-(8): exact discretisation of 2R2C
Ad, Bd, Ed = thermal_matrices(P)
Ci, Cw, Hwin, Hwo, Hiw = (P[k] for k in ('C_in', 'C_w', 'H_win', 'H_wo', 'H_iw'))
x0, Qc, d = np.array([26.0, 31.0]), 4.0, np.array([40.0, 52.0, 1.2])


def f(t, x):
    return [(Hwin * (d[0] - x[0]) + Hiw * (x[1] - x[0]) + d[2] - Qc) / Ci,
            (Hwo * (d[1] - x[1]) + Hiw * (x[0] - x[1])) / Cw]


ode = solve_ivp(f, (0, DT), x0, rtol=1e-11, atol=1e-12).y[:, -1]
check('ZOH step equals ODE integration of Eqs. (6)-(7)', 'Eq. (8)', np.abs(Ad @ x0 + Bd[:, 0] * Qc + Ed @ d - ode).max(), 1e-8)

# ------------------------------------------------------------- Optimisation problem: solve one HA-SMPC step
R = Realisation(1, outages=[(4 * SPD + 37, 4 * SPD + 46)])
k = 4 * SPD + 36                                   # day 5, 18:00, EV home, grid up, hottest evening
m = MPC(S=8, name='audit')
m.build(k, R, np.array([25.5, 30.0]), 7.0, 20.0, R.ev_home(k), int(R.grid[k]))
m.act()
v = {n: x.value for n, x in m.v.items()}
p = {n: x.value for n, x in m.p.items()}
nas = max(np.ptp(v[n][:, 0]) for n in ('Qc', 'Pbc', 'Pbd', 'Pec', 'Ped'))
check('First-stage set-points equal across all scenarios', 'Sec. 3.2', nas, 1e-7)
x0p = m.x0.value
check('All scenarios start from the measured/estimated state', 'Sec. 3.2',
      max(np.abs(v['Tin'][:, 0] - x0p[0]).max(), np.abs(v['Tw'][:, 0] - x0p[1]).max(),
          np.abs(v['Eb'][:, 0] - x0p[2]).max(), np.abs(v['Ee'][:, 0] - x0p[3]).max()), 1e-7)
rb = v['Eb'][:, 1:] - v['Eb'][:, :-1] - DT * (P['eta_b'] * v['Pbc'] - v['Pbd'] / P['eta_b'])
check('Battery energy recursion', 'Eq. (11)', np.abs(rb).max(), 1e-6)
check('Battery energy within [1.0, 9.5] kWh', 'Eq. (11)', max(0, P['Eb_min'] - v['Eb'].min(), v['Eb'].max() - P['Eb_max']), 1e-6)
re = v['Ee'][:, 1:] - v['Ee'][:, :-1] - DT * (P['eta_ev'] * v['Pec'] - v['Ped'] / P['eta_ev']) + p['Trip']
check('EV energy recursion incl. trip deduction', 'Eq. (12)', np.abs(re).max(), 1e-6)
check('EV charge/discharge zero when EV is away', 'Eq. (12)',
      np.abs((v['Pec'] + v['Ped']) * (p['Mev'] == 0)).max(), 1e-7)
check('EV requirement with slack satisfied', 'Sec. 3.2', max(0, (p['Ereq'] - v['Ee'][:, 1:] - v['evs']).max()), 1e-6)
cinv = p['cinv']
bal = (v['Pim'] - v['Pex']) - (p['Pbase'] + cinv * v['Qc'] + v['Pbc'] - v['Pbd'] + v['Pec'] - v['Ped'] - p['Ppv'] + v['Pcu'] - v['Psh'])
check('Power balance in every scenario and step', 'Eq. (13)', np.abs(bal).max(), 1e-6)
check('Grid exchange zero in scenario outage steps', 'Eq. (13)',
      np.abs((v['Pim'] + v['Pex']) * (p['Gim'] == 0)).max(), 1e-7)
check('Cooling within temperature-dependent capacity', 'Eq. (9)', max(0, (v['Qc'] - p['Qmax']).max()), 1e-6)
a11, a12, a21, a22 = m.Ad.ravel(); b1, b2 = m.Bd[:, 0]
rt = v['Tin'][:, 1:] - (a11 * v['Tin'][:, :-1] + a12 * v['Tw'][:, :-1] + b1 * v['Qc'] + p['Din'])
check('Envelope dynamics in every scenario', 'Eq. (8)', np.abs(rt).max(), 1e-6)
rk = np.asarray(m.risk_expr.value).ravel(); z = float(m.zeta.value)
alpha, S = P['cvar_alpha'], m.S
cvar_ru = z + np.maximum(rk - z, 0).sum() / ((1 - alpha) * S)
srt = np.sort(rk)[::-1]; tail = (1 - alpha) * S; nfull = int(np.floor(tail))
cvar_direct = (srt[:nfull].sum() + (tail - nfull) * srt[nfull]) / tail
check('CVaR (Rockafellar-Uryasev) equals mean of worst (1-alpha) fraction', 'Eq. (16)', cvar_ru - cvar_direct, 1e-5,
      f'CVaR = {cvar_direct:.2f} INR')

# stressed state (hot indoor air, nearly empty storage) so that the scenario risk costs are non-zero
m2 = MPC(S=8, name='audit2')
m2.build(k, R, np.array([28.5, 32.0]), 1.5, 10.0, R.ev_home(k), int(R.grid[k]))
m2.act()
rk = np.asarray(m2.risk_expr.value).ravel(); z = float(m2.zeta.value)
cvar_ru = z + np.maximum(rk - z, 0).sum() / ((1 - alpha) * S)
srt = np.sort(rk)[::-1]
cvar_direct = (srt[:nfull].sum() + (tail - nfull) * srt[nfull]) / tail
check('CVaR identity at a stressed state (non-zero risk in all scenarios)', 'Eq. (16)', cvar_ru - cvar_direct, 1e-4,
      f'CVaR = {cvar_direct:.1f} INR, mean risk = {rk.mean():.1f} INR, min {rk.min():.1f}')
nas2 = max(np.ptp(m2.v[n].value[:, 0]) for n in ('Qc', 'Pbc', 'Pbd', 'Pec', 'Ped'))
check('First-stage set-points equal across scenarios (stressed state)', 'Sec. 3.2', nas2, 1e-7)

# ------------------------------------------------------------- closed-loop trajectories and dispatch
worst = dict(bal=0, ebnd=0, eupd=0, evupd=0, evaway=0, floor=0)
for name in ('HA-SMPC', 'DMPC', 'RBC', 'SMPC-noV2B'):
    for case in ('A', 'B'):
        t = np.load(f'results/traj_{case}_{name}.npz')
        worst['bal'] = max(worst['bal'], np.abs(t['Pg'] - (t['base'] - t['shed'] + t['Pac'] + t['Pb'] + t['Pev'] - (t['ppv'] - t['curt']))).max())
        worst['ebnd'] = max(worst['ebnd'], max(0, P['Eb_min'] - t['Eb'].min() - 1e-12, t['Eb'].max() - P['Eb_max'] - 1e-12))
        Eb_prev = np.r_[6.0, t['Eb'][:-1]]
        worst['eupd'] = max(worst['eupd'], np.abs(t['Eb'] - Eb_prev - DT * (P['eta_b'] * np.clip(t['Pb'], 0, None) + np.clip(t['Pb'], None, 0) / P['eta_b'])).max())
        worst['evaway'] = max(worst['evaway'], np.abs(t['Pev'] * (1 - t['home'])).max())
        dis = (t['Pev'] < -1e-9) & (t['home'] > 0)
        Ee_prev = np.r_[22.0, t['Ee'][:-1]]
        after = Ee_prev + DT * t['Pev'] / P['eta_ev']
        worst['floor'] = max(worst['floor'], max(0, (P['Eev_floor'] - after[dis]).max()) if dis.any() else 0)
check('Closed-loop power balance (all stored trajectories)', 'Eq. (13)', worst['bal'], 1e-9)
check('Closed-loop battery energy within bounds', 'Eq. (11)', worst['ebnd'], 1e-9)
check('Closed-loop battery energy update', 'Eq. (11)', worst['eupd'], 1e-9)
check('Closed-loop EV power zero when away', 'Eq. (12)', worst['evaway'], 1e-12)
check('V2B never discharges the EV below the mobility reserve', 'Sec. 2.4', worst['floor'], 1e-9)

# randomised islanded dispatch test
rng = np.random.default_rng(0)
Rf = Realisation(3, outages=[(0, NSIM)])
viol = 0.0
for i in range(20000):
    kk = int(rng.integers(0, NSIM)); Eb0 = rng.uniform(1, 9.5); Ee0 = rng.uniform(5, 28.5); home = bool(rng.random() < 0.7)
    cmd = dict(Qc=rng.uniform(0, 12), Pb=rng.uniform(-6, 6), Pev=rng.uniform(-8, 8))
    for order in (True, False):
        P['disp_ev_before_ac'] = order
        u = dispatch(cmd, Rf, kk, Eb0, Ee0, home, True, q_max(Rf.T_c[kk:kk + 1])[0], cop(Rf.T_c[kk:kk + 1])[0])
        net = Rf.base[kk] - u['shed'] + u['Pac'] + u['Pb'] + u['Pev'] - (Rf.ppv[kk] - u['curt'])
        Eb1 = Eb0 + DT * (P['eta_b'] * max(u['Pb'], 0) + min(u['Pb'], 0) / P['eta_b'])
        viol = max(viol, abs(net), max(0, P['Eb_min'] - Eb1 - 1e-9), max(0, Eb1 - P['Eb_max'] - 1e-9),
                   max(0, -u['shed']), max(0, u['shed'] - Rf.base[kk]), max(0, -u['curt']), max(0, u['curt'] - Rf.ppv[kk]))
P['disp_ev_before_ac'] = True
check('Islanded dispatch: balance and limits, 20000 random states x 2 orders', 'Sec. 3.3', viol, 1e-9)

# ------------------------------------------------------------- reproducibility of published numbers
# ERA5 weather: decoded events pass their checksums, and the half-hourly series reproduce the hourly data
import hwsmpc as _h
_ev = _h.era5_events()
check('ERA5 events: 20 heatwave events decoded, checksums verified', 'Sec. 2.2', abs(len(_ev) - 20), 0.5)
_Tr, _G = _h.era5_weather(1, 2 * SPD)
_, _T1, _G1 = _ev[2005]
check('ERA5 interpolation: T at full hours equals hourly data', 'Sec. 2.2', np.max(np.abs(_Tr[::2] - _T1[:SPD])), 1e-9)
check('ERA5 interpolation: daily irradiation preserved (relative error)', 'Sec. 2.2',
      abs(DT * _G[:SPD].sum() / _G1[:24].sum() - 1), 0.02)
rows = [json.loads(l) for l in open('results/metrics.jsonl')]
pub = [x for x in rows if x['case'] == 'A' and x['ctrl'] == 'DMPC' and int(x['seed']) == 1][0]
r = metrics(simulate(MPC(S=1, cvar=False, risk_outage=False), Realisation(1)), Realisation(1))
check(f"Realisation 1, DMPC, Case A cost reproduces {pub['total_cost']:.2f} INR", 'repro', r['total_cost'] - pub['total_cost'], 1e-6)
check('... and equals the stored result used for the tables', 'repro', r['discomfort_Kh'] - pub['discomfort_Kh'], 1e-9)

json.dump(CHECKS, open('results/implementation_audit.json', 'w'), indent=1)
lines = [f"{c['eq']} & {c['name'].replace('_', ' ').replace('&', 'and')} & {c['value']:.1e} & {'pass' if c['ok'] else 'FAIL'} \\\\"
         for c in CHECKS]
open('paper/tab_audit.tex', 'w').write('\n'.join(lines) + '\n')
print(f"\n{sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} checks passed")
