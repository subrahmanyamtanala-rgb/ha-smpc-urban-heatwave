"""Closed-loop co-simulation with EnergyPlus 24.1 as the thermal plant.

EnergyPlus replaces only the thermal plant of `hwsmpc.simulate`: the controllers, Kalman filter, dispatch,
battery, EV and grid logic are identical.  At every 30-min zone timestep the dispatched cooling and the
internal gains are written to EnergyPlus through actuators (OtherEquipment power level); the controller
measures the zone operative temperature (+0.1 K noise) at the end of the previous timestep.  Window solar
gains, envelope conduction, sky radiation, convection and internal radiant exchange are computed by
EnergyPlus.  During EnergyPlus warm-up days a proportional thermostat holds the operative temperature near 25.5 C.

Usage: python cosim_eplus.py [n_seeds]      -> results/metrics_eplus.jsonl
"""
import json, os, sys, time, shutil
from multiprocessing import Pool
import numpy as np
import hwsmpc
from hwsmpc import (P, DT, SPD, NSIM, Realisation, RBC, MPC, KF, dispatch, q_max, cop, base_load_nominal, metrics)
import eplus_validate as ev
from run_revision import OUTAGES, ALLC

EPDIR = os.path.dirname(ev.EP)
sys.path.insert(0, EPDIR)
from pyenergyplus.api import EnergyPlusAPI      # noqa: E402

SHGC = json.load(open('results/eplus_validation.json'))['shgc']
WORK = os.path.abspath('eplus_cosim')


def build_model():
    m = ev.model(SHGC, 'unused.csv', 'unused.csv')
    del m['Schedule:File']
    m['OtherEquipment']['Gains']['schedule_name'] = 'AlwaysOn'
    m['OtherEquipment']['Cooling']['schedule_name'] = 'AlwaysOn'
    m['OtherEquipment']['Gains']['design_level'] = 0.0
    m['OtherEquipment']['Cooling']['design_level'] = 0.0
    m['Output:Variable'] = {'o1': dict(key_value='House', variable_name='Zone Operative Temperature', reporting_frequency='Timestep'),
                            'o2': dict(key_value='House', variable_name='Zone Mean Air Temperature', reporting_frequency='Timestep')}
    return m


def simulate_eplus(controller, R, tag, v2b=True, oracle=False):
    d = os.path.join(WORK, tag)
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    ev.write_epw(os.path.join(d, 'w.epw'), Tu=R.T_u[:NSIM], G=R.G[:NSIM])
    json.dump(build_model(), open(os.path.join(d, 'in.epJSON'), 'w'))

    api = EnergyPlusAPI()
    st = api.state_manager.new_state()
    api.runtime.set_console_output_status(st, False)
    X = api.exchange
    S = dict(handles=None, k=0, Top=25.5, Tair=25.5, Eb=6.0, Ee=22.0, kf=KF([25.0, 28.0]),
             rng=np.random.default_rng(12345), started=False, done=False)
    log = {key: np.zeros(NSIM) for key in ('Tin', 'Tair', 'Qc', 'Pac', 'Pb', 'Pev', 'Pg', 'shed', 'curt', 'Eb', 'Ee',
                                           'home', 'ev_short')}

    def handles(state):
        if S['handles'] is None:
            if not X.api_data_fully_ready(state):
                return False
            h = dict(cool=X.get_actuator_handle(state, 'OtherEquipment', 'Power Level', 'Cooling'),
                     gain=X.get_actuator_handle(state, 'OtherEquipment', 'Power Level', 'Gains'),
                     top=X.get_variable_handle(state, 'Zone Operative Temperature', 'House'),
                     tair=X.get_variable_handle(state, 'Zone Mean Air Temperature', 'House'))
            assert min(h.values()) >= 0, h
            S['handles'] = h
        return True

    def begin(state):
        if not handles(state):
            return
        h = S['handles']
        if X.warmup_flag(state) or X.kind_of_sim(state) != 3:      # 3 = weather-file run period
            Qc = float(np.clip(3.0 * (S['Top'] - 25.5) + 3.0, 0, P['Q_rated']))
            X.set_actuator_value(state, h['cool'], -1000.0 * Qc)
            X.set_actuator_value(state, h['gain'], 1000.0 * (P['q_occ'] + P['f_int'] * base_load_nominal(1, 0)[0]))
            return
        k = S['k']
        if k >= NSIM:
            return
        S['started'] = True
        y = S['Top'] + S['rng'].normal(0, 0.1)
        if k > 0:
            S['kf'].update(y)
        home = R.ev_home(k)
        Eb, Ee = S['Eb'], S['Ee']
        if isinstance(controller, RBC):
            cmd = controller.act_rbc(k, y, Eb, Ee, home, R.ppv[k], R.base[k])
        else:
            controller.build(k, R, S['kf'].x, Eb, Ee, home, int(R.grid[k]), oracle=oracle)
            cmd = controller.act()
        Tc = R.T_c[k]
        u = dispatch(cmd, R, k, Eb, Ee, home, v2b, q_max(Tc, R.cap_mult), cop(Tc, R.cop_mult))
        X.set_actuator_value(state, h['cool'], -1000.0 * u['Qc'])
        X.set_actuator_value(state, h['gain'], 1000.0 * (P['q_occ'] + P['f_int'] * (R.base[k] - u['shed'])))
        qg_n = P['g_sol'] * R.G[k] + P['q_occ'] + P['f_int'] * base_load_nominal(1, k)[0]
        S['kf'].predict(u['Qc'], np.array([R.T_u[k], R.T_sa[k], qg_n]))
        Eb = Eb + DT * (P['eta_b'] * max(u['Pb'], 0) + min(u['Pb'], 0) / P['eta_b'])
        Ee = Ee + DT * (P['eta_ev'] * max(u['Pev'], 0) + min(u['Pev'], 0) / P['eta_ev'])
        nxt = k + 1
        dn, sn = nxt // SPD, nxt % SPD
        short = max(P['Eev_dep'] - Ee, 0.0) if (home and sn == R.dep[dn]) else 0.0
        if (k % SPD) == R.arr[k // SPD]:
            Ee = max(Ee - R.trip[k // SPD], 0.0)
        for key in ('Qc', 'Pac', 'Pb', 'Pev', 'Pg', 'shed', 'curt'):
            log[key][k] = u[key]
        log['Eb'][k], log['Ee'][k], log['home'][k], log['ev_short'][k] = Eb, Ee, float(home), short
        S['Eb'], S['Ee'] = Eb, Ee

    def end(state):
        if S['handles'] is None:
            return
        S['Top'] = X.get_variable_value(state, S['handles']['top'])
        S['Tair'] = X.get_variable_value(state, S['handles']['tair'])
        if S['started'] and not X.warmup_flag(state) and S['k'] < NSIM:
            log['Tin'][S['k']] = S['Top']
            log['Tair'][S['k']] = S['Tair']
            S['k'] += 1

    api.runtime.callback_begin_zone_timestep_before_init_heat_balance(st, begin)
    api.runtime.callback_end_zone_timestep_after_zone_reporting(st, end)
    X.request_variable(st, 'Zone Operative Temperature', 'House')
    X.request_variable(st, 'Zone Mean Air Temperature', 'House')
    rc = api.runtime.run_energyplus(st, ['-w', os.path.join(d, 'w.epw'), '-d', d, os.path.join(d, 'in.epJSON')])
    api.state_manager.delete_state(st)
    if rc != 0 or S['k'] != NSIM:
        raise RuntimeError(f'{tag}: rc={rc}, steps={S["k"]}')
    err = open(os.path.join(d, 'eplusout.err')).read()
    log['n_severe'] = err.count('** Severe  **')
    log['solve_time'] = np.mean(controller.solve_times) if controller.solve_times else 0.0
    log['solve_max'] = np.max(controller.solve_times) if controller.solve_times else 0.0
    shutil.rmtree(d, ignore_errors=True)
    return log


ID_PAR = None


def job(args):
    case, name, seed, ctl_par = args[:4]
    label = args[4] if len(args) > 4 else ('identified' if ctl_par else 'nominal')
    saved = {k: P[k] for k in ctl_par}
    P.update(ctl_par)                                # controller / KF model parameters only (plant is EnergyPlus)
    try:
        mk, kw = ALLC[name]
        R = Realisation(seed, outages=OUTAGES[case])
        t = time.time()
        tag = f'{case}_{name}_{seed}_{label}'
        lg = simulate_eplus(mk(), R, tag, **kw)
        m = metrics(lg, R)
    finally:
        P.update(saved)
    m.update(group='eplus', case=case, ctrl=name, seed=seed, model=label,
             n_severe=int(lg['n_severe']), wall_s=time.time() - t,
             air_disc_Kh=float(DT * np.sum(np.clip(lg['Tair'] - hwsmpc.comfort_upper(NSIM), 0, None))),
             air_min=float(lg['Tair'].min()), air_below20_h=float(DT * np.sum(lg['Tair'] < 20.0)),
             op_min=float(lg['Tin'].min()))
    if seed == 1:
        np.savez(f'results/traj_eplus_{tag}.npz', **{k: v for k, v in lg.items() if isinstance(v, np.ndarray)},
                 grid=R.grid[:NSIM], T_u=R.T_u[:NSIM], ppv=R.ppv[:NSIM], base=R.base[:NSIM])
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in m.items()}


VARIANTS = {'backoff': ({'backoff': 0.5}, 'nominal_bo'), 'tlo23': ({'T_lo': 23.0}, 'nominal_tlo23')}
if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[2] in VARIANTS:
    n = int(sys.argv[1])
    os.makedirs(WORK, exist_ok=True)
    ov, lab = VARIANTS[sys.argv[2]]
    J = [(c, nm, s, ov, lab) for s in range(1, n + 1) for c in ('A', 'B') for nm in ('HA-SMPC', 'DMPC')]
    J.sort(key=lambda j: 0 if 'SMPC' in j[1] else 1)
    t0 = time.time()
    with Pool(2) as pool, open('results/metrics_eplus.jsonl', 'a') as f:
        for i, r in enumerate(pool.imap_unordered(job, J)):
            f.write(json.dumps(r) + '\n'); f.flush()
            print(f'{i + 1}/{len(J)} {r["case"]} {r["ctrl"]} {r["model"]} s{r["seed"]} cost={r["total_cost"]:.0f} '
                  f'disc={r["discomfort_Kh"]:.2f} sev={r["n_severe"]} {r["wall_s"]:.0f}s [{time.time() - t0:.0f}s]', flush=True)
    sys.exit(0)

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    os.makedirs(WORK, exist_ok=True)
    idp = json.load(open('results/eplus_identification.json'))['par_id']
    J = []
    for s in range(1, n + 1):
        for c in ('A', 'B'):
            J += [(c, nm, s, {}) for nm in ('HA-SMPC', 'SMPC-noV2B', 'DMPC', 'RBC')]
            J += [(c, nm, s, idp) for nm in ('HA-SMPC', 'DMPC')]
    J.sort(key=lambda j: 0 if 'SMPC' in j[1] else 1)
    t0 = time.time()
    with Pool(2) as pool, open('results/metrics_eplus.jsonl', 'w') as f:
        for i, r in enumerate(pool.imap_unordered(job, J)):
            f.write(json.dumps(r) + '\n'); f.flush()
            print(f'{i + 1}/{len(J)} {r["case"]} {r["ctrl"]} {r["model"]} s{r["seed"]} cost={r["total_cost"]:.0f} '
                  f'disc={r["discomfort_Kh"]:.2f} sev={r["n_severe"]} {r["wall_s"]:.0f}s [{time.time() - t0:.0f}s]', flush=True)
