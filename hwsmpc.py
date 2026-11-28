"""
Heatwave-aware scenario MPC (HA-SMPC) for a residential building with PV,
stationary battery and a bidirectional EV (vehicle-to-building, V2B).

Multiscale boundary-condition chain used by the plant and the controllers:
    regional (rural) air temperature T_r
      -> urban canopy air temperature  T_u = T_r + dT_UHI(t, heatwave intensity)
      -> condenser inlet temperature   T_c = T_u + dT_cond(G)      (local microclimate)
      -> sol-air temperature           T_sa = T_u + a*f*G/h_o       (envelope boundary)
      -> indoor air temperature        2R2C envelope model

Weather: reanalysis data for Visakhapatnam, India (17.7 N, 83.2 E). Realisation i uses the hottest
four-day pre-monsoon spell (April-June) of year 2004 + i (i = 1..20): ERA5-Land 2-m air temperature and
ERA5 global horizontal irradiance, hourly, from data/era5_vizag_raw.txt. Loads, EV behaviour, UHI-intensity
scaling, forecast errors and plant perturbations remain synthetic. WEATHER = 'synthetic' restores the
constructed heatwave profile of the earlier version. Units: kW, kWh, degC, h, INR.
"""
import time
import numpy as np
import cvxpy as cp
from scipy.linalg import expm

DT = 0.5                      # h
SPD = int(24 / DT)            # steps per day (48)
NDAYS = 7
NSIM = NDAYS * SPD            # 336 closed-loop steps
NH = SPD                      # prediction horizon: 24 h
HW_DAYS = (2, 3, 4, 5)        # heatwave days (0-indexed): days 3-6

# ----------------------------------------------------------------------------- parameters
P = dict(
    # envelope (control model, nominal)
    C_in=0.833, C_w=11.1,               # kWh/K
    H_win=0.10, H_wo=0.18, H_iw=0.80,   # kW/K
    g_sol=0.0011,                       # kW per W/m2 transmitted solar gain
    q_occ=0.25, f_int=0.70,             # occupant gain (kW), share of plug load as heat
    alpha_sa=0.65, f_sa=0.45, h_o=17.0, # sol-air parameters
    # split air conditioners (2 x 1.5 TR)
    Q_rated=10.5, cap_slope=0.011,      # kWth at 35 C, fractional derate per K
    COP_ref=3.6, cop_slope=0.022,       # COP at 35 C condenser inlet, fractional per K
    # PV
    P_pv=6.0, beta_pv=0.004, noct=45.0, eta_bos=0.93,
    # stationary battery
    E_b=10.0, Pb_max=5.0, eta_b=0.95, Eb_min=1.0, Eb_max=9.5, c_deg_b=2.5,
    # EV (bidirectional charger)
    E_ev=30.0, Pev_max=7.2, eta_ev=0.93, Eev_floor=9.0, Eev_max=28.5, Eev_dep=24.0,
    c_deg_ev=3.5,
    # grid / tariff (INR/kWh)
    P_imp_max=7.0, P_exp_max=5.0, p_off=5.0, p_norm=7.0, p_peak=9.5, p_exp=3.0,
    dr_thr=4.0, dr_sur=20.0,            # heatwave DR: surcharge above 4 kW in 14:00-23:00
    # comfort and penalties
    T_up_day=26.0, T_up_night=27.0, T_lo=21.0,
    w_comf=60.0, w_shed=200.0, w_ev=50.0, v_b=6.0, v_ev=7.0,
    cvar_alpha=0.8, cvar_lam=1.0,
    # urban heat island model and outage-risk model (planning assumptions)
    U_night=2.5, U_day=0.8, uhi_gamma=0.06, T_ref=38.0,
    p_out=0.3, out_dur_lo=2, out_dur_hi=8,     # duration in steps (1-4 h)
    mismatch=0.10,                             # plant parameter perturbation half-range
    backoff=0.0,                               # K, tightening of the controller's upper comfort bound
    reserve_b=0.0,                             # kWh, rule-based battery reserve in the DR window on heatwave days (0: off)
    w_res=40.0,                                # INR/kWh per step, penalty on the soft reserve
    dTc0=1.0, dTcG=2.0,                        # condenser-inlet increment above canopy air (K, K per kW/m2)
    disp_ev_before_ac=True,                    # islanded deficit order: battery, EV, AC, load (False: battery, AC, EV, load)
)

T_MAX = np.array([36.0, 38.0, 41.5, 43.5, 44.5, 42.5, 38.5, 37.0, 37.0])   # synthetic profile (WEATHER='synthetic')
T_MIN = np.array([28.0, 28.5, 30.0, 31.0, 32.0, 31.5, 29.5, 29.0, 29.0])

WEATHER = 'era5'                 # 'era5' (measured reanalysis) or 'synthetic'
T_SHIFT = 0.0                    # K, uniform shift of the ERA5 air temperature (delta-method morphing)
_ERA5 = None


def era5_events(path=None):
    """Decode the 20 Visakhapatnam heatwave events: {year: (start_date, T2m[240 h], GHI[240 h])}."""
    global _ERA5
    if _ERA5 is None:
        import os
        path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'era5_vizag_raw.txt')
        ev = {}
        for line in open(path):
            if line.startswith('#') or not line.strip():
                continue
            d, cs, code = line.split()
            v = np.array([int(code[i:i + 2], 36) for i in range(0, len(code), 2)])
            a, g = v[0::2], v[1::2]
            assert (7 * a + g).sum() == int(cs), f'checksum failed for {d}'
            ev[int(d[:4])] = (d, (a + 150) / 10.0, g.astype(float))
        _ERA5 = ev
    return _ERA5


def era5_year(seed):
    return 2005 + (seed - 1) % 20


def era5_weather(seed, n):
    """Half-hourly regional air temperature and GHI for the event of this seed (n steps from 00:00)."""
    _, T, G = era5_events()[era5_year(seed)]
    th = np.arange(len(T), dtype=float)                 # T2m: instantaneous at hh:00
    tg = th - 0.5                                       # GHI: mean of the preceding hour -> centred at hh-0.5
    t = np.arange(n) * DT
    T_r = np.interp(t, th, T) + T_SHIFT                 # temperature at the start of each step
    G_r = np.clip(np.interp(t + DT / 2, tg, G), 0, None)   # irradiance at the middle of each step
    return T_r, G_r


def hours(n):
    return (np.arange(n) * DT) % 24.0


def tariff(n):
    h = hours(n)
    p = np.full(n, P['p_norm'])
    p[(h >= 22) | (h < 6)] = P['p_off']
    p[(h >= 18) & (h < 22)] = P['p_peak']
    return p


def dr_threshold(k0, n):
    """Import level above which the heatwave DR surcharge applies (99 = inactive)."""
    idx = np.arange(k0, k0 + n)
    d, s = idx // SPD, idx % SPD
    thr = np.full(n, 99.0)
    on = np.isin(d, HW_DAYS) & (s >= 28) & (s < 46)
    thr[on] = P['dr_thr']
    return thr


def comfort_upper(n, k0=0):
    h = hours(k0 + n)[k0:]
    return np.where((h >= 6) & (h < 22), P['T_up_day'], P['T_up_night'])


def base_load_nominal(n, k0=0):
    h = hours(k0 + n)[k0:]
    b = np.full(n, 0.5)
    b[h < 5] = 0.35
    b[(h >= 5) & (h < 8)] = 0.9
    b[(h >= 17) & (h < 18)] = 0.8
    b[(h >= 18) & (h < 23)] = 1.3
    return b


# ----------------------------------------------------------------------------- weather chain
def rural_temperature(tmax, tmin, ndays):
    n = ndays * SPD
    T = np.zeros(n)
    for i in range(n):
        d, h = i // SPD, (i % SPD) * DT
        if h < 5.5:
            dp = max(d - 1, 0)
            hh = h + 24.0
            T[i] = tmin[d] + (tmax[dp] - tmin[d]) * (1 + np.cos(np.pi * (hh - 14.5) / 15.0)) / 2
        elif h <= 14.5:
            T[i] = tmin[d] + (tmax[d] - tmin[d]) * (1 - np.cos(np.pi * (h - 5.5) / 9.0)) / 2
        else:
            T[i] = tmin[d + 1] + (tmax[d] - tmin[d + 1]) * (1 + np.cos(np.pi * (h - 14.5) / 15.0)) / 2
    return T


def irradiance(ndays, haze):
    n = ndays * SPD
    h = (np.arange(n) * DT + DT / 2) % 24.0
    s = np.clip(np.sin(np.pi * (h - 5.6) / 12.9), 0, None) ** 1.2
    return 980.0 * s * np.repeat(haze, SPD)


def uhi_increment(T_r_days_max, n, scale=None):
    """Urban heat-island increment: nocturnal maximum, amplified on hotter days."""
    h = (np.arange(n) * DT) % 24.0
    w_night = 0.5 * (1 + np.cos(np.pi * np.clip(np.abs(((h - 2.0) + 12) % 24 - 12) / 10.0, 0, 1)))
    base = P['U_day'] + (P['U_night'] - P['U_day']) * w_night
    d = np.arange(n) // SPD
    amp = 1.0 + P['uhi_gamma'] * np.clip(T_r_days_max[d] - P['T_ref'], 0, None)
    if scale is not None:
        amp = amp * scale[d]
    return base * amp


def boundary_conditions(T_r, G, dT_uhi, urban=True):
    T_u = T_r + dT_uhi if urban else T_r.copy()
    T_c = T_u + (P['dTc0'] + P['dTcG'] * G / 1000.0 if urban else 0.0)
    T_sa = T_u + P['alpha_sa'] * P['f_sa'] * G / P['h_o']
    return T_u, T_c, T_sa


def cop(Tc, slope_mult=1.0):
    return np.clip(P['COP_ref'] * (1 - P['cop_slope'] * slope_mult * (Tc - 35.0)), 1.5, None)


def q_max(Tc, mult=1.0):
    return mult * P['Q_rated'] * (1 - P['cap_slope'] * (Tc - 35.0))


def pv_power(G, T_amb):
    Tcell = T_amb + (P['noct'] - 20.0) / 800.0 * G
    return np.clip(P['P_pv'] * G / 1000.0 * (1 - P['beta_pv'] * (Tcell - 25.0)) * P['eta_bos'], 0, None)


# ----------------------------------------------------------------------------- thermal model
def thermal_matrices(par):
    """Exact ZOH discretisation of the 2R2C model.  x=[T_in,T_w], u=Q_c, d=[T_u,T_sa,Q_gain]."""
    Ci, Cw = par['C_in'], par['C_w']
    Hwin, Hwo, Hiw = par['H_win'], par['H_wo'], par['H_iw']
    A = np.array([[-(Hwin + Hiw) / Ci, Hiw / Ci],
                  [Hiw / Cw, -(Hwo + Hiw) / Cw]])
    B = np.array([[-1.0 / Ci], [0.0]])
    E = np.array([[Hwin / Ci, 0.0, 1.0 / Ci],
                  [0.0, Hwo / Cw, 0.0]])
    M = np.zeros((6, 6))
    M[:2, :2] = A
    M[:2, 2:3] = B
    M[:2, 3:6] = E
    Md = expm(M * DT)
    return Md[:2, :2], Md[:2, 2:3], Md[:2, 3:6]


# ----------------------------------------------------------------------------- truth generator
class Realisation:
    """One Monte-Carlo realisation: true weather, loads, EV behaviour, plant perturbation."""

    def __init__(self, seed, outages=(), urban=True):
        rng = np.random.default_rng(seed)
        self.rng_fc = np.random.default_rng(seed + 10_000)
        nd = NDAYS + 2
        tmax = T_MAX[:nd] + rng.normal(0, 0.7, nd)
        tmin = T_MIN[:nd] + rng.normal(0, 0.5, nd)
        T_r = rural_temperature(tmax, tmin, nd - 1)
        n = len(T_r)
        ar = np.zeros(n)
        for i in range(1, n):
            ar[i] = 0.9 * ar[i - 1] + rng.normal(0, 0.15)
        self.T_r = T_r + ar
        self.tmax_nom = T_MAX
        self.haze = rng.uniform(0.78, 0.95, nd - 1)
        self.G = irradiance(nd - 1, self.haze) * np.clip(rng.normal(1, 0.05, n), 0.7, 1.15)
        self.year = None
        if WEATHER == 'era5':
            # measured reanalysis weather; the random draws above are kept so that all other
            # random inputs (loads, EV, UHI scale, plant) are identical to the synthetic-weather runs
            self.year = era5_year(seed)
            self.T_r, self.G = era5_weather(seed, n)
            tmax = np.array([self.T_r[d * SPD:(d + 1) * SPD].max() for d in range(nd - 1)] + [self.T_r[-SPD:].max()])
            self.tmax_nom = tmax
        self.uhi_scale = rng.uniform(0.85, 1.15, nd)
        self.dT_uhi = uhi_increment(tmax, n, self.uhi_scale)
        if not urban:                      # counterfactual: no UHI, no condenser microclimate
            self.dT_uhi = np.zeros(n)
        self.T_u, self.T_c, self.T_sa = boundary_conditions(self.T_r, self.G, self.dT_uhi, urban=urban)
        self.base = base_load_nominal(n) * np.clip(1 + rng.normal(0, 0.08, n), 0.6, 1.4)
        self.ppv = pv_power(self.G, self.T_u)
        # EV daily behaviour
        self.dep = rng.integers(17, 20, nd)       # 08:30-09:30
        self.arr = rng.integers(35, 40, nd)       # 17:30-19:30
        self.trip = rng.uniform(6.0, 10.0, nd)
        self.n = n
        # grid availability (1 = connected)
        self.grid = np.ones(n)
        for (a, b) in outages:
            self.grid[a:b] = 0.0
        # plant perturbation
        self.par = dict(P)
        for key in ('C_in', 'C_w', 'H_win', 'H_wo', 'H_iw', 'g_sol'):
            self.par[key] = P[key] * (1 + P['mismatch'] * rng.uniform(-1, 1))
        self.cop_mult = 1 + P['mismatch'] * rng.uniform(-1, 1)
        self.cap_mult = 1 + 0.5 * P['mismatch'] * rng.uniform(-1, 1)

    def ev_home(self, k):
        d, s = k // SPD, k % SPD
        return not (self.dep[d] <= s < self.arr[d])

    def q_gain(self, G, base):
        return P['g_sol'] * G + P['q_occ'] + P['f_int'] * base


# ----------------------------------------------------------------------------- EV profiles over a horizon
def ev_profile(k, n, dep, arr, trip):
    """Presence mask, trip deduction and energy requirement over horizon steps j=0..n-1."""
    mask = np.zeros(n)
    tr = np.zeros(n)
    req = np.zeros(n)
    for j in range(n):
        a = k + j
        d, s = a // SPD, a % SPD
        home = not (dep[d] <= s < arr[d])
        mask[j] = 1.0 if home else 0.0
        if s == arr[d]:
            tr[j] = trip[d]
    for j in range(n):
        nxt = k + j + 1
        d, s = nxt // SPD, nxt % SPD
        if s == dep[d] and mask[j] == 1.0:
            req[j] = P['Eev_dep']
        elif mask[j] == 1.0:
            req[j] = P['Eev_floor']
    return mask, tr, req


# ----------------------------------------------------------------------------- MPC
class MPC:
    """Scenario MPC with first-stage non-anticipativity and a CVaR term on comfort/shed risk.

    S=1 gives a certainty-equivalent (deterministic) MPC.
    """

    def __init__(self, S=8, v2b=True, cvar=True, urban_model=True, risk_outage=True, name='SMPC'):
        self.S, self.v2b, self.urban_model, self.risk_outage, self.name = S, v2b, urban_model, risk_outage, name
        self.Ad, self.Bd, self.Ed = thermal_matrices(P)
        S, N = S, NH
        self.p = {nm: cp.Parameter((S, N), name=nm) for nm in
                  ('Din', 'Dw', 'Tup', 'Qmax', 'cinv', 'Pbase', 'Ppv', 'Gim', 'Gex', 'Thr',
                   'Mev', 'Mv2b', 'Trip', 'Ereq', 'price')}
        self.x0 = cp.Parameter(4, name='x0')
        V = lambda: cp.Variable((S, N), nonneg=True)
        Qc, Pbc, Pbd, Pec, Ped, Pim, Pex, Pcu, Psh, eu, el, Pexc, evs = [V() for _ in range(13)]
        Tin, Tw = cp.Variable((S, N + 1)), cp.Variable((S, N + 1))
        Eb, Ee = cp.Variable((S, N + 1)), cp.Variable((S, N + 1))
        p = self.p
        a11, a12, a21, a22 = self.Ad[0, 0], self.Ad[0, 1], self.Ad[1, 0], self.Ad[1, 1]
        b1, b2 = self.Bd[0, 0], self.Bd[1, 0]
        c = [Tin[:, 0] == self.x0[0], Tw[:, 0] == self.x0[1],
             Eb[:, 0] == self.x0[2], Ee[:, 0] == self.x0[3],
             Tin[:, 1:] == a11 * Tin[:, :-1] + a12 * Tw[:, :-1] + b1 * Qc + p['Din'],
             Tw[:, 1:] == a21 * Tin[:, :-1] + a22 * Tw[:, :-1] + b2 * Qc + p['Dw'],
             Tin[:, 1:] <= p['Tup'] + eu, Tin[:, 1:] >= P['T_lo'] - el,
             Qc <= p['Qmax'],
             Pim - Pex == p['Pbase'] + cp.multiply(p['cinv'], Qc) + Pbc - Pbd + Pec - Ped
             - p['Ppv'] + Pcu - Psh,
             Psh <= p['Pbase'], Pcu <= p['Ppv'],
             Pim <= p['Gim'], Pex <= p['Gex'],
             Pexc >= Pim - p['Thr'],
             Pbc <= P['Pb_max'], Pbd <= P['Pb_max'],
             Eb[:, 1:] == Eb[:, :-1] + DT * (P['eta_b'] * Pbc - Pbd / P['eta_b']),
             Eb >= P['Eb_min'], Eb <= P['Eb_max'],
             Pec <= p['Mev'], Ped <= p['Mv2b'],
             Ee[:, 1:] == Ee[:, :-1] + DT * (P['eta_ev'] * Pec - Ped / P['eta_ev']) - p['Trip'],
             Ee[:, 1:] + evs >= p['Ereq'], Ee <= P['Eev_max']]
        self.reserve = P['reserve_b'] > 0
        res_pen = 0
        if self.reserve:                       # soft battery reserve (rule-based benchmark)
            rs = V()
            p['Ebres'] = cp.Parameter((S, N), name='Ebres', nonneg=True)
            c.append(Eb[:, 1:] + rs >= p['Ebres'])
            res_pen = DT * P['w_res'] * cp.sum(rs, axis=1)
        if S > 1:
            for v in (Qc, Pbc, Pbd, Pec, Ped):
                c.append(v[1:, 0] == v[0, 0])
        cost = DT * cp.sum(cp.multiply(p['price'], Pim) - P['p_exp'] * Pex + P['dr_sur'] * Pexc
                           + P['c_deg_b'] * (Pbc + Pbd) + P['c_deg_ev'] * (Pec + Ped), axis=1) \
            - P['v_b'] * Eb[:, N] - P['v_ev'] * Ee[:, N] + res_pen
        risk = DT * cp.sum(P['w_comf'] * (eu + el) + P['w_shed'] * Psh, axis=1) + P['w_ev'] * cp.sum(evs, axis=1)
        obj = cp.sum(cost + risk) / S
        z = None
        if cvar and S > 1:
            z = cp.Variable()
            obj = obj + P['cvar_lam'] * (z + cp.sum(cp.pos(risk - z)) / ((1 - P['cvar_alpha']) * S))
        self.prob = cp.Problem(cp.Minimize(obj), c)
        self.v = dict(Qc=Qc, Pbc=Pbc, Pbd=Pbd, Pec=Pec, Ped=Ped, Tin=Tin, Tw=Tw, Pim=Pim, Pex=Pex, Pcu=Pcu, Psh=Psh,
                      Eb=Eb, Ee=Ee, eu=eu, el=el, evs=evs, Pexc=Pexc)
        self.risk_expr, self.zeta = risk, z          # exposed for the implementation audit only
        self.solve_times = []

    # ---- scenario construction
    def build(self, k, R, xhat, Eb0, Ee0, ev_home_now, grid_now, oracle=False):
        S, N = self.S, NH
        rng = R.rng_fc
        idx = np.arange(k, k + N)
        # issued forecast (shared by all forecasting controllers at this step)
        eT = np.cumsum(rng.normal(0, 0.26, N))
        eG = np.clip(np.cumsum(rng.normal(0, 0.03, N)), -0.6, 0.6)
        if oracle:
            Tr_f, G_f = R.T_r[idx], R.G[idx]
        else:
            Tr_f, G_f = R.T_r[idx] + eT, R.G[idx] * (1 + eG)
        out = {key: np.zeros((S, N)) for key in self.p}
        hd = idx // SPD
        for s in range(S):
            if oracle:
                Tr, G = Tr_f, G_f
                base = R.base[idx]
                uhi = R.dT_uhi[idx]
                dep, arr, trip = R.dep, R.arr, R.trip
                grid = R.grid[idx]
            else:
                if s == 0:
                    Tr, G = Tr_f, G_f
                    base = base_load_nominal(N, k)
                    scale = np.ones(NDAYS + 3)
                    dep = np.full(NDAYS + 3, 18); arr = np.full(NDAYS + 3, 37); trip = np.full(NDAYS + 3, 8.0)
                else:
                    Tr = Tr_f + np.cumsum(rng.normal(0, 0.26, N))
                    G = np.clip(G_f * (1 + np.clip(np.cumsum(rng.normal(0, 0.03, N)), -0.6, 0.6)), 0, None)
                    base = base_load_nominal(N, k) * np.clip(1 + rng.normal(0, 0.08, N), 0.6, 1.4)
                    scale = rng.uniform(0.85, 1.15, NDAYS + 3)
                    dep = rng.integers(17, 20, NDAYS + 3); arr = rng.integers(35, 40, NDAYS + 3)
                    trip = rng.uniform(6.0, 10.0, NDAYS + 3)
                # condition EV schedule on what is observed now
                d0, s0 = k // SPD, k % SPD
                dep, arr = dep.copy(), arr.copy()
                if ev_home_now:
                    if s0 < arr[d0] and dep[d0] <= s0:          # home now -> not yet departed or back
                        if s0 < 34:
                            dep[d0] = s0 + 1
                        else:
                            arr[d0] = s0
                else:
                    if dep[d0] > s0:
                        dep[d0] = s0
                    if arr[d0] <= s0:
                        arr[d0] = s0 + 1
                tm = np.concatenate([R.tmax_nom, np.full(NDAYS + 3, R.tmax_nom[-1])])[:NDAYS + 3]
                uhi = uhi_increment(tm, k + N, scale)[k:k + N]
                # grid availability scenarios
                grid = np.ones(N)
                if grid_now == 0:
                    rem = 3 if S == 1 else int(rng.integers(1, 7))
                    grid[:rem] = 0.0
                if self.risk_outage and S > 1:
                    for d in np.unique(hd):
                        if d in HW_DAYS and rng.random() < P['p_out']:
                            dur = int(rng.integers(P['out_dur_lo'], P['out_dur_hi'] + 1))
                            st = d * SPD + int(rng.integers(28, 46 - dur + 1))
                            js = np.arange(st, st + dur) - k
                            js = js[(js >= 1) & (js < N)]
                            grid[js] = 0.0
                grid[0] = float(grid_now)
            T_u, T_c, T_sa = boundary_conditions(Tr, G, uhi, urban=self.urban_model)
            qg = P['g_sol'] * G + P['q_occ'] + P['f_int'] * base
            D = (self.Ed @ np.vstack([T_u, T_sa, qg]))
            out['Din'][s], out['Dw'][s] = D[0], D[1]
            out['Tup'][s] = comfort_upper(N, k) - P['backoff']     # controller-side margin (metric unchanged)
            out['Qmax'][s] = q_max(T_c)
            out['cinv'][s] = 1.0 / cop(T_c)
            out['Pbase'][s] = base
            out['Ppv'][s] = pv_power(G, T_u)
            out['Gim'][s] = grid * P['P_imp_max']
            out['Gex'][s] = grid * P['P_exp_max']
            out['Thr'][s] = dr_threshold(k, N)
            m, tr, req = ev_profile(k, N, dep, arr, trip)
            m[0] = 1.0 if ev_home_now else 0.0
            if not ev_home_now:
                req[0] = 0.0
            out['Mev'][s] = m * P['Pev_max']
            out['Mv2b'][s] = m * P['Pev_max'] * (1.0 if self.v2b else 0.0)
            out['Trip'][s] = tr
            out['Ereq'][s] = req
            out['price'][s] = tariff(k + N)[k:k + N]
            if self.reserve:
                hod = (idx + 1) % SPD
                inwin = np.isin((idx + 1) // SPD, HW_DAYS) & (hod >= 28) & (hod < 46)
                out['Ebres'][s] = np.where(inwin, P['reserve_b'], 0.0)
        for key, val in out.items():
            self.p[key].value = val
        self.x0.value = np.array([xhat[0], xhat[1], Eb0, Ee0])

    def act(self):
        t0 = time.perf_counter()
        self.prob.solve(solver=cp.HIGHS)
        self.solve_times.append(time.perf_counter() - t0)
        if self.prob.status not in ('optimal', 'optimal_inaccurate'):
            raise RuntimeError(f'{self.name}: {self.prob.status}')
        g = lambda nm: float(self.v[nm].value[0, 0])
        return dict(Qc=max(g('Qc'), 0), Pb=g('Pbc') - g('Pbd'), Pev=g('Pec') - g('Ped'))


# ----------------------------------------------------------------------------- rule-based baseline
class RBC:
    name = 'RBC'

    def __init__(self):
        self.integ = 0.0
        self.solve_times = []

    def act_rbc(self, k, Tin_meas, Eb, Ee, ev_home, ppv_now, base_now):
        h = (k % SPD) * DT
        sp = (P['T_up_day'] if 6 <= h < 22 else P['T_up_night']) - 1.0
        e = Tin_meas - sp
        self.integ = np.clip(self.integ + e * DT, -2.0, 8.0)
        Qc = float(np.clip(2.0 * e + 0.8 * self.integ + 3.0, 0, P['Q_rated']))
        surplus = ppv_now - base_now - Qc / 3.0
        if surplus > 0:
            Pb = min(surplus, P['Pb_max'])
        elif 18 <= h < 22:
            Pb = -min(-surplus, P['Pb_max'])
        else:
            Pb = 0.0
        Pev = P['Pev_max'] if (ev_home and Ee < 27.0) else 0.0
        return dict(Qc=Qc, Pb=Pb, Pev=Pev)


# ----------------------------------------------------------------------------- Kalman filter for envelope state
class KF:
    def __init__(self, x0):
        self.A, self.B, self.E = thermal_matrices(P)
        self.x = np.array(x0, float)
        self.Pm = np.diag([0.5, 2.0])
        self.Q = np.diag([0.05, 0.02])
        self.R = 0.01

    def predict(self, Qc, d):
        self.x = self.A @ self.x + (self.B[:, 0] * Qc) + self.E @ d
        self.Pm = self.A @ self.Pm @ self.A.T + self.Q

    def update(self, y):
        H = np.array([1.0, 0.0])
        S = H @ self.Pm @ H + self.R
        K = self.Pm @ H / S
        self.x = self.x + K * (y - self.x[0])
        self.Pm = (np.eye(2) - np.outer(K, H)) @ self.Pm


# ----------------------------------------------------------------------------- closed loop
def dispatch(cmd, R, k, Eb, Ee, ev_home, v2b, Qmax_true, cop_true):
    """Real-time power balancing on the true plant.  Returns applied quantities."""
    Qc = min(cmd['Qc'], Qmax_true)
    Pb = float(np.clip(cmd['Pb'], -P['Pb_max'], P['Pb_max']))
    Pev = float(np.clip(cmd['Pev'], -P['Pev_max'], P['Pev_max'])) if ev_home else 0.0
    if not v2b:
        Pev = max(Pev, 0.0)
    # energy limits over the step
    Pb = min(Pb, (P['Eb_max'] - Eb) / (DT * P['eta_b']))
    Pb = max(Pb, -(Eb - P['Eb_min']) * P['eta_b'] / DT)
    if ev_home:
        Pev = min(Pev, (P['Eev_max'] - Ee) / (DT * P['eta_ev']))
        floor = P['Eev_floor']
        Pev = max(Pev, -max(Ee - floor, 0) * P['eta_ev'] / DT)
    ppv, base = R.ppv[k], R.base[k]
    shed, curt = 0.0, 0.0
    net = base + Qc / cop_true + Pb + Pev - ppv
    if R.grid[k] == 1:
        if net > P['P_imp_max']:
            ex = net - P['P_imp_max']
            for name in ('Pev', 'Pb'):
                val = Pev if name == 'Pev' else Pb
                red = min(ex, max(val, 0))
                if name == 'Pev':
                    Pev -= red
                else:
                    Pb -= red
                ex -= red
            if ex > 0:
                dq = min(ex * cop_true, Qc); Qc -= dq; ex -= dq / cop_true
            net = base + Qc / cop_true + Pb + Pev - ppv
        if net < -P['P_exp_max']:
            curt = -P['P_exp_max'] - net
            net = -P['P_exp_max']
        Pg = net
    else:
        if net > 0:   # deficit: use storage then curtail AC then shed
            ex = net
            dmin_b = -min(P['Pb_max'], (Eb - P['Eb_min']) * P['eta_b'] / DT)
            d = min(ex, Pb - dmin_b); Pb -= d; ex -= d

            def use_ev(ex, Pev):
                if ev_home:
                    dmin_e = -min(P['Pev_max'], max(Ee - P['Eev_floor'], 0) * P['eta_ev'] / DT) if v2b else 0.0
                    d = max(min(ex, Pev - dmin_e), 0.0); Pev -= d; ex -= d
                return ex, Pev

            def cut_ac(ex, Qc):
                if ex > 0:
                    dq = min(ex * cop_true, Qc); Qc -= dq; ex -= dq / cop_true
                return ex, Qc
            if P['disp_ev_before_ac']:
                ex, Pev = use_ev(ex, Pev); ex, Qc = cut_ac(ex, Qc)
            else:
                ex, Qc = cut_ac(ex, Qc); ex, Pev = use_ev(ex, Pev)
            if ex > 0:
                shed = min(ex, base); ex -= shed
        elif net < 0:  # surplus: store then curtail PV
            ex = -net
            cmax_b = min(P['Pb_max'], (P['Eb_max'] - Eb) / (DT * P['eta_b']))
            d = min(ex, cmax_b - Pb); d = max(d, 0); Pb += d; ex -= d
            if ev_home:
                cmax_e = min(P['Pev_max'], (P['Eev_max'] - Ee) / (DT * P['eta_ev']))
                d = max(min(ex, cmax_e - Pev), 0); Pev += d; ex -= d
            curt = ex
        Pg = 0.0
    return dict(Qc=Qc, Pb=Pb, Pev=Pev, Pg=Pg, shed=shed, curt=curt, Pac=Qc / cop_true)


def simulate(controller, R, v2b=True, oracle=False, record=False):
    par = R.par
    if getattr(R, 'plant', None) is not None:      # alternative true plant (e.g. 12-state reference model)
        Ad, Bd, Ed, x = R.plant
        x = np.array(x, float)
    else:
        Ad, Bd, Ed = thermal_matrices(par)
        x = np.array([25.0, 29.0])
    Eb, Ee = 0.6 * P['E_b'], 22.0
    kf = KF([25.0, 28.0])
    meas_rng = np.random.default_rng(12345)
    log = {key: np.zeros(NSIM) for key in
           ('Tin', 'Qc', 'Pac', 'Pb', 'Pev', 'Pg', 'shed', 'curt', 'Eb', 'Ee', 'home', 'ev_short')}
    for k in range(NSIM):
        y = x[0] + meas_rng.normal(0, 0.1)
        if k > 0:
            kf.update(y)
        home = R.ev_home(k)
        if isinstance(controller, RBC):
            cmd = controller.act_rbc(k, y, Eb, Ee, home, R.ppv[k], R.base[k])
        else:
            xhat = kf.x if not oracle else x
            controller.build(k, R, xhat, Eb, Ee, home, int(R.grid[k]), oracle=oracle)
            cmd = controller.act()
        Tc = R.T_c[k]
        u = dispatch(cmd, R, k, Eb, Ee, home, v2b, q_max(Tc, R.cap_mult), cop(Tc, R.cop_mult))
        # true plant update
        qg = par['g_sol'] * R.G[k] + P['q_occ'] + P['f_int'] * (R.base[k] - u['shed'])
        d = np.array([R.T_u[k], R.T_sa[k], qg])
        x = Ad @ x + Bd[:, 0] * u['Qc'] + Ed @ d
        # KF predict with nominal model and nominal disturbance estimate
        qg_n = P['g_sol'] * R.G[k] + P['q_occ'] + P['f_int'] * base_load_nominal(1, k)[0]
        kf.predict(u['Qc'], np.array([R.T_u[k], R.T_sa[k], qg_n]))
        Eb = Eb + DT * (P['eta_b'] * max(u['Pb'], 0) + min(u['Pb'], 0) / P['eta_b'])
        Ee = Ee + DT * (P['eta_ev'] * max(u['Pev'], 0) + min(u['Pev'], 0) / P['eta_ev'])
        # departure check and trip deduction
        nxt = k + 1
        dn, sn = nxt // SPD, nxt % SPD
        short = 0.0
        if home and sn == R.dep[dn]:
            short = max(P['Eev_dep'] - Ee, 0.0)
        if (k % SPD) == R.arr[k // SPD]:
            Ee = max(Ee - R.trip[k // SPD], 0.0)
        for key in ('Qc', 'Pac', 'Pb', 'Pev', 'Pg', 'shed', 'curt'):
            log[key][k] = u[key]
        log['Tin'][k] = x[0]
        log['Eb'][k], log['Ee'][k], log['home'][k], log['ev_short'][k] = Eb, Ee, float(home), short
    log['solve_time'] = np.mean(controller.solve_times) if controller.solve_times else 0.0
    log['solve_max'] = np.max(controller.solve_times) if controller.solve_times else 0.0
    return log


# ----------------------------------------------------------------------------- metrics
def metrics(log, R):
    k = np.arange(NSIM)
    price = tariff(NSIM)
    thr = dr_threshold(0, NSIM)
    Pg = log['Pg']
    imp, exp_ = np.clip(Pg, 0, None), np.clip(-Pg, 0, None)
    sur = np.clip(imp - thr, 0, None)
    hw = np.isin(k // SPD, HW_DAYS)
    win = thr < 50
    Tup = comfort_upper(NSIM)
    Tin = log['Tin']
    out = dict(
        energy_cost=float(DT * np.sum(price * imp - P['p_exp'] * exp_)),
        dr_surcharge=float(DT * P['dr_sur'] * np.sum(sur)),
        deg_cost=float(DT * (P['c_deg_b'] * np.sum(np.abs(log['Pb'])) + P['c_deg_ev'] * np.sum(np.abs(log['Pev'])))),
        import_kwh=float(DT * imp.sum()),
        ac_kwh=float(DT * log['Pac'].sum()),
        peak_dr=float(imp[win].max()),
        discomfort_Kh=float(DT * np.sum(np.clip(Tin - Tup, 0, None))),
        discomfort_hw_Kh=float(DT * np.sum(np.clip(Tin - Tup, 0, None)[hw])),
        overheat28_Kh=float(DT * np.sum(np.clip(Tin - 28.0, 0, None))),
        Tin_max=float(Tin.max()),
        unserved_kwh=float(DT * (log['shed'].sum())),
        ev_short_kwh=float(log['ev_short'].sum()),
        pv_curt_kwh=float(DT * log['curt'].sum()),
        pv_kwh=float(DT * R.ppv[:NSIM].sum()),
        solve_ms=1000 * float(log['solve_time']),
        solve_max_ms=1000 * float(log.get('solve_max', 0.0)),
    )
    out['total_cost'] = out['energy_cost'] + out['dr_surcharge'] + out['deg_cost']
    out['pv_self'] = 1 - (DT * exp_.sum() + out['pv_curt_kwh']) / out['pv_kwh']
    # outage-window metrics
    og = R.grid[:NSIM] == 0
    if og.any():
        out['outage_Tmax'] = float(Tin[og].max())
        out['outage_disc_Kh'] = float(DT * np.sum(np.clip(Tin - Tup, 0, None)[og]))
        out['outage_cool_served'] = float(np.sum(log['Qc'][og]) * DT)
    return out
