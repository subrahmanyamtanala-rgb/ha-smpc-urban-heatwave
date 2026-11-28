"""Independent check of the building models against EnergyPlus 24.1.

An EnergyPlus model of the residence described in Section 2.3 is built from its physical description
(geometry, layered constructions, glazing, infiltration, internal mass, gains), not from the 2R2C parameters.
It is driven by the same synthetic heatwave week (realisation 1) and the same internal gains, and the
cooling heat flow is prescribed from the closed-loop HA-SMPC trajectory.  The indoor air temperature of
EnergyPlus is then compared with the 2R2C prediction model (nominal and identified) and with the 12-state
reference model used as alternative plant.

Tests (days 2-7 scored):
  E1  free-floating week (no cooling)
  E2  replay of the HA-SMPC cooling trajectory, Case A
  E3  as E2 with cooling removed on the day-5 evening (18:30-23:00)

Usage: python eplus_validate.py      (EnergyPlus expected in ../eplus/EP)
Writes results/eplus_validation.json, paper/tab_eplus.tex and paper/figures/fig_eplus.pdf.
"""
import json, os, subprocess, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hwsmpc import P, DT, SPD, NSIM, thermal_matrices, boundary_conditions
import refmodel

EP = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'eplus', 'EP', 'energyplus'))
WORK = os.path.abspath('eplus_runs')
LAT, LON, TZ, ELEV = 17.69, 83.22, 5.5, 10.0          # Visakhapatnam
START_DOY = 140                                         # 20 May = simulated day 1
from figstyle import FIGW, COL as COLS, OI, apply as _apply_style, h as _h, panel
_apply_style()

tr = np.load('results/traj_A_HA-SMPC.npz')
Tu, G, base, Qc = tr['T_u'], tr['G'], tr['base'] - tr['shed'], tr['Qc']
gains_int = P['q_occ'] + P['f_int'] * base             # kW, non-solar internal gains


# ---------------------------------------------------------------------------------------------- weather file
def solar_cos_zenith(doy, hour_mid_lst):
    B = 2 * np.pi * (doy - 81) / 364
    eot = 9.87 * np.sin(2 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)          # minutes
    solar_time = hour_mid_lst + (4 * (LON - 15 * TZ) + eot) / 60
    ha = np.radians(15 * (solar_time - 12))
    dec = np.radians(23.45 * np.sin(2 * np.pi * (284 + doy) / 365))
    lat = np.radians(LAT)
    return np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)


def erbs(ghi, cz, doy):
    I0 = 1367 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365))
    if ghi <= 0 or cz <= 0.02:
        return 0.0, max(ghi, 0.0), I0
    kt = min(ghi / (I0 * cz), 1.0)
    fd = (1 - 0.09 * kt) if kt <= 0.22 else (0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4
                                             if kt <= 0.8 else 0.165)
    dhi = fd * ghi
    dni = (ghi - dhi) / cz
    return dni, dhi, I0


def write_epw(path, Tu=Tu, G=G):
    nd = NSIM // SPD
    # hourly series for the 7 simulated days; hour h covers (h-1, h]
    hrs = []
    for d in range(nd):
        for h in range(1, 25):
            k_end = d * SPD + 2 * h                        # index of time h:00
            T = Tu[min(k_end, NSIM - 1)]
            g = G[d * SPD + 2 * (h - 1): d * SPD + 2 * h].mean()
            hrs.append((T, g))
    lines = ['LOCATION,Visakhapatnam (synthetic urban heatwave),AP,IND,Synthetic,000000,%.2f,%.2f,%.1f,%.1f' % (LAT, LON, TZ, ELEV),
             'DESIGN CONDITIONS,0', 'TYPICAL/EXTREME PERIODS,0', 'GROUND TEMPERATURES,0',
             'HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0',
             'COMMENTS 1,Synthetic urban canopy temperature and irradiance from hwsmpc.py realisation 1 (days 1-7 = 20-26 May)',
             'COMMENTS 2,Other days repeat the nearest simulated day', 'DATA PERIODS,1,1,Data,Sunday, 1/ 1,12/31']
    import datetime
    for doy in range(1, 366):
        dt = datetime.date(2026, 1, 1) + datetime.timedelta(days=doy - 1)
        d = min(max(doy - START_DOY, 0), nd - 1)
        for h in range(1, 25):
            T, g = hrs[d * 24 + h - 1]
            cz = solar_cos_zenith(doy, h - 0.5)
            dni, dhi, I0 = erbs(g, cz, doy)
            rh = 55.0
            a, b = 17.27, 237.7
            al = a * T / (b + T) + np.log(rh / 100)
            dp = b * al / (a - al)
            f = [2026, dt.month, dt.day, h, 60, '?9?9?9?9E0?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9*9*9?9?9?9',
                 f'{T:.1f}', f'{dp:.1f}', f'{rh:.0f}', '100800', f'{I0 * max(cz, 0):.0f}', f'{I0:.0f}', '9999',
                 f'{g:.0f}', f'{dni:.0f}', f'{dhi:.0f}', '999999', '999999', '999999', '9999', '180', '2.0',
                 '3', '3', '9999', '99999', '9', '999999999', '999', '0.999', '0', '88', '0.2', '0', '0']
            lines.append(','.join(map(str, f)))
    open(path, 'w').write('\r\n'.join(lines) + '\r\n')


# ---------------------------------------------------------------------------------------------- model
L, W, H = 10.0, 7.5, 6.0          # footprint 75 m2, two storeys treated as one zone (Section 2.3)


def model(shgc, cool_csv, gain_csv):
    def mat(nm, t, k, rho, c, sa=0.65):
        return {nm: dict(roughness='MediumRough', thickness=t, conductivity=k, density=rho, specific_heat=c,
                         thermal_absorptance=0.9, solar_absorptance=sa, visible_absorptance=sa)}
    M = {}
    for x in (mat('Plaster', 0.015, 0.72, 1860, 840), mat('EPS', 0.050, 0.035, 20, 1450),
              mat('Brick', 0.200, 0.80, 1800, 840), mat('PlasterIn', 0.015, 0.72, 1860, 840, 0.5),
              mat('Wood', 0.013, 0.15, 600, 1600, 0.5), mat('Tile', 0.010, 1.3, 2300, 840, 0.5)):
        M.update(x)
    m = {
        'Version': {'Version 1': {'version_identifier': '24.1'}},
        'SimulationControl': {'SimulationControl 1': dict(do_zone_sizing_calculation='No', do_system_sizing_calculation='No',
                                                          do_plant_sizing_calculation='No', run_simulation_for_sizing_periods='No',
                                                          run_simulation_for_weather_file_run_periods='Yes')},
        'Building': {'Residence': dict(north_axis=0, terrain='City', loads_convergence_tolerance_value=0.04,
                                       temperature_convergence_tolerance_value=0.2, solar_distribution='FullInteriorAndExterior',
                                       maximum_number_of_warmup_days=50, minimum_number_of_warmup_days=10)},
        'Timestep': {'Timestep 1': {'number_of_timesteps_per_hour': 2}},
        'Site:Location': {'Visakhapatnam': dict(latitude=LAT, longitude=LON, time_zone=TZ, elevation=ELEV)},
        'RunPeriod': {'Heatwave': dict(begin_month=5, begin_day_of_month=20, end_month=5, end_day_of_month=26,
                                       day_of_week_for_start_day='Wednesday', use_weather_file_holidays_and_special_days='No',
                                       use_weather_file_daylight_saving_period='No', apply_weekend_holiday_rule='No',
                                       use_weather_file_rain_indicators='No', use_weather_file_snow_indicators='No')},
        'GlobalGeometryRules': {'GlobalGeometryRules 1': dict(starting_vertex_position='UpperLeftCorner',
                                                              vertex_entry_direction='Counterclockwise', coordinate_system='Relative')},
        'Material': M,
        'WindowMaterial:SimpleGlazingSystem': {'Glazing': dict(u_factor=5.5, solar_heat_gain_coefficient=shgc)},
        'Construction': {
            'ExtWall': dict(outside_layer='Plaster', layer_2='EPS', layer_3='Brick', layer_4='PlasterIn'),
            'Roof': dict(outside_layer='Plaster', layer_2='EPS', layer_3='Brick', layer_4='PlasterIn'),
            'Floor': dict(outside_layer='Tile'),
            'Furniture': dict(outside_layer='Wood'),
            'Window': dict(outside_layer='Glazing')},
        'Zone': {'House': dict(volume=390.0, ceiling_height=H, floor_area=L * W)},
        'Schedule:Constant': {'AlwaysOn': dict(hourly_value=1.0)},
        'Schedule:File': {
            'CoolSch': dict(file_name=cool_csv, column_number=1, rows_to_skip_at_top=0, number_of_hours_of_data=8760,
                            column_separator='Comma', interpolate_to_timestep='No', minutes_per_item=30),
            'GainSch': dict(file_name=gain_csv, column_number=1, rows_to_skip_at_top=0, number_of_hours_of_data=8760,
                            column_separator='Comma', interpolate_to_timestep='No', minutes_per_item=30)},
        'ZoneInfiltration:DesignFlowRate': {'Infil': dict(zone_or_zonelist_or_space_or_spacelist_name='House', schedule_name='AlwaysOn',
                                                          design_flow_rate_calculation_method='AirChanges/Hour', air_changes_per_hour=0.25,
                                                          constant_term_coefficient=1, temperature_term_coefficient=0,
                                                          velocity_term_coefficient=0, velocity_squared_term_coefficient=0)},
        'OtherEquipment': {
            'Gains': dict(fuel_type='None', zone_or_zonelist_or_space_or_spacelist_name='House', schedule_name='GainSch',
                          design_level_calculation_method='EquipmentLevel', design_level=1000.0, fraction_latent=0,
                          fraction_radiant=0.7, fraction_lost=0),
            'Cooling': dict(fuel_type='None', zone_or_zonelist_or_space_or_spacelist_name='House', schedule_name='CoolSch',
                            design_level_calculation_method='EquipmentLevel', design_level=-1000.0, fraction_latent=0,
                            fraction_radiant=0, fraction_lost=0)},
        'InternalMass': {'Furniture': dict(construction_name='Furniture', zone_or_zonelist_name='House', surface_area=200.0)},
        'Output:Variable': {
            'o1': dict(key_value='House', variable_name='Zone Mean Air Temperature', reporting_frequency='Timestep'),
            'o2': dict(key_value='House', variable_name='Zone Windows Total Transmitted Solar Radiation Rate', reporting_frequency='Timestep'),
            'o4': dict(key_value='House', variable_name='Zone Operative Temperature', reporting_frequency='Timestep'),
            'o3': dict(key_value='*', variable_name='Surface Outside Face Incident Solar Radiation Rate per Area', reporting_frequency='Hourly')},
    }
    # geometry: counter-clockwise from outside, upper-left first
    v = lambda pts: [dict(vertex_x_coordinate=x, vertex_y_coordinate=y, vertex_z_coordinate=z) for x, y, z in pts]
    S = {}
    S['South'] = ('Wall', v([(0, 0, H), (0, 0, 0), (L, 0, 0), (L, 0, H)]))
    S['East'] = ('Wall', v([(L, 0, H), (L, 0, 0), (L, W, 0), (L, W, H)]))
    S['North'] = ('Wall', v([(L, W, H), (L, W, 0), (0, W, 0), (0, W, H)]))
    S['West'] = ('Wall', v([(0, W, H), (0, W, 0), (0, 0, 0), (0, 0, H)]))
    S['Roof'] = ('Roof', v([(0, W, H), (0, 0, H), (L, 0, H), (L, W, H)]))
    S['Floor'] = ('Floor', v([(0, 0, 0), (0, W, 0), (L, W, 0), (L, 0, 0)]))
    m['BuildingSurface:Detailed'] = {}
    for nm, (typ, verts) in S.items():
        ext = nm != 'Floor'
        m['BuildingSurface:Detailed'][nm] = dict(
            surface_type=typ, construction_name={'Wall': 'ExtWall', 'Roof': 'Roof', 'Floor': 'Floor'}[typ], zone_name='House',
            outside_boundary_condition='Outdoors' if ext else 'Adiabatic', sun_exposure='SunExposed' if ext else 'NoSun',
            wind_exposure='WindExposed' if ext else 'NoWind', vertices=verts)
    # 3 m2 of glazing per facade (2 x 1.5 m), centred at 1.5-3.0 m height
    m['FenestrationSurface:Detailed'] = {}
    for nm, (typ, verts) in S.items():
        if typ != 'Wall':
            continue
        p = np.array([[q['vertex_x_coordinate'], q['vertex_y_coordinate'], q['vertex_z_coordinate']] for q in verts])
        a, b = p[0], p[3]                                   # top-left, top-right of the facade
        u = (b - a) / np.linalg.norm(b - a)
        c = (a + b) / 2
        mid = c[:2]
        pts = []
        for du, z in ((-1.0, 3.0), (-1.0, 1.5), (1.0, 1.5), (1.0, 3.0)):
            pts.append((*(mid + du * u[:2]), z))
        m['FenestrationSurface:Detailed'][nm + 'Win'] = dict(
            surface_type='Window', construction_name='Window', building_surface_name=nm, number_of_vertices=4,
            **{f'vertex_{i + 1}_{ax}_coordinate': val for i, pt in enumerate(pts) for ax, val in zip('xyz', pt)})
    return m


def year_csv(series30, path):
    """Write a 30-min Schedule:File for a full year; the 7 simulated days start at START_DOY."""
    vals = np.zeros(17520)
    i0 = (START_DOY - 1) * 48
    vals[i0:i0 + len(series30)] = series30
    vals[:i0] = series30[:48].mean() if path.endswith('gain.csv') else 0.0
    np.savetxt(path, vals, fmt='%.5f')


def run_eplus(tag, shgc, cool):
    d = os.path.join(WORK, tag)
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    year_csv(cool, os.path.join(d, 'cool.csv'))
    year_csv(gains_int, os.path.join(d, 'gain.csv'))
    json.dump(model(shgc, os.path.join(d, 'cool.csv'), os.path.join(d, 'gain.csv')), open(os.path.join(d, 'in.epJSON'), 'w'), indent=1)
    r = subprocess.run([EP, '-w', os.path.join(WORK, 'synthetic.epw'), '-d', d, '-r', os.path.join(d, 'in.epJSON')],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], open(os.path.join(d, 'eplusout.err')).read()[-4000:])
        raise RuntimeError(tag)
    import csv
    rows = list(csv.reader(open(os.path.join(d, 'eplusout.csv'))))
    hdr = rows[0]
    ci = [i for i, h in enumerate(hdr) if 'Zone Mean Air Temperature' in h][0]
    co = [i for i, h in enumerate(hdr) if 'Zone Operative Temperature' in h][0]
    cs = [i for i, h in enumerate(hdr) if 'Transmitted Solar' in h][0]
    data = [r_ for r_ in rows[1:] if r_[ci].strip()]
    T = np.array([float(r_[ci]) for r_ in data])
    Top = np.array([float(r_[co]) for r_ in data])
    Qs = np.array([float(r_[cs]) for r_ in data]) / 1000.0
    err = open(os.path.join(d, 'eplusout.err')).read()
    nsev = err.count('** Severe  **')
    nwarm = err.count('Warmup')
    assert len(T) == NSIM, (len(T), NSIM)
    return dict(air=T, op=Top), Qs, nsev


# ---------------------------------------------------------------------------------------------- reduced models
def run_lin(Ad, Bd, Ed, x0, Q, Tsa, qg, warm=2):
    x = np.array(x0, float); out = np.zeros(len(Q))
    for _ in range(warm + 1):
        for k in range(len(Q)):
            x = Ad @ x + Bd[:, 0] * Q[k] + Ed @ np.array([Tu[k], Tsa[k], qg[k]])
            out[k] = x[0]
    return out


def err(a, b):
    d = (a - b)[SPD:]
    return dict(rmse=float(np.sqrt(np.mean(d ** 2))), mae=float(np.mean(np.abs(d))), maxabs=float(np.max(np.abs(d))),
                bias=float(np.mean(d)))


if __name__ == '__main__':
    os.makedirs(WORK, exist_ok=True)
    write_epw(os.path.join(WORK, 'synthetic.epw'))
    Tsa = boundary_conditions(tr['T_r'], G, Tu - tr['T_r'])[2]
    qg = P['g_sol'] * G + gains_int
    k0, k1 = 4 * SPD + 37, 4 * SPD + 46
    Q3 = Qc.copy(); Q3[k0:k1] = 0.0
    zero = np.zeros(NSIM)

    # window SHGC: one calibration run so that EnergyPlus transmits the same weekly window solar as the 2R2C assumes
    target = (P['g_sol'] * G).sum()
    s_lo, s_hi = 0.1, 0.9
    for it in range(12):                       # bisection on the effective SHGC
        shgc = 0.5 * (s_lo + s_hi)
        _, Qs, _ = run_eplus('cal', shgc, zero)
        if Qs.sum() < target:
            s_lo = shgc
        else:
            s_hi = shgc
    print('effective SHGC', shgc, 'solar ratio', Qs.sum() / target)

    E = {}
    for tag, Q in (('E1', zero), ('E2', Qc), ('E3', Q3)):
        E[tag], Qs, nsev = run_eplus(tag, shgc, Q)
        print(tag, 'severe errors', nsev, 'window solar ratio', Qs.sum() / target)

    par_id = json.load(open('results/building_validation.json'))['par_id']
    models = {'2R2C nominal': (thermal_matrices(P), [25.0, 29.0]),
              '2R2C identified from 12-state': (thermal_matrices({**P, **par_id}), [25.0, 29.0])}
    if os.path.exists('results/eplus_identification.json'):
        pe = json.load(open('results/eplus_identification.json'))['par_id']
        models['2R2C identified from EnergyPlus'] = (thermal_matrices({**P, **pe}), [25.0, 29.0])
    models['12-state reference'] = (refmodel.discrete(DT), refmodel.initial_state(25.0, 30.0))
    out = dict(shgc=shgc, tests={})
    sims = {}
    for nm, (ABE, x0) in models.items():
        s1 = run_lin(*ABE, x0, zero, Tsa, qg); s2 = run_lin(*ABE, x0, Qc, Tsa, qg); s3 = run_lin(*ABE, x0, Q3, Tsa, qg)
        sims[nm] = (s1, s2, s3)
        out['tests'][nm] = dict(E1=err(s1, E['E1']['op']), E2=err(s2, E['E2']['op']),
                                E1air=err(s1, E['E1']['air']), E2air=err(s2, E['E2']['air']),
                                E3=dict(rate1h=float(s3[k0 + 1] - s3[k0 - 1]), rise=float(s3[k1 - 1] - s3[k0 - 1]),
                                        peak=float(s3[k0:k1].max())))
    for kind in ('op', 'air'):
        e3 = E['E3'][kind]
        out['tests']['EnergyPlus ' + kind] = dict(E3=dict(rate1h=float(e3[k0 + 1] - e3[k0 - 1]),
                                                          rise=float(e3[k1 - 1] - e3[k0 - 1]), peak=float(e3[k0:k1].max())))
    json.dump(out, open('results/eplus_validation.json', 'w'), indent=1)

    rows = []
    for nm in models:
        t = out['tests'][nm]
        rows.append(f"{nm} & {t['E1']['rmse']:.2f} / {t['E1']['mae']:.2f} & {t['E1']['bias']:+.2f} & "
                    f"{t['E2']['rmse']:.2f} / {t['E2']['mae']:.2f} & {t['E2']['maxabs']:.2f} & "
                    f"{t['E3']['rate1h']:.2f} & {t['E3']['rise']:.2f} \\\\")
    t = out['tests']['EnergyPlus op']['E3']
    rows.append(f"EnergyPlus 24.1 (operative) & -- & -- & -- & -- & {t['rate1h']:.2f} & {t['rise']:.2f} \\\\")
    t = out['tests']['EnergyPlus air']['E3']
    rows.append(f"EnergyPlus 24.1 (air) & -- & -- & -- & -- & {t['rate1h']:.2f} & {t['rise']:.2f} \\\\")
    open('paper/tab_eplus.tex', 'w').write('\n'.join(rows) + '\n')

    tt = (np.arange(NSIM) * DT) / 24 + 1
    fig, ax = plt.subplots(1, 2, figsize=(FIGW, _h(3.3)))
    sty = {'2R2C nominal': dict(color=OI['vermillion'], lw=1.1), '2R2C identified from 12-state': dict(color=OI['blue'], ls='--', lw=1.1),
           '2R2C identified from EnergyPlus': dict(color=OI['orange'], ls='-.', lw=1.2),
           '12-state reference': dict(color=OI['green'], ls=':', lw=1.4)}
    ax[0].plot(tt, E['E1']['op'], 'k', lw=1.4, label='EnergyPlus, operative')
    for nm in models:
        ax[0].plot(tt, sims[nm][0], label=nm, **sty[nm])
    ax[0].set_xlabel('Day'); ax[0].set_ylabel('Indoor temperature (°C)'); ax[0].set_title('E1: free-floating')
    sl = slice(4 * SPD + 20, 5 * SPD + 10)
    ax[1].axvspan(tt[k0], tt[k1], color='k', alpha=0.12, lw=0)
    ax[1].plot(tt[sl], E['E3']['op'][sl], 'k', lw=1.4)
    for nm in models:
        ax[1].plot(tt[sl], sims[nm][2][sl], **sty[nm])
    ax[1].plot(tt[sl], E['E3']['air'][sl], color=OI['grey'], lw=1.0, ls=(0, (1, 1.5)), label='EnergyPlus, air')
    ax[1].set_xlabel('Day'); ax[1].set_ylabel('Indoor temperature (°C)'); ax[1].set_title('E3: cooling replay, evening cooling loss')
    for a, lab in zip(ax, 'ab'):
        panel(a, lab, y=0.06, va='bottom')
    hh, ll = ax[0].get_legend_handles_labels(); h2, l2 = ax[1].get_legend_handles_labels()
    fig.legend(hh + h2, ll + l2, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1)); fig.savefig('paper/figures/fig_eplus.pdf'); plt.close(fig)
    print(json.dumps(out, indent=1))
