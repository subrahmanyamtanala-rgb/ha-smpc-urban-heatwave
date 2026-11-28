"""Figures and LaTeX tables from results/metrics.jsonl and results/traj_*.npz."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hwsmpc import (DT, SPD, NSIM, HW_DAYS, comfort_upper, cop, q_max, P)

from figstyle import FIGW, COL as COLS, OI, apply as _apply_style, h as _h, panel
_apply_style()
FIG = 'paper/figures/'
COL = COLS
ORDER = ['RBC', 'DMPC-rural', 'DMPC', 'SMPC-rural', 'SMPC-noV2B', 'SMPC-noCVaR', 'HA-SMPC', 'PF-MPC']

rows = [json.loads(l) for l in open('results/metrics.jsonl')]
rows += [r for r in (json.loads(l) for l in open('results/metrics_rev.jsonl')) if r.get('group') in ('main', 'uhiworld')]


def sel(case, ctrl, key):
    return np.array([r[key] for r in rows if r['case'] == case and r['ctrl'] == ctrl and key in r])


def tday(n, k0=0):
    return (np.arange(k0, k0 + n) * DT) / 24.0 + 1.0     # day number, starting at day 1


def shade_hw(ax):
    for d in HW_DAYS:
        ax.axvspan(d + 1, d + 2, color=OI['orange'], alpha=0.12, lw=0)


# ---------------------------------------------------------------- Fig 2: boundary-condition chain
z = np.load('results/traj_A_HA-SMPC.npz')
t = tday(NSIM)
fig, ax = plt.subplots(3, 1, figsize=(FIGW, _h(5.2)), sharex=True)
shade_hw(ax[0]); shade_hw(ax[1]); shade_hw(ax[2])
ax[0].plot(t, z['T_r'], color=OI['blue'], label=r'Regional (rural) air, $T_r$')
ax[0].plot(t, z['T_u'], color=OI['vermillion'], label=r'Urban canopy air, $T_u$')
ax[0].plot(t, z['T_c'], color=OI['black'], ls='--', label=r'Condenser inlet, $T_c$')
ax[0].set_ylabel('Temperature (°C)')
ax[0].legend(ncol=3, loc='upper left')
ax[0].set_ylim(26, 48)
ax[1].plot(t, z['G'], color=OI['orange'], label='Global horizontal irradiance')
ax1b = ax[1].twinx(); ax1b.grid(False)
ax1b.plot(t, z['ppv'], color=OI['blue'], ls='--', label='PV output')
ax[1].set_ylabel(r'$G$ (W m$^{-2}$)'); ax1b.set_ylabel('PV power (kW)')
h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax1b.get_legend_handles_labels()
ax[1].legend(h1 + h2, l1 + l2, loc='upper left', ncol=2)
ax[1].set_ylim(0, 1250); ax1b.set_ylim(0, 6.2)
ax[2].plot(t, cop(z['T_c']), color=OI['green'], label='COP at urban condenser inlet')
ax[2].plot(t, cop(z['T_r']), color=OI['green'], ls=':', label='COP at regional air temperature')
ax2b = ax[2].twinx(); ax2b.grid(False)
ax2b.plot(t, q_max(z['T_c']), color=OI['purple'], ls='--', label=r'Cooling capacity $\bar Q_c$')
ax[2].set_ylabel('COP (-)'); ax2b.set_ylabel(r'$\bar Q_c$ (kW$_{\rm th}$)')
h1, l1 = ax[2].get_legend_handles_labels(); h2, l2 = ax2b.get_legend_handles_labels()
ax[2].legend(h1 + h2, l1 + l2, loc='lower left', ncol=3)
ax[2].set_ylim(2.0, 4.6); ax2b.set_ylim(8.0, 11.5)
ax[2].set_xlabel('Day'); ax[2].set_xlim(1, 8)
for a, lab in zip(ax, 'abc'):
    a.text(0.995, 0.93, f'({lab})', transform=a.transAxes, ha='right', va='top', fontweight='bold')
fig.tight_layout(); fig.savefig(FIG + 'fig_boundary.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: outage-case trajectories
k0, k1 = 3 * SPD, 5 * SPD + 12
tt = tday(k1 - k0, k0)
tr = {c: np.load(f'results/traj_B_{c}.npz') for c in ('RBC', 'DMPC', 'HA-SMPC', 'SMPC-noV2B')}
grid = tr['HA-SMPC']['grid'][k0:k1]
fig, ax = plt.subplots(3, 1, figsize=(FIGW, _h(6.0)), sharex=True)


def shade_out(a):
    on = False
    for i, g in enumerate(grid):
        if g == 0 and not on:
            st, on = tt[i], True
        if g == 1 and on:
            a.axvspan(st, tt[i], color='k', alpha=0.12, lw=0); on = False


for a in ax:
    shade_out(a)
for c in ('RBC', 'DMPC', 'SMPC-noV2B', 'HA-SMPC'):
    ax[0].plot(tt, tr[c]['Tin'][k0:k1], color=COL[c], label=c, lw=1.3 if c == 'HA-SMPC' else 1.0)
ax[0].step(tt, comfort_upper(NSIM)[k0:k1], where='post', color='k', ls=':', lw=0.9, label='Upper comfort limit')
ax[0].set_ylabel(r'$T_{in}$ (°C)'); ax[0].legend(ncol=3, loc='upper left')
ax[0].set_ylim(20, 34)
h = tr['HA-SMPC']
ax[1].plot(tt, h['Pg'][k0:k1], color='k', label='Grid (+import)')
ax[1].plot(tt, h['ppv'][k0:k1] - h['curt'][k0:k1], color=OI['orange'], label='PV used')
ax[1].plot(tt, h['Pac'][k0:k1], color=OI['blue'], ls='--', label='AC electric')
ax[1].plot(tt, -h['Pb'][k0:k1], color=OI['green'], label='Battery (+discharge)')
ax[1].plot(tt, -h['Pev'][k0:k1], color=OI['purple'], ls='-.', label='EV (+V2B)')
ax[1].axhline(P['dr_thr'], color='gray', ls='--', lw=0.7)
ax[1].set_ylabel('Power (kW)'); ax[1].legend(ncol=3, loc='upper left')
ax[1].set_ylim(-7.5, 13.5)
for c, ls in (('HA-SMPC', '-'), ('DMPC', '--')):
    ax[2].plot(tt, tr[c]['Eb'][k0:k1], color=OI['green'], ls=ls, label=f'Battery, {c}')
    ee = np.where(tr[c]['home'][k0:k1] > 0, tr[c]['Ee'][k0:k1], np.nan)
    ax[2].plot(tt, ee, color=OI['purple'], ls=ls, label=f'EV (parked), {c}')
ax[2].set_ylabel('Stored energy (kWh)'); ax[2].legend(ncol=2, loc='upper left')
ax[2].set_ylim(0, 40); ax[2].set_xlabel('Day'); ax[2].set_xlim(tt[0], tt[-1])
for a, lab in zip(ax, 'abc'):
    a.text(0.995, 0.93, f'({lab})', transform=a.transAxes, ha='right', va='top', fontweight='bold')
fig.tight_layout(); fig.savefig(FIG + 'fig_traj_outage.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: Monte-Carlo cost / comfort
fig, ax = plt.subplots(1, 2, figsize=(FIGW, _h(2.9)))
xs = np.arange(len(ORDER))
w = 0.38
for j, (case, hatch) in enumerate((('A', ''), ('B', '///'))):
    for i, c in enumerate(ORDER):
        for a, key in ((ax[0], 'total_cost'), (ax[1], 'discomfort_Kh')):
            v = sel(case, c, key)
            lo, hi = np.percentile(v, [10, 90])
            a.bar(i + (j - 0.5) * w, v.mean(), w, yerr=[[max(0, v.mean() - lo)], [max(0, hi - v.mean())]], color=COL[c], hatch=hatch,
                  edgecolor='k', lw=0.4, error_kw=dict(lw=0.6, capsize=1.5))
for a, yl in zip(ax, ('Weekly operating cost (INR)', 'Temperature-limit violation (K h)')):
    a.set_xticks(xs); a.set_xticklabels(ORDER, rotation=35, ha='right'); a.set_ylabel(yl)
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(facecolor='w', edgecolor='k', label='Case A: heatwave'),
                      Patch(facecolor='w', edgecolor='k', hatch='///', label='Case B: heatwave + outages')],
             loc='upper right')
ax[0].set_ylim(1000, 2400)
for a, lab in zip(ax, 'ab'):
    a.text(0.02, 0.95, f'({lab})', transform=a.transAxes, ha='left', va='top', fontweight='bold')
fig.tight_layout(); fig.savefig(FIG + 'fig_mc.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: outage resilience
fig, ax = plt.subplots(1, 3, figsize=(FIGW, _h(2.6)))
O = ['RBC', 'DMPC', 'SMPC-noV2B', 'HA-SMPC', 'PF-MPC']
for a, key, yl in ((ax[0], 'outage_Tmax', r'Max. $T_{in}$ in outages (°C)'),
                   (ax[1], 'outage_disc_Kh', 'Violation in outages (K h)'),
                   (ax[2], 'unserved_kwh', 'Unserved plug load (kWh)')):
    data = [sel('B', c, key) for c in O]
    bp = a.boxplot(data, widths=0.55, patch_artist=True, medianprops=dict(color='k', lw=0.8),
                   flierprops=dict(markersize=2.5))
    for patch, c in zip(bp['boxes'], O):
        patch.set_facecolor(COL[c]); patch.set_alpha(0.75); patch.set_linewidth(0.5)
    a.set_xticks(range(1, len(O) + 1)); a.set_xticklabels(O, rotation=35, ha='right'); a.set_ylabel(yl)
for a, lab in zip(ax, 'abc'):
    a.text(0.97, 0.95, f'({lab})', transform=a.transAxes, ha='right', va='top', fontweight='bold')
fig.tight_layout(); fig.savefig(FIG + 'fig_outage.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Fig 6: urban microclimate penalty
fig, ax = plt.subplots(1, 2, figsize=(FIGW, _h(2.6)))
du = np.load('results/traj_A_HA-SMPC.npz'); dr_ = np.load('results/traj_A_HA-SMPC-ruralworld.npz')
days = np.arange(1, 8)
ac_u = [DT * du['Pac'][d * SPD:(d + 1) * SPD].sum() for d in range(7)]
ac_r = [DT * dr_['Pac'][d * SPD:(d + 1) * SPD].sum() for d in range(7)]
ax[0].bar(days - 0.2, ac_r, 0.4, color=OI['skyblue'], edgecolor='k', lw=0.4, label='Without UHI / microclimate')
ax[0].bar(days + 0.2, ac_u, 0.4, color=OI['vermillion'], edgecolor='k', lw=0.4, hatch='///', label='Urban microclimate')
ax[0].set_xlabel('Day'); ax[0].set_ylabel('AC electricity (kWh day$^{-1}$)'); ax[0].legend(loc='upper left')
ax[0].set_ylim(0, max(ac_u) * 1.3)
pairs = (('RBC', 'RBC-ruralworld'), ('HA-SMPC', 'HA-SMPC-ruralworld'))
labels = ['AC energy', 'Peak import\n(DR window)', 'Operating\ncost']
keys = ['ac_kwh', 'peak_dr', 'total_cost']
for i, (u, r) in enumerate(pairs):
    inc = [100 * (sel('A', u, k).mean() / sel('A', r, k).mean() - 1) for k in keys]
    ax[1].bar(np.arange(3) + (i - 0.5) * 0.38, inc, 0.38, color=COL[u], edgecolor='k', lw=0.4, label=u)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(labels)
ax[1].set_ylabel('Increase due to urban\nmicroclimate (%)'); ax[1].legend(frameon=False)
for a, lab in zip(ax, 'ab'):
    a.text(0.97, 0.95, f'({lab})', transform=a.transAxes, ha='right', va='top', fontweight='bold')
fig.tight_layout(); fig.savefig(FIG + 'fig_uhi.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Fig 7: scenario-count sensitivity
Ss = [1, 4, 8, 16]
names = ['DMPC', 'HA-SMPC-S4', 'HA-SMPC', 'HA-SMPC-S16']
TIM = [r for r in (json.loads(l) for l in open('results/metrics_rev.jsonl')) if r.get('group') == 'timing']
sub = lambda c, k: np.array([r[k] for r in TIM if r['case'] == 'B' and r['ctrl'] == c])
fig, ax = plt.subplots(1, 3, figsize=(FIGW, _h(2.3)))
for a, key, yl in ((ax[0], 'total_cost', 'Operating cost (INR)'),
                   (ax[1], 'discomfort_Kh', 'Temperature-limit violation (K h)'),
                   (ax[2], 'solve_ms', 'Mean solve time (ms)')):
    m = [sub(n, key).mean() for n in names]; s = [sub(n, key).std(ddof=1) for n in names]
    a.errorbar(Ss, m, yerr=s, marker='o', ms=4, color=COL['HA-SMPC'], capsize=2.5, lw=1.2)
    a.set_xscale('log', base=2); a.set_xticks(Ss); a.set_xticklabels(Ss); a.set_xlabel('Number of scenarios $S$')
    a.set_ylabel(yl)
for a, lab in zip(ax, 'abc'):
    panel(a, lab, x=0.0, y=1.02, ha='left', va='bottom')
fig.tight_layout(); fig.savefig(FIG + 'fig_sens.pdf'); plt.close(fig)


# ---------------------------------------------------------------- tables
def fmt(v, d=1):
    return f'{v.mean():.{d}f} $\\pm$ {v.std(ddof=1):.{d}f}'


def table(case, fname, extra=False):
    cols = [('total_cost', 0), ('energy_cost', 0), ('dr_surcharge', 0), ('import_kwh', 1),
            ('peak_dr', 2), ('discomfort_Kh', 2), ('ev_short_kwh', 2)]
    if extra:
        cols = [('total_cost', 0), ('discomfort_Kh', 2), ('outage_Tmax', 2), ('outage_disc_Kh', 2),
                ('unserved_kwh', 2), ('outage_cool_served', 1)]
    with open(fname, 'w') as f:
        for c in ORDER:
            vals = [fmt(sel(case, c, k), d) for k, d in cols]
            f.write(f'{c} & ' + ' & '.join(vals) + ' \\\\\n')


table('A', 'paper/tab_caseA.tex')
table('B', 'paper/tab_caseB.tex', extra=True)

# summary numbers for the text
S = {}
for case in ('A', 'B'):
    for c in ORDER + ['RBC-ruralworld', 'HA-SMPC-ruralworld', 'HA-SMPC-S4', 'HA-SMPC-S16']:
        for k in ('total_cost', 'energy_cost', 'dr_surcharge', 'deg_cost', 'discomfort_Kh', 'discomfort_hw_Kh',
                  'peak_dr', 'import_kwh', 'ac_kwh', 'ev_short_kwh', 'unserved_kwh', 'outage_Tmax',
                  'outage_disc_Kh', 'overheat28_Kh', 'Tin_max', 'solve_ms', 'pv_self', 'outage_cool_served'):
            v = sel(case, c, k)
            if len(v):
                S[f'{case}|{c}|{k}'] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)]
json.dump(S, open('results/summary.json', 'w'), indent=1)
print('done')
