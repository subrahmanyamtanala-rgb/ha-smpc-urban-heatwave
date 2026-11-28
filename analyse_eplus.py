"""Tables and figure for the closed-loop EnergyPlus co-simulation (results/metrics_eplus.jsonl).

Writes paper/tab_eplus_cl.tex, paper/tab_eplus_stats.tex, paper/figures/fig_eplus_cl.pdf and
results/eplus_summary.json.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hwsmpc import DT, SPD, NSIM, comfort_upper

from figstyle import FIGW, COL as COLS, OI, apply as _apply_style, h as _h, panel
_apply_style()
RNG = np.random.default_rng(2026)
rows = [json.loads(l) for l in open('results/metrics_eplus.jsonl')]
OUT = {}


def get(case, ctrl, model, key):
    sel = sorted([r for r in rows if r['case'] == case and r['ctrl'] == ctrl and r['model'] == model],
                 key=lambda r: r['seed'])
    return np.array([r['seed'] for r in sel]), np.array([r.get(key, np.nan) for r in sel], float)


def paired(a, b):
    common = np.intersect1d(a[0], b[0])
    return a[1][np.isin(a[0], common)], b[1][np.isin(b[0], common)]


def boot(a, b, rel=True, n=10000):
    idx = RNG.integers(0, len(a), (n, len(a)))
    if rel:
        with np.errstate(invalid='ignore', divide='ignore'):
            s = 100 * (a[idx].mean(1) / b[idx].mean(1) - 1)
        s = s[np.isfinite(s)]
        m = 100 * (a.mean() / b.mean() - 1) if b.mean() > 0 else np.nan
    else:
        s = (a - b)[idx].mean(1); m = (a - b).mean()
    if len(s) == 0:
        return m, np.nan, np.nan, int((a < b).sum()), len(a)
    return m, np.percentile(s, 2.5), np.percentile(s, 97.5), int((a < b).sum()), len(a)


# ---------------------------------------------------------------- table of means
CTRLS = [('RBC', 'nominal'), ('DMPC', 'nominal'), ('DMPC', 'identified'), ('DMPC', 'nominal_bo'), ('DMPC', 'nominal_tlo23'),
         ('SMPC-noV2B', 'nominal'), ('HA-SMPC', 'nominal'), ('HA-SMPC', 'identified'), ('HA-SMPC', 'nominal_bo'),
         ('HA-SMPC', 'nominal_tlo23')]
LAB = {'nominal': '', 'identified': ' (identified model)', 'nominal_bo': ' + 0.5\\,K back-off',
       'nominal_tlo23': ', lower bound 23\\,$^\\circ$C'}
keys = [('total_cost', 0), ('discomfort_Kh', 2), ('air_below20_h', 1), ('air_min', 1), ('ac_kwh', 0)]
keysB = keys + [('outage_Tmax', 2), ('unserved_kwh', 2)]
lines = []
for case in ('A', 'B'):
    if case == 'B':
        lines.append('\\addlinespace')
    for c, m in CTRLS:
        s, v = get(case, c, m, 'total_cost')
        if len(v) == 0:
            continue
        vals = []
        for k, d in (keysB if case == 'B' else keys):
            x = get(case, c, m, k)[1]
            vals.append(f'{np.nanmean(x):.{d}f}')
        if case == 'A':
            vals += ['--', '--']
        lines.append(f'{case} & {c}{LAB[m]} & {len(v)} & ' + ' & '.join(vals) + ' \\\\')
        OUT[f'mean|{case}|{c}|{m}'] = {k: float(np.nanmean(get(case, c, m, k)[1])) for k, _ in keysB}
        OUT[f'mean|{case}|{c}|{m}']['n'] = len(v)
open('paper/tab_eplus_cl.tex', 'w').write('\n'.join(lines) + '\n')

# ---------------------------------------------------------------- paired statistics HA-SMPC vs DMPC
lines = []
spec = [('A', 'total_cost', 'Operating cost', True), ('A', 'discomfort_Kh', 'Temperature-limit violation', True),
        ('B', 'total_cost', 'Operating cost', True), ('B', 'discomfort_Kh', 'Temperature-limit violation', True),
        ('B', 'outage_disc_Kh', 'Violation in outages', True), ('B', 'unserved_kwh', 'Unserved plug load', True),
        ('B', 'outage_Tmax', 'Max.\\ $T_{op}$ in outages', False)]
for model, mlab in (('nominal', 'Nominal 2R2C in both'), ('identified', '2R2C identified from EnergyPlus'),
                    ('nominal_bo', 'Nominal 2R2C, 0.5\\,K back-off in both'),
                    ('nominal_tlo23', 'Nominal 2R2C, lower bound 23\\,$^\\circ$C in both')):
    if len(get('A', 'HA-SMPC', model, 'total_cost')[1]) == 0:
        continue
    first = True
    for case, key, lab, rel in spec:
        a, b = paired(get(case, 'HA-SMPC', model, key), get(case, 'DMPC', model, key))
        if len(a) == 0:
            continue
        mm, lo, hi, w, n = boot(a, b, rel)
        dd = 0 if key == 'total_cost' else 2
        if rel and (not np.isfinite(mm) or not np.isfinite(lo) or b.mean() < (0.5 if key.endswith('_Kh') else 0.005)):
            txt = f'{b.mean():.{dd}f} & {a.mean():.{dd}f} & -- & -- & ' + ('--' if b.mean() < 0.005 and a.mean() < 0.005 else f'{w}/{n}')
        elif rel:
            txt = f'{b.mean():.{dd}f} & {a.mean():.{dd}f} & {mm:+.0f}\\,\\% & [{lo:+.0f}, {hi:+.0f}]\\,\\% & {w}/{n}'
        else:
            txt = f'{b.mean():.{dd}f} & {a.mean():.{dd}f} & {mm:+.2f}\\,K & [{lo:+.2f}, {hi:+.2f}]\\,K & {w}/{n}'
        if first:
            lines.append(f'\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{mlab}}}}} \\\\')
        lines.append(f'{case} & {lab} & {txt} \\\\')
        first = False
        OUT[f'stat|{model}|{case}|{key}'] = [float(mm), float(lo), float(hi), w, n, float(b.mean()), float(a.mean())]
    lines.append('\\addlinespace')
open('paper/tab_eplus_stats.tex', 'w').write('\n'.join(lines[:-1]) + '\n')
json.dump(OUT, open('results/eplus_summary.json', 'w'), indent=1)

# ---------------------------------------------------------------- trajectory figure, Case B realisation 1
try:
    tr = {c: np.load(f'results/traj_eplus_B_{c}_1_nom.npz') for c in ('RBC', 'DMPC', 'HA-SMPC', 'SMPC-noV2B')}
    k0, k1 = 3 * SPD, 5 * SPD + 12
    tt = (np.arange(k0, k1) * DT) / 24 + 1
    grid = tr['HA-SMPC']['grid'][k0:k1]
    col = COLS
    fig, ax = plt.subplots(2, 1, figsize=(FIGW, _h(4.3)), sharex=True)
    for a in ax:
        on = False
        for i, g in enumerate(grid):
            if g == 0 and not on:
                st, on = tt[i], True
            if g == 1 and on:
                a.axvspan(st, tt[i], color='k', alpha=0.12, lw=0); on = False
    for c in ('RBC', 'DMPC', 'SMPC-noV2B', 'HA-SMPC'):
        ax[0].plot(tt, tr[c]['Tin'][k0:k1], color=col[c], lw=1.5 if c == 'HA-SMPC' else 1.1, label=c)
    ax[0].step(tt, comfort_upper(NSIM)[k0:k1], where='post', color='k', ls=':', lw=0.9, label='Upper limit')
    ax[0].set_ylabel(r'Operative temp. (°C)'); ax[0].legend(ncol=5, loc='upper left'); ax[0].set_ylim(19, 33)
    for c in ('DMPC', 'HA-SMPC'):
        ax[1].plot(tt, tr[c]['Tair'][k0:k1], color=col[c], lw=1.0, ls='-' if c == 'HA-SMPC' else '--', label=f'{c}, air')
    ax[1].axhline(20, color='k', ls='--', lw=0.6)
    ax[1].set_ylabel('Air temp. (°C)'); ax[1].set_xlabel('Day'); ax[1].legend(ncol=2, loc='upper left')
    ax[1].set_ylim(14, 33)
    for a, lab in zip(ax, 'ab'):
        a.text(0.995, 0.93, f'({lab})', transform=a.transAxes, ha='right', va='top', fontweight='bold')
    fig.tight_layout(); fig.savefig('paper/figures/fig_eplus_cl.pdf'); plt.close(fig)
except FileNotFoundError as e:
    print('trajectory figure skipped:', e)
print(json.dumps(OUT, indent=0)[:3000])
