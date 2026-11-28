"""Statistics, sensitivity tables and figures for the revised manuscript.

Reads results/metrics.jsonl (seeds 1-10) and results/metrics_rev.jsonl (revision runs) and writes
paper/tab_*.tex, paper/figures/fig_risk.pdf, paper/figures/fig_robust.pdf and results/revision_summary.json.
"""
import json
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from figstyle import FIGW, COL as COLS, OI, apply as _apply_style, h as _h, panel
_apply_style()
RNG = np.random.default_rng(2026)
base = [json.loads(l) for l in open('results/metrics.jsonl')]
rev = [json.loads(l) for l in open('results/metrics_rev.jsonl')]
rev2 = [json.loads(l) for l in open('results/metrics_rev2.jsonl')]
for r in base:
    r.setdefault('group', 'main'); r.setdefault('over', {})
    r['seed'] = int(r['seed'])
    if r['ctrl'].endswith('ruralworld'):
        r['group'] = 'uhiworld'
    if r['ctrl'] in ('HA-SMPC-S4', 'HA-SMPC-S16'):
        r['group'] = 'sens_old'
MAIN = [r for r in base + rev if r['group'] in ('main', 'uhiworld')]
OUT = {}


def get(rows, case, ctrl, key, group=None, over=None):
    sel = [r for r in rows if r['case'] == case and r['ctrl'] == ctrl and (group is None or r['group'] == group)
           and (over is None or r['over'] == over)]
    sel = sorted(sel, key=lambda r: r['seed'])
    return np.array([r['seed'] for r in sel]), np.array([r.get(key, np.nan) for r in sel], float)


def paired(rows_a, rows_b):
    """Align two (seeds, values) pairs on common seeds."""
    (sa, va), (sb, vb) = rows_a, rows_b
    common = np.intersect1d(sa, sb)
    return va[np.isin(sa, common)], vb[np.isin(sb, common)]


def boot_rel(a, b, n=10000):
    """Relative difference mean(a)/mean(b)-1 with paired bootstrap 95 % CI, plus win count (a<b)."""
    idx = RNG.integers(0, len(a), (n, len(a)))
    with np.errstate(invalid='ignore', divide='ignore'):
        rel = a[idx].mean(1) / b[idx].mean(1) - 1
    return 100 * (a.mean() / b.mean() - 1), 100 * np.percentile(rel[np.isfinite(rel)], 2.5) if np.isfinite(rel).mean() > 0.95 else np.nan, 100 * np.percentile(rel[np.isfinite(rel)], 97.5) if np.isfinite(rel).mean() > 0.95 else np.nan, int((a < b).sum()), len(a)


def boot_diff(a, b, n=10000):
    idx = RNG.integers(0, len(a), (n, len(a)))
    d = (a - b)[idx].mean(1)
    return (a - b).mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), int((a < b).sum()), len(a)


# ------------------------------------------------------------------ primary paired statistics (20 seeds)
lines = []
spec = [('A', 'total_cost', 'Operating cost', 'rel'), ('A', 'discomfort_Kh', 'Temperature-limit violation', 'rel'),
        ('A', 'ev_short_kwh', 'EV departure shortfall', 'diff'),
        ('B', 'total_cost', 'Operating cost', 'rel'), ('B', 'discomfort_Kh', 'Temperature-limit violation', 'rel'),
        ('B', 'outage_disc_Kh', 'Violation in outages', 'rel'), ('B', 'unserved_kwh', 'Unserved plug load', 'rel'),
        ('B', 'outage_Tmax', r'Max.\ $T_{in}$ in outages', 'diff')]
for case, key, label, kind in spec:
    a, b = paired(get(MAIN, case, 'HA-SMPC', key), get(MAIN, case, 'DMPC', key))
    if kind == 'rel':
        m, lo, hi, w, n = boot_rel(a, b); txt = f'{m:+.1f}\\,\\% & [{lo:+.1f}, {hi:+.1f}]\\,\\%'
    else:
        m, lo, hi, w, n = boot_diff(a, b)
        u = 'K' if 'T_' in label else 'kWh'
        txt = f'{m:+.2f}\\,{u} & [{lo:+.2f}, {hi:+.2f}]\\,{u}'
    OUT[f'stat|{case}|{key}'] = [m, lo, hi, w, n]
    dd = 0 if key == 'total_cost' else 2
    wn = f'{w}/{n}'
    if kind == 'rel' and b.mean() < 0.005 and a.mean() < 0.005:
        txt, wn = '-- & --', '--'
    lines.append(f'{case} & {label} & {b.mean():.{dd}f} & {a.mean():.{dd}f} & {txt} & {wn} \\\\')
open('paper/tab_stats.tex', 'w').write('\n'.join(lines) + '\n')

# ------------------------------------------------------------------ robustness across conditions (HA-SMPC vs DMPC)
cond = [('Nominal, Case A', MAIN, 'A', None, None),
        ('Nominal, Case B', MAIN, 'B', None, None),
        ('Case C: one 6-h evening outage', rev, 'C', 'pattern', {}),
        ('Case D: two consecutive evening outages', rev, 'D', 'pattern', {}),
        (r'Plant mismatch $\pm$20\,\%, Case B', rev, 'B', 'mismatch', {'mismatch': 0.2}),
        (r'COP slope $\times$0.5, Case B', rev, 'B', 'cop', None),
        (r'COP slope $\times$1.5, Case B', rev, 'B', 'cop', None),
        ('Weak UHI, Case A', rev, 'A', 'uhimag', None),
        ('Strong UHI, Case A', rev, 'A', 'uhimag', None),
        ('Comfort limits +1 K, Case A', rev, 'A', 'comfort', None),
        ('12-state plant, Case A', rev2, 'A', 'refplant', {'plant': 'ref'}),
        ('12-state plant, Case B', rev2, 'B', 'refplant', {'plant': 'ref'}),
        ('Dispatch: cooling cut before EV, Case B', rev2, 'B', 'dispatch', {'disp_ev_before_ac': False}),
        (r'Terminal values $\times$0.5, Case B', rev2, 'B', 'terminal', {'v_b': 3.0, 'v_ev': 3.5}),
        (r'Terminal values $\times$1.5, Case B', rev2, 'B', 'terminal', {'v_b': 9.0, 'v_ev': 10.5}),
        (r'Comfort weight $w_c=30$, Case B', rev2, 'B', 'wcomf', {'w_comf': 30.0}),
        (r'Comfort weight $w_c=120$, Case B', rev2, 'B', 'wcomf', {'w_comf': 120.0}),
        ('No condenser increment, Case B', rev2, 'B', 'condenser', {'dTc0': 0.0, 'dTcG': 0.0}),
        (r'Condenser increment $\times$2, Case B', rev2, 'B', 'condenser', {'dTc0': 2.0, 'dTcG': 4.0}),
        ('0.5 K back-off in both, Case B', rev2, 'B', 'nominal_bo', {'backoff': 0.5}),
        ('12-state plant + 0.5 K back-off, Case A', rev2, 'A', 'refplant_bo', {'plant': 'ref', 'backoff': 0.5}),
        ('12-state plant + 0.5 K back-off, Case B', rev2, 'B', 'refplant_bo', {'plant': 'ref', 'backoff': 0.5})]
from hwsmpc import P
cop_over = {0: {'cop_slope': P['cop_slope'] * 0.5}, 1: {'cop_slope': P['cop_slope'] * 1.5}}
uhi_over = {0: {'U_night': 1.5, 'U_day': 0.4, 'tag': 'weak'}, 1: {'U_night': 3.5, 'U_day': 1.2, 'tag': 'strong'}}
rob = []
lines = []
for i, (lab, rows, case, grp, over) in enumerate(cond):
    if grp == 'cop':
        over = cop_over[0 if 'x0.5' in lab.replace('$\\times$', 'x') else 1]
    if grp == 'uhimag':
        over = uhi_over[0 if 'Weak' in lab else 1]
    if grp == 'comfort':
        over = {'T_up_day': 27.0, 'T_up_night': 28.0}
    g = lambda c, k: get(rows, case, c, k, grp, over)
    res = {}
    for key in ('total_cost', 'discomfort_Kh', 'unserved_kwh', 'outage_disc_Kh'):
        try:
            a, b = paired(g('HA-SMPC', key), g('DMPC', key))
        except Exception:
            continue
        if len(a) == 0 or np.isnan(a).all() or b.mean() == 0:
            continue
        res[key] = boot_rel(a, b) + (a.mean(), b.mean())
    rob.append((lab, res))
    c, d = res['total_cost'], res['discomfort_Kh']
    un, ov = res.get('unserved_kwh'), res.get('outage_disc_Kh')
    if case != 'A':
        ov_txt = f'{ov[-1]:.2f} / {ov[-2]:.2f}' if ov else '0.00 / 0.00'
        un_txt = f'{un[-1]:.2f} / {un[-2]:.2f}' if un else '0.00 / 0.00'
    else:
        ov_txt = un_txt = '--'
    if d[-1] < 0.05:
        d_txt, better = '--', '--'
    else:
        d_txt, better = f'{d[0]:+.0f} [{d[1]:+.0f}, {d[2]:+.0f}]', f'{d[3]}/{d[4]}'
    lines.append(f'{lab} & {c[-1]:.0f} / {c[-2]:.0f} & {c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}] & '
                 f'{d[-1]:.2f} / {d[-2]:.2f} & {d_txt} & {ov_txt} & {un_txt} & {better} \\\\')
    OUT[f'rob|{lab}'] = {k: list(map(float, v)) for k, v in res.items()}
open('paper/tab_robust.tex', 'w').write('\n'.join(lines) + '\n')

# structural mismatch / second archetype / second heatwave, all three controllers (one value per cell)
lines = []
for lab, grp, over in (('12-state plant', 'refplant', {'plant': 'ref'}),
):
    first = True
    for case in ('A', 'B'):
        for c in ('RBC', 'DMPC', 'HA-SMPC'):
            g = lambda k: get(rev2, case, c, k, grp, over)[1].mean()
            ext = f"{g('unserved_kwh'):.2f} & {g('outage_Tmax'):.1f}" if case == 'B' else '-- & --'
            lines.append(f"{lab if first else ''} & {case} & {c} & {g('total_cost'):.0f} & {g('discomfort_Kh'):.2f} & {ext} \\\\")
            OUT[f'struct|{lab}|{case}|{c}'] = [g('total_cost'), g('discomfort_Kh'), g('unserved_kwh'), g('outage_Tmax')]
            first = False
    lines.append('\\addlinespace')
open('paper/tab_struct.tex', 'w').write('\n'.join(lines[:-1]) + '\n')

# back-off table: DMPC and HA-SMPC with and without a 0.5 K controller-side margin (seeds 1-10), one value per cell
lines = []
for plant_lab, grp0, ov0, grp1, ov1 in (('Nominal 2R2C', None, None, 'nominal_bo', {'backoff': 0.5}),
                                        ('12-state', 'refplant', {'plant': 'ref'}, 'refplant_bo', {'plant': 'ref', 'backoff': 0.5})):
    first = True
    for case in ('A', 'B'):
        for c in ('DMPC', 'HA-SMPC'):
            cells = []
            for grp, ov in ((grp0, ov0), (grp1, ov1)):
                src = MAIN if grp is None else rev2
                sd, cst = get(src, case, c, 'total_cost', grp, ov); _, dsc = get(src, case, c, 'discomfort_Kh', grp, ov)
                _, uns = get(src, case, c, 'unserved_kwh', grp, ov)
                k = sd <= 10
                cells += [f'{cst[k].mean():.0f}', f'{dsc[k].mean():.2f}', f'{uns[k].mean():.2f}' if case == 'B' else '--']
                OUT[f'backoff|{plant_lab}|{case}|{c}|{grp1 if grp == grp1 else "none"}'] = [cst[k].mean(), dsc[k].mean(), uns[k].mean()]
            lines.append(f"{plant_lab if first else ''} & {case} & {c} & " + ' & '.join(cells) + ' \\\\')
            first = False
    lines.append('\\addlinespace')
open('paper/tab_backoff.tex', 'w').write('\n'.join(lines[:-1]) + '\n')

# extra: SMPC-rural vs HA-SMPC and DMPC-rural vs DMPC under UHI magnitudes
lines = []
for tag, over in (('weak', uhi_over[0]), ('nominal', None), ('strong', uhi_over[1])):
    if over is None:
        h = get(MAIN, 'A', 'HA-SMPC', 'discomfort_Kh'); r_ = get(MAIN, 'A', 'SMPC-rural', 'discomfort_Kh')
    else:
        h = get(rev, 'A', 'HA-SMPC', 'discomfort_Kh', 'uhimag', over); r_ = get(rev, 'A', 'SMPC-rural', 'discomfort_Kh', 'uhimag', over)
    a, b = paired(r_, h)
    OUT[f'uhimag|{tag}'] = [a.mean(), b.mean(), a.mean() / b.mean()]
    lines.append(f'{tag} & {b.mean():.2f} & {a.mean():.2f} & {a.mean() / b.mean():.1f} \\\\')
open('paper/tab_uhimag.tex', 'w').write('\n'.join(lines) + '\n')
# DMPC with vs without urban correction (20 seeds)
for case in ('A', 'B'):
    for key in ('total_cost', 'discomfort_Kh'):
        a, b = paired(get(MAIN, case, 'DMPC-rural', key), get(MAIN, case, 'DMPC', key))
        OUT[f'dmpcrural|{case}|{key}'] = [a.mean(), b.mean()]

# ------------------------------------------------------------------ risk sensitivity
risk = [('Nominal ($p_{\\rm out}=0.3$, $\\alpha=0.8$, $\\lambda=1$)', 'HA-SMPC', 'main', None),
        ('$\\lambda=0$ (no CVaR)', 'SMPC-noCVaR', 'main', None),
        ('$\\lambda=3$', 'HA-SMPC', 'risk', {'cvar_lam': 3.0}),
        ('$\\alpha=0.9$', 'HA-SMPC', 'risk', {'cvar_alpha': 0.9}),
        ('$p_{\\rm out}=0.1$', 'HA-SMPC', 'risk', {'p_out': 0.1}),
        ('$p_{\\rm out}=0.5$', 'HA-SMPC', 'risk', {'p_out': 0.5}),
        ('Outage duration 0.5--2 h', 'HA-SMPC', 'risk', {'out_dur_lo': 1, 'out_dur_hi': 4}),
        ('Outage duration 2--6 h', 'HA-SMPC', 'risk', {'out_dur_lo': 4, 'out_dur_hi': 12}),
        ('DMPC (reference)', 'DMPC', 'main', None)]
lines, pts = [], []
for lab, ctrl, grp, over in risk:
    rows = MAIN if grp == 'main' else rev
    vals = {}
    for key in ('total_cost', 'discomfort_Kh', 'outage_disc_Kh', 'unserved_kwh', 'outage_Tmax'):
        s, v = get(rows, 'B', ctrl, key, grp if grp != 'main' else None, over)
        v = v[s <= 10]
        vals[key] = (v.mean(), v.std(ddof=1))
    pts.append((lab, vals))
    lines.append(f'{lab} & ' + ' & '.join(f'{vals[k][0]:.{d}f} $\\pm$ {vals[k][1]:.{d}f}' for k, d in
                                       (('total_cost', 0), ('discomfort_Kh', 2), ('outage_disc_Kh', 2),
                                        ('unserved_kwh', 2), ('outage_Tmax', 2))) + ' \\\\')
    OUT[f'risk|{lab}'] = {k: list(map(float, v)) for k, v in vals.items()}
open('paper/tab_risk.tex', 'w').write('\n'.join(lines) + '\n')

fig, ax = plt.subplots(1, 2, figsize=(FIGW, _h(3.0)))
mk = ['o', 's', 'D', '^', 'v', 'P', '<', '>', 'X']
pal = [OI['vermillion'], OI['orange'], OI['purple'], OI['skyblue'], OI['green'], OI['black'], OI['grey'], '#8C564B', OI['blue']]
for (lab, v), m, col in zip(pts, mk, pal):
    for a, key in ((ax[0], 'discomfort_Kh'), (ax[1], 'outage_disc_Kh')):
        a.errorbar(v['total_cost'][0], v[key][0], xerr=v['total_cost'][1] / np.sqrt(10), yerr=v[key][1] / np.sqrt(10),
                   fmt=m, color=col, ms=5.5, capsize=2, lw=0.8, label=lab.replace('$\\rm out', '$out').replace('--', '\u2013'))
ax[0].set_xlabel('Weekly operating cost (INR)'); ax[0].set_ylabel('Temperature-limit violation (K h)')
ax[1].set_xlabel('Weekly operating cost (INR)'); ax[1].set_ylabel('Violation in outages (K h)')
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0))
for a, lab in zip(ax, 'ab'):
    panel(a, lab)
fig.tight_layout(rect=(0, 0.2, 1, 1)); fig.savefig('paper/figures/fig_risk.pdf'); plt.close(fig)

# ------------------------------------------------------------------ robustness figure
fig, ax = plt.subplots(1, 2, figsize=(FIGW, _h(5.6)), sharey=True)
def _figlab(t):
    t = t.replace('$\\pm$', '±').replace('\\,', '').replace('$\\times$', '×').replace('\\%', '%')
    t = re.sub(r' \(Case ([A-D])\)$', r', Case \1', t)
    return t
labs = [_figlab(r[0]) for r in rob]
y = np.arange(len(rob))[::-1]
for a, key, xl, col in ((ax[0], 'discomfort_Kh', 'Change in temperature-limit violation (%)', OI['vermillion']),
                        (ax[1], 'total_cost', 'Change in operating cost (%)', OI['blue'])):
    m = np.array([r[1][key][0] for r in rob]); lo = np.array([r[1][key][1] for r in rob]); hi = np.array([r[1][key][2] for r in rob])
    small = np.array([r[1][key][-1] < 0.05 for r in rob])  # DMPC mean ~0: relative change not meaningful
    m, lo, hi = [np.where(small, np.nan, x) for x in (m, lo, hi)]
    a.barh(y, m, color=col, alpha=0.75, edgecolor='k', lw=0.4)
    a.errorbar(m, y, xerr=[m - lo, hi - m], fmt='none', ecolor='k', lw=0.7, capsize=2)
    for yy in y[small]:
        a.text(-2, yy, 'both < 0.01 K h', ha='right', va='center', fontsize=8)
    a.axvline(0, color='k', lw=0.6); a.set_xlabel(xl)
ax[0].set_yticks(y); ax[0].set_yticklabels(labs)
for a, lab in zip(ax, 'ab'):
    panel(a, lab, x=0.03, y=0.995, ha='left')
fig.tight_layout(); fig.savefig('paper/figures/fig_robust.pdf'); plt.close(fig)

# ------------------------------------------------------------------ timing table
from hwsmpc import MPC
lines = []
for S, name in ((1, 'DMPC'), (4, 'HA-SMPC-S4'), (8, 'HA-SMPC'), (16, 'HA-SMPC-S16')):
    m = MPC(S=S, cvar=S > 1, risk_outage=S > 1)
    nv = sum(v.size for v in m.prob.variables()); nc = sum(c.size for c in m.prob.constraints)
    vals = {k: get(rev, 'B', name, k, 'timing')[1] for k in ('solve_ms', 'solve_max_ms', 'discomfort_Kh', 'total_cost')}
    lines.append(f'{S} & {nv} & {nc} & {vals["solve_ms"].mean():.0f} & {vals["solve_max_ms"].max():.0f} & 0/1344 & '
                 f'{vals["total_cost"].mean():.0f} & {vals["discomfort_Kh"].mean():.2f} \\\\')
    OUT[f'timing|{S}'] = [nv, nc, vals['solve_ms'].mean(), vals['solve_max_ms'].max(), vals['total_cost'].mean(), vals['discomfort_Kh'].mean()]
open('paper/tab_timing.tex', 'w').write('\n'.join(lines) + '\n')
json.dump(OUT, open('results/revision_summary.json', 'w'), indent=1, default=float)
print('ok')
