"""Tables and figure for the harsher conditions (results/metrics_stress.jsonl).

Writes paper/tab_stress.tex (means, Case B), paper/tab_stress_stats.tex (paired comparisons),
paper/figures/fig_stress.pdf and results/stress_summary.json.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from figstyle import FIGW, OI, apply, h, panel

apply()
RNG = np.random.default_rng(2026)
rows = [json.loads(l) for l in open('results/metrics_stress.jsonl')]
CONDS = [('era5+1.5', 'ERA5 + 1.5\\,K'), ('era5+3', 'ERA5 + 3\\,K'), ('uninsul', 'Uninsulated')]
VARS = ['RBC', 'DMPC', 'DMPC+bo', 'DMPC+res', 'SMPC-noV2B', 'HA-SMPC', 'HA-SMPC+bo', 'SMPC-noCVaR', 'HA-SMPC p0.1', 'HA-SMPC p0.5']
LAB = {'RBC': 'RBC', 'DMPC': 'DMPC', 'DMPC+bo': 'DMPC + 0.5\\,K back-off', 'DMPC+res': 'DMPC + 7\\,kWh battery reserve',
       'SMPC-noV2B': 'SMPC-noV2B', 'HA-SMPC': 'HA-SMPC', 'HA-SMPC+bo': 'HA-SMPC + 0.5\\,K back-off',
       'SMPC-noCVaR': 'HA-SMPC, $\\lambda=0$', 'HA-SMPC p0.1': 'HA-SMPC, $p_{\\rm out}=0.1$',
       'HA-SMPC p0.5': 'HA-SMPC, $p_{\\rm out}=0.5$'}
OUT = {}


def get(cond, case, var, key):
    d = {int(r['seed']): r.get(key, np.nan) for r in rows if r['cond'] == cond and r['case'] == case and r['var'] == var}
    return {s: float(v) for s, v in d.items()}


def paired(da, db):
    s = sorted(set(da) & set(db))
    return np.array([da[i] for i in s]), np.array([db[i] for i in s])


def boot_rel(a, b, n=10000):
    idx = RNG.integers(0, len(a), (n, len(a)))
    with np.errstate(invalid='ignore', divide='ignore'):
        sm = 100 * (a[idx].mean(1) / b[idx].mean(1) - 1)
    sm = sm[np.isfinite(sm)]
    return 100 * (a.mean() / b.mean() - 1), np.percentile(sm, 2.5), np.percentile(sm, 97.5)


# ---------------------------------------------------------------- means table (Case B)
keys = [('total_cost', 0), ('discomfort_Kh', 2), ('outage_disc_Kh', 2), ('unserved_kwh', 2), ('outage_Tmax', 1)]
lines = []
for ci, (cond, clab) in enumerate(CONDS):
    if ci:
        lines.append('\\addlinespace')
    first = True
    for v in VARS:
        vals = []
        for k, d in keys:
            x = np.array(list(get(cond, 'B', v, k).values()))
            if len(x) == 0:
                break
            vals.append(f'{x.mean():.{d}f}')
            OUT[f'mean|{cond}|B|{v}|{k}'] = float(x.mean())
        if len(vals) < len(keys):
            continue
        n = len(get(cond, 'B', v, 'total_cost'))
        lines.append(f'{clab if first else ""} & {LAB[v]} & {n} & ' + ' & '.join(vals) + ' \\\\')
        first = False
    for v in ('DMPC', 'DMPC+bo', 'HA-SMPC'):
        for k, _ in keys[:2]:
            x = np.array(list(get(cond, 'A', v, k).values()))
            if len(x):
                OUT[f'mean|{cond}|A|{v}|{k}'] = float(x.mean())
open('paper/tab_stress.tex', 'w').write('\n'.join(lines) + '\n')

# ---------------------------------------------------------------- paired comparisons of HA-SMPC (Case B)
lines = []
for ci, (cond, clab) in enumerate(CONDS):
    if ci:
        lines.append('\\addlinespace')
    first = True
    for ref in ('DMPC', 'DMPC+bo', 'DMPC+res'):
        cells = []
        for k in ('total_cost', 'outage_disc_Kh', 'unserved_kwh'):
            a, b = paired(get(cond, 'B', 'HA-SMPC', k), get(cond, 'B', ref, k))
            if len(a) == 0:
                cells = None
                break
            if b.mean() < (0.1 if k != 'total_cost' else 1):
                cells.append(f'{b.mean():.2f} / {a.mean():.2f} & --')
            else:
                m, lo, hi = boot_rel(a, b)
                dd = 0 if k == 'total_cost' else 2
                cells.append(f'{b.mean():.{dd}f} / {a.mean():.{dd}f} & {m:+.0f} [{lo:+.0f}, {hi:+.0f}]')
                OUT[f'stat|{cond}|{ref}|{k}'] = [float(m), float(lo), float(hi), int((a < b).sum()), len(a),
                                                 float(b.mean()), float(a.mean())]
            if k == 'unserved_kwh':
                better = int((a < b - 1e-6).sum()); worse = int((a > b + 1e-6).sum())
                cells.append(f'{better}/{worse}')
        if cells is None:
            continue
        SL = {'DMPC': 'DMPC', 'DMPC+bo': 'DMPC + back-off', 'DMPC+res': 'DMPC + reserve'}
        lines.append(f'{clab if first else ""} & {SL[ref]} & ' + ' & '.join(cells) + ' \\\\')
        first = False
open('paper/tab_stress_stats.tex', 'w').write('\n'.join(lines) + '\n')
json.dump(OUT, open('results/stress_summary.json', 'w'), indent=1)

# ---------------------------------------------------------------- figure: unserved load and outage violation
FV = ['RBC', 'SMPC-noV2B', 'DMPC', 'DMPC+bo', 'DMPC+res', 'HA-SMPC']
FL = {'RBC': 'RBC', 'SMPC-noV2B': 'SMPC-noV2B', 'DMPC': 'DMPC', 'DMPC+bo': 'DMPC + back-off',
      'DMPC+res': 'DMPC + reserve', 'HA-SMPC': 'HA-SMPC'}
FC = {'RBC': OI['grey'], 'SMPC-noV2B': OI['purple'], 'DMPC': OI['blue'], 'DMPC+bo': OI['skyblue'],
      'DMPC+res': OI['green'], 'HA-SMPC': OI['vermillion']}
fig, ax = plt.subplots(2, 2, figsize=(FIGW, h(5.0)), gridspec_kw=dict(width_ratios=(2, 1)))
w = 0.13
GROUPS = (CONDS[:2], CONDS[2:])
for r, (key, yl) in enumerate((('outage_disc_Kh', 'Violation in\noutages (K h)'), ('unserved_kwh', 'Unserved plug\nload (kWh)'))):
    for c, conds in enumerate(GROUPS):
        a = ax[r, c]
        for j, v in enumerate(FV):
            for i, (cond, _) in enumerate(conds):
                x = np.array(list(get(cond, 'B', v, key).values()))
                if len(x) == 0:
                    continue
                lo, hi = np.percentile(x, [10, 90])
                a.bar(i + (j - (len(FV) - 1) / 2) * w, x.mean(), w, color=FC[v], edgecolor='k', lw=0.4,
                      yerr=[[max(0, x.mean() - lo)], [max(0, hi - x.mean())]], error_kw=dict(lw=0.6, capsize=1.5),
                      label=FL[v] if (i == 0 and r == 0 and c == 0) else None)
        a.set_xticks(range(len(conds)))
        a.set_xticklabels([cc[1].replace('\\,', ' ') for cc in conds])
        a.set_xlim(-0.5, len(conds) - 0.5)
        if c == 0:
            a.set_ylabel(yl)
h_, l_ = ax[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc='lower center', ncol=6, bbox_to_anchor=(0.5, 0.0), fontsize=8.5)
for a, lab in zip(ax.flat, 'abcd'):
    panel(a, lab, x=0.03, ha='left')
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig('paper/figures/fig_stress.pdf'); plt.close(fig)
print(json.dumps({k: v for k, v in OUT.items() if k.startswith('stat')}, indent=0)[:4000])
