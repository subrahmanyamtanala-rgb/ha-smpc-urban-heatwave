"""Tables for the follow-up stress tests (results/metrics_stress2.jsonl, with metrics_stress.jsonl for reference rows).

Writes paper/tab_stress_night.tex (night outages outside the DR window, main paper),
paper/tab_stress_design.tex (reserve size and penalty, back-off + reserve, battery size; Supplementary)
and results/stress2_summary.json (means and paired comparisons quoted in the text).
"""
import json
import numpy as np

RNG = np.random.default_rng(2026)
rows = [json.loads(l) for l in open('results/metrics_stress.jsonl')]
rows += [json.loads(l) for l in open('results/metrics_stress2.jsonl')]
CL = {'era5': 'Observed (ERA5)', 'era5+1.5': 'ERA5 + 1.5\\,K', 'era5+3': 'ERA5 + 3\\,K', 'uninsul': 'Uninsulated'}
LAB = {'DMPC': 'DMPC', 'DMPC+bo': 'DMPC + back-off', 'DMPC+res': 'DMPC + reserve (7\\,kWh)',
       'DMPC+bo+res': 'DMPC + back-off + reserve', 'HA-SMPC': 'HA-SMPC', 'HA-SMPC p0.5': 'HA-SMPC, $p_{\\rm out}=0.5$',
       'DMPC+res3': 'DMPC + reserve 3\\,kWh', 'DMPC+res5': 'DMPC + reserve 5\\,kWh', 'DMPC+res9': 'DMPC + reserve 9\\,kWh',
       'DMPC+res w10': 'DMPC + reserve, $w_{\\rm res}=10$', 'DMPC+res w160': 'DMPC + reserve, $w_{\\rm res}=160$'}
KEYS = [('total_cost', 0), ('discomfort_Kh', 2), ('outage_disc_Kh', 2), ('unserved_kwh', 2)]
OUT = {}


def get(cond, case, var, key):
    return {int(r['seed']): float(r.get(key, np.nan)) for r in rows
            if r['cond'] == cond and r['case'] == case and r['var'] == var}


def mean(cond, case, var, key):
    d = get(cond, case, var, key)
    return float(np.mean(list(d.values()))) if d else np.nan, len(d)


def paired(cond, case, va, vb, key, n=10000):
    """Relative change of va with respect to vb (paired bootstrap), counts va < vb and va > vb."""
    da, db = get(cond, case, va, key), get(cond, case, vb, key)
    s = sorted(set(da) & set(db))
    a, b = np.array([da[i] for i in s]), np.array([db[i] for i in s])
    res = dict(a=float(a.mean()), b=float(b.mean()), n=len(s), better=int((a < b - 1e-6).sum()),
               worse=int((a > b + 1e-6).sum()))
    if b.mean() > 1e-3:
        idx = RNG.integers(0, len(a), (n, len(a)))
        with np.errstate(invalid='ignore', divide='ignore'):
            sm = 100 * (a[idx].mean(1) / b[idx].mean(1) - 1)
        sm = sm[np.isfinite(sm)]
        res.update(rel=float(100 * (a.mean() / b.mean() - 1)), lo=float(np.percentile(sm, 2.5)),
                   hi=float(np.percentile(sm, 97.5)))
    return res


def row(first, label, cond, case, var):
    vals, n = [], 0
    for k, d in KEYS:
        m, n = mean(cond, case, var, k)
        vals.append('--' if not np.isfinite(m) else f'{m:.{d}f}')
        OUT[f'mean|{cond}|{case}|{var}|{k}'] = m
    return f'{first} & {label} & {n} & ' + ' & '.join(vals) + ' \\\\'


# ---------------------------------------------------------------- night outages (main paper)
L = []
for ci, cond in enumerate(('era5', 'era5+3', 'uninsul')):
    if ci:
        L.append('\\addlinespace')
    for j, v in enumerate(('DMPC', 'DMPC+res', 'DMPC+bo+res', 'HA-SMPC', 'HA-SMPC p0.5')):
        L.append(row(CL[cond] if j == 0 else '', LAB[v], cond, 'N', v))
open('paper/tab_stress_night.tex', 'w').write('\n'.join(L) + '\n')

# ---------------------------------------------------------------- design sweeps (Supplementary)
L = []
blocks = [('Reserve size and penalty, Case~B', [(c, 'B', v) for c in ('era5+3', 'uninsul')
                                                 for v in ('DMPC', 'DMPC+res3', 'DMPC+res5', 'DMPC+res', 'DMPC+res9',
                                                           'DMPC+res w10', 'DMPC+res w160', 'HA-SMPC')]),
          ('Back-off and reserve combined, Cases~A and B', [(c, k, v) for c in ('era5+1.5', 'era5+3', 'uninsul')
                                                            for k in ('A', 'B') for v in ('DMPC+bo', 'DMPC+bo+res', 'HA-SMPC')])]
for bi, (title, items) in enumerate(blocks):
    if bi:
        L.append('\\addlinespace')
    L.append(f'\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\')
    prev = None
    for cond, case, v in items:
        if prev is not None and (cond, case) != prev:
            L.append('\\addlinespace[2pt]')
        first = f'{CL[cond]}, {case}' if (cond, case) != prev else ''
        L.append(row(first, LAB[v], cond, case, v))
        prev = (cond, case)
L.append('\\addlinespace')
L.append('\\multicolumn{7}{@{}l}{\\textit{Battery capacity, uninsulated archetype, Case~B}} \\\\')
for E in (5, 10, 15):
    for j, p in enumerate(('DMPC', 'DMPC+res', 'HA-SMPC')):
        v = p if E == 10 else f'{p} Eb{E}'
        lab = {'DMPC': 'DMPC', 'DMPC+res': f'DMPC + reserve ({0.7 * E:g}\\,kWh)', 'HA-SMPC': 'HA-SMPC'}[p]
        L.append(row(f'{E}\\,kWh battery' if j == 0 else '', lab, 'uninsul', 'B', v))
    if E != 15:
        L.append('\\addlinespace[2pt]')
open('paper/tab_stress_design.tex', 'w').write('\n'.join(L) + '\n')

# ---------------------------------------------------------------- paired comparisons quoted in the text
CMP = []
for c in ('era5', 'era5+3', 'uninsul'):
    for va, vb in (('HA-SMPC', 'DMPC'), ('HA-SMPC', 'DMPC+res'), ('HA-SMPC p0.5', 'DMPC+res'), ('DMPC+res', 'DMPC'),
                   ('HA-SMPC', 'DMPC+bo+res'), ('HA-SMPC p0.5', 'HA-SMPC')):
        CMP.append((c, 'N', va, vb))
for c in ('era5+3', 'uninsul'):
    for v in ('DMPC+res3', 'DMPC+res5', 'DMPC+res9', 'DMPC+res w10', 'DMPC+res w160'):
        CMP.append((c, 'B', 'HA-SMPC', v))
        CMP.append((c, 'B', 'HA-SMPC p0.5', v))
for c in ('era5+1.5', 'era5+3', 'uninsul'):
    for k in ('A', 'B'):
        CMP.append((c, k, 'HA-SMPC', 'DMPC+bo+res'))
        CMP.append((c, k, 'DMPC+bo+res', 'DMPC+bo'))
for E in (5, 15):
    CMP += [('uninsul', 'B', f'HA-SMPC Eb{E}', f'DMPC Eb{E}'), ('uninsul', 'B', f'HA-SMPC Eb{E}', f'DMPC+res Eb{E}')]
for c, k, va, vb in CMP:
    for key, _ in KEYS:
        OUT[f'cmp|{c}|{k}|{va}|{vb}|{key}'] = paired(c, k, va, vb, key)
json.dump(OUT, open('results/stress2_summary.json', 'w'), indent=1)


def fmt(d):
    s = f"{d['b']:.2f}->{d['a']:.2f}"
    if 'rel' in d:
        s += f" {d['rel']:+.0f}% [{d['lo']:+.0f},{d['hi']:+.0f}]"
    return s + f" b/w {d['better']}/{d['worse']} n={d['n']}"


for k, v in OUT.items():
    if k.startswith('cmp') and not k.endswith('discomfort_Kh'):
        print(k, fmt(v))
