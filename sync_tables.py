"""Insert the generated table bodies (paper/tab_*.tex) into paper/main.tex with typographic clean-up.

* hyphen-minus before a number becomes a true minus ($-$)
* in the robustness table, "value [lo, hi]" cells are split over two lines (value / CI in brackets)
* the unity row of the COP-validation table is written with the same three decimals as the other rows
Run after the analysis scripts; idempotent.
"""
import re

MAP = {'tab:caseA': 'tab_caseA', 'tab:caseB': 'tab_caseB', 'tab:stats': 'tab_stats', 'tab:uhimag': 'tab_uhimag',
       'tab:risk': 'tab_risk', 'tab:timing': 'tab_timing', 'tab:struct': 'tab_struct',
       'tab:backoff': 'tab_backoff', 'tab:eplus': 'tab_eplus', 'tab:eplus_cl': 'tab_eplus_cl',
       'tab:eplus_stats': 'tab_eplus_stats', 'tab:bldval': 'tab_bldval', 'tab:audit': 'tab_audit', 'tab:era5': 'tab_era5', 'tab:stress': 'tab_stress', 'tab:stress_stats': 'tab_stress_stats', 'tab:stress_night': 'tab_stress_night', 'tab:stress_design': 'tab_stress_design'}
MINUS = re.compile(r'(?<![-\w\\{$])-(?=\d)')


REF = {'Eq. (2)': r'Eq.~\eqref{eq:uhi}', 'Eq. (3)': r'Eq.~\eqref{eq:w}', 'Eq. (8)': r'Eq.~\eqref{eq:rcd}',
       'Eq. (9)': r'Eq.~\eqref{eq:cop}', 'Eq. (10)': r'Eq.~\eqref{eq:pv}', 'Eq. (11)': r'Eq.~\eqref{eq:bat}',
       'Eq. (12)': r'Eq.~\eqref{eq:ev}', 'Eq. (13)': r'Eq.~\eqref{eq:balance}', 'Eq. (16)': r'Eq.~\eqref{eq:obj}',
       'Sec. 2.4': r'Sec.~\ref{sec:storage}', 'Sec. 2.2': r'Sec.~\ref{sec:weather}', 'Sec. 3.2': r'Sec.~\ref{sec:opt}', 'Sec. 3.3': r'Sec.~\ref{sec:dispatch}',
       'repro': 'Repro.'}
DESC = {
    'w(02:00) = 1': r'$w(\text{02:00})=1$',
    'w = 0 for 12:00-16:00': r'$w=0$ from 12:00 to 16:00',
    '0 <= w <= 1 over the day (max violation)': r'$0\le w\le 1$ over the day (largest violation)',
    'Night increment for a 44.5 C daily maximum = 1.39 x 2.5 K': r'Night increment for a 44.5\,$^\circ$C daily maximum $=1.39\times2.5$\,K',
    'ERA5 events: 20 heatwave events decoded, checksums verified': r'ERA5: twenty events decoded, checksums verified',
    'ERA5 interpolation: T at full hours equals hourly data': r'ERA5 interpolation: $T_r$ at full hours equals hourly data',
    'ERA5 interpolation: daily irradiation preserved (relative error)': r'ERA5 interpolation: daily irradiation preserved (relative error)',
    'Code weight equals (1+cos(pi min(delta/10,1)))/2 at all half-hours': r'Code weight equals $[1+\cos(\pi\min(\delta/10,1))]/2$ at every half-hour',
    'COP(35 C) = COP ref': r'$\mathrm{COP}(35\,^\circ\mathrm{C})=\mathrm{COP}_{\rm ref}$',
    'COP(48 C) = 3.6(1-0.022*13)': r'$\mathrm{COP}(48\,^\circ\mathrm{C})=3.6\,(1-0.022\times13)$',
    'Q max(48 C) = 10.5(1-0.011*13)': r'$\bar Q_c(48\,^\circ\mathrm{C})=10.5\,(1-0.011\times13)$',
    'ZOH step equals ODE integration of Eqs. (6)-(7)': r'Zero-order-hold step equals ODE integration of Eqs.~\eqref{eq:rc1}--\eqref{eq:rc2}',
    'Battery energy within [1.0, 9.5] kWh': r'Battery energy within $[1.0,\,9.5]$\,kWh',
    'CVaR (Rockafellar-Uryasev) equals mean of worst (1-alpha) fraction': r'CVaR (Rockafellar--Uryasev) equals mean of worst $(1-\alpha)$ fraction',
    'Islanded dispatch: balance and limits, 20000 random states x 2 orders': r'Islanded dispatch: balance and limits, 20\,000 random states $\times$ 2 orders',
    'Realisation 1, DMPC, Case A cost reproduces 1550.99 INR': r'Realisation 1, DMPC, Case~A cost reproduces 1550.99\,INR',
    '... and equals the stored result used for the tables': r'\ldots{} and equals the stored result used for the tables',
}


def sci(x):
    v = float(x)
    if v == 0:
        return '0'
    m, e = f'{v:.1e}'.split('e')
    return r'$%s\times10^{%d}$' % (m, int(e))


def audit_row(line):
    c = [x.strip() for x in line.rstrip('\\').strip().rstrip('\\').split('&')]
    ref, desc, res, ok = c[0], c[1], c[2], c[3]
    ref = REF.get(ref.replace('~', ' '), ref)
    return f"{ref} & {DESC.get(desc, desc)} & {sci(res)} & {ok} \\\\"


def clean(body, lab):
    if lab == 'tab:audit':
        return '\n'.join(audit_row(l) for l in body.split('\n') if l.strip())
    body = MINUS.sub('$-$', body)
    if lab in ('tab:robust', 'tab:stress_stats'):
        body = re.sub(r'(\$-\$|\+)?([\d.]+) \[([^\]]+)\]', lambda m: r'\makecell{%s%s\\ {\footnotesize[%s]}}' % (m.group(1) or '', m.group(2), m.group(3)), body)
    return body


def _replace(docs, lab, body):
    for p, s in docs.items():
        if r'\label{%s}' % lab in s:
            i = s.index(r'\label{%s}' % lab)
            j = s.index(r'\midrule', i) + len(r'\midrule')
            k = s.index(r'\bottomrule', j)
            docs[p] = s[:j] + '\n' + body + '\n' + s[k:]
            return
    raise KeyError(lab)


def sync(paths=('paper/main.tex', 'paper/supp.tex'), tabdir='paper/'):
    """Tables may live in the paper or in the Supplementary material."""
    docs = {p: open(p).read() for p in paths}
    for lab, f in MAP.items():
        _replace(docs, lab, clean(open(tabdir + f + '.tex').read().strip(), lab))
    # split the robustness rows between Table robust (outage pattern, model/design assumptions) and robust2
    rows = open(tabdir + 'tab_robust.tex').read().strip().split('\n')
    second = ('12-state', 'Dispatch', 'Terminal', 'Comfort weight', '0.5 K back-off')
    for lab, keep in (('tab:robust', lambda r: not r.startswith(second)), ('tab:robust2', lambda r: r.startswith(second))):
        _replace(docs, lab, clean('\n'.join(r for r in rows if keep(r)), 'tab:robust'))
    for p, s in docs.items():
        s = s.replace('35.0 & 1 & 1 & 1 & 1 & 1 & 1\\\\', '35.0 & 1.000 & 1.000 & 1.000 & 1.000 & 1.000 & 1.000\\\\')
        open(p, 'w').write(s)


if __name__ == '__main__':
    sync()
    print('tables synchronised')
