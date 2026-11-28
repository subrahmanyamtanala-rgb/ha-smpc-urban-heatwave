"""Publication-standard audit of figures and tables (Elsevier artwork / table guidance).

Figures: physical size, font embedding/type, smallest text size at the printed width (160 mm manuscript
text width and 190 mm Elsevier double-column width), overlapping text boxes, vector check.
Tables: natural width, \\resizebox scale factor and the resulting effective font size, hyphen used as minus,
decimal consistency per column.  Cross-references: order of first citation, every float cited.
Usage: python audit_artwork.py [paper_dir]   -> prints a report and writes results/artwork_audit.json
"""
import json, os, re, subprocess, sys, tempfile
import pymupdf

PAPER = sys.argv[1] if len(sys.argv) > 1 else 'paper'
MM = 72 / 25.4
REPORT = {'figures': {}, 'tables': {}, 'xref': {}}


# ------------------------------------------------------------------------------------------- figures
def fig_audit(path):
    doc = pymupdf.open(path)
    pg = doc[0]
    w_mm, h_mm = pg.rect.width / MM, pg.rect.height / MM
    fonts = pg.get_fonts(full=True)
    ftypes = sorted({f[2] for f in fonts})
    spans = []
    for b in pg.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            for s in l['spans']:
                if s['text'].strip():
                    spans.append((s['size'], s['text'].strip(), pymupdf.Rect(s['bbox'])))
    med = sorted(s[0] for s in spans)[len(spans) // 2] if spans else 0
    # sub-/superscripts: short spans set clearly smaller than the surrounding text
    script = [s for s in spans if len(s[1]) <= 4 and s[0] < 0.8 * med]
    spans = [s for s in spans if s not in script]
    sizes = sorted(s[0] for s in spans)
    overl = []
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            r = spans[i][2] & spans[j][2]
            if not r.is_empty and r.get_area() > 0.25 * min(spans[i][2].get_area(), spans[j][2].get_area()):
                overl.append((spans[i][1][:25], spans[j][1][:25]))
    images = pg.get_images()
    out = dict(w_mm=round(w_mm, 1), h_mm=round(h_mm, 1), font_types=ftypes, n_text=len(spans),
               min_pt=round(sizes[0], 2) if sizes else None, median_pt=round(sizes[len(sizes) // 2], 2) if sizes else None,
               raster_images=len(images), overlaps=overl[:8], n_overlaps=len(overl),
               script_min_pt=round(min((x[0] for x in script), default=0), 2), n_script=len(script))
    for target in (160, 190):
        out[f'min_pt_at_{target}mm'] = round(sizes[0] * target / w_mm, 2) if sizes else None
    out['smallest'] = sorted({s[1][:30] for s in spans if s[0] <= sizes[0] + 0.05})[:6] if sizes else []
    return out


# ------------------------------------------------------------------------------------------- tables
def table_blocks(tex):
    for m in re.finditer(r'\\begin\{table\}(.*?)\\end\{table\}', tex, re.S):
        body = m.group(1)
        lab = re.search(r'\\label\{(.*?)\}', body).group(1)
        cap = re.search(r'\\caption\{(.*?)\}\s*\\label', body, re.S)
        tab = re.search(r'(\\begin\{tabular\}.*?\\end\{tabular\})', body, re.S).group(1)
        size_cmd = 'small' if '\\small' in body.split('\\begin{tabular}')[0] else ('footnotesize' if '\\footnotesize' in body.split('\\begin{tabular}')[0] else 'normalsize')
        yield lab, (cap.group(1) if cap else ''), tab, '\\resizebox' in body, size_cmd


def natural_widths(tables, base_pt=12):
    pre = r"""\documentclass[%dpt]{article}
\usepackage{amsmath,amssymb,booktabs,multirow,array,makecell}\renewcommand{\cellalign}{c}\newcolumntype{R}[1]{>{\raggedright\arraybackslash}p{#1}}
\begin{document}
""" % base_pt
    body = ''
    for i, (lab, _, tab, _, size) in enumerate(tables):
        body += '\\setbox0\\hbox{\\%s %s}\\typeout{TW %s=\\the\\wd0}\n' % (size, tab, lab)
    d = tempfile.mkdtemp()
    open(os.path.join(d, 't.tex'), 'w').write(pre + body + '\\end{document}\n')
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', 't.tex'], cwd=d, capture_output=True, text=True)
    return {m.group(1): float(m.group(2)) for m in re.finditer(r'TW (\S+)=([\d.]+)pt', r.stdout)}


def cells(tab):
    rows = []
    core = tab.split('\\midrule', 1)[-1].split('\\bottomrule')[0]
    core = re.sub(r'\\\\\s*\{\\footnotesize', ' {\\footnotesize', core)  # line break inside \makecell
    for line in core.split('\\\\'):
        line = line.strip()
        if not line or line.startswith('\\addlinespace') or line.startswith('\\cmidrule'):
            continue
        rows.append([c.strip() for c in line.split('&')])
    return rows


def table_checks(tab):
    issues = []
    rows = cells(tab)
    hy = [c for r in rows for c in r if re.search(r'(^|[\s\[(/])-\d', c) and '$-$' not in c]
    if hy:
        issues.append(f'hyphen used as minus sign in {len(hy)} cells, e.g. "{hy[0][:30]}"')
    if rows:
        ncol = max(len(r) for r in rows)
        bad = [i for i, r in enumerate(rows) if len(r) != ncol]
        if bad:
            issues.append(f'{len(bad)} rows with a different number of cells')
        for c in range(1, ncol):
            decs = set()
            for r in rows:
                if c < len(r):
                    m = re.match(r'^\$?[-+]?\d+(?:\.(\d+))?', r[c].replace('$-$', '-'))
                    if m:
                        decs.add(len(m.group(1) or ''))
            if len(decs) > 1:
                issues.append(f'column {c + 1}: mixed decimal places {sorted(decs)}')
    composite = sum(1 for r in rows for c in r if c.count(' / ') >= 2)
    if composite:
        issues.append(f'{composite} cells pack three or more values separated by "/"')
    return issues


# ------------------------------------------------------------------------------------------- cross-references
def xref_audit(tex):
    body = tex.split('\\end{frontmatter}')[-1]
    floats = re.findall(r'\\label\{((?:fig|tab):[^}]+)\}', body)
    first = {}
    for m in re.finditer(r'\\ref\{((?:fig|tab):[^}]+)\}', body):
        first.setdefault(m.group(1), m.start())
    out = {'uncited': [f for f in floats if f not in first]}
    for kind in ('fig', 'tab'):
        defined = [f for f in floats if f.startswith(kind)]
        cited = sorted([f for f in defined if f in first], key=lambda f: first[f])
        out[f'{kind}_order_ok'] = cited == [f for f in defined if f in first]
        if not out[f'{kind}_order_ok']:
            out[f'{kind}_defined_order'] = defined
            out[f'{kind}_cited_order'] = cited
    return out


if __name__ == '__main__':
    tex = open(os.path.join(PAPER, 'main.tex')).read()
    texs = tex + open(os.path.join(PAPER, 'supp.tex')).read()
    for f in sorted(os.listdir(os.path.join(PAPER, 'figures'))):
        if f.endswith('.pdf'):
            used = f in texs
            REPORT['figures'][f] = dict(fig_audit(os.path.join(PAPER, 'figures', f)), used_in_manuscript=used)
    tables = list(table_blocks(texs))
    nat = natural_widths(tables)
    TW = 455.24
    for lab, cap, tab, rb, size in tables:
        w = nat.get(lab)
        base = {'footnotesize': 10, 'small': 10.95}.get(size, 12)
        scale = min(1.0, TW / w) if (rb and w) else 1.0
        REPORT['tables'][lab] = dict(natural_pt=w, resized=rb, scale=round(scale, 3),
                                     effective_font_pt=round(base * scale, 2),
                                     overfull=(not rb and w and w > TW + 1),
                                     caption_states_n=bool(re.search(r'realisation|\$n\b|\$n=|one simulation|n\)', cap)),
                                     issues=table_checks(tab))
    REPORT['xref'] = xref_audit(tex)
    json.dump(REPORT, open('results/artwork_audit.json', 'w'), indent=1, default=str)
    print('FIGURES')
    for f, r in REPORT['figures'].items():
        flag = []
        if r['min_pt_at_160mm'] and r['min_pt_at_160mm'] < 7: flag.append(f"min text {r['min_pt_at_160mm']} pt at 160 mm")
        if 'Type3' in r['font_types'] or 'Type 3' in r['font_types']: flag.append('Type 3 fonts')
        if r['n_overlaps']: flag.append(f"{r['n_overlaps']} text overlaps")
        if r['raster_images']: flag.append('raster content')
        if not r['used_in_manuscript']: flag.append('not used')
        print(f"  {f:22s} {r['w_mm']:6.1f}x{r['h_mm']:5.1f} mm  fonts={r['font_types']} min={r['min_pt']}pt "
              f"(160mm:{r['min_pt_at_160mm']}, 190mm:{r['min_pt_at_190mm']})  {'; '.join(flag) or 'OK'}")
        if r['n_overlaps']:
            print('      overlaps:', r['overlaps'][:4])
    print('TABLES')
    for t, r in REPORT['tables'].items():
        flag = list(r['issues'])
        if r['effective_font_pt'] < 7: flag.insert(0, f"effective font {r['effective_font_pt']} pt (scale {r['scale']})")
        if r['overfull']: flag.insert(0, 'overfull')
        if not r['caption_states_n']: flag.append('caption does not state n / data basis')
        print(f"  {t:18s} natural={r['natural_pt']}pt scale={r['scale']} font={r['effective_font_pt']}pt  {'; '.join(flag) or 'OK'}")
    print('XREF', REPORT['xref'])
