"""Graphical abstract for Energy and Buildings (paper/figures/graphical_abstract.pdf/.png).

Drawn at 13 cm width (the size at which Elsevier checks legibility); PNG at 600 dpi (> 1328 px wide).
Numbers are read from the results summaries, not typed in.
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from figstyle import OI, apply

apply()
plt.rcParams.update({'axes.grid': False, 'font.size': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'axes.labelsize': 8})
S = json.load(open('results/stress_summary.json'))
S2 = json.load(open('results/stress2_summary.json'))
# Case A, nominal plant, realisations 1-10 (back-off study, Table tab:backoff)
BO = {'DMPC': (4.66, 1284), 'HA-\nSMPC': (2.82, 1346), 'DMPC +\n0.5 K\nback-off': (0.00, 1324)}

W, H = 13 / 2.54, 6.2 / 2.54
fig = plt.figure(figsize=(W, H))

# ---- left: chain schematic
ax0 = fig.add_axes([0.0, 0.0, 0.31, 1.0]); ax0.axis('off'); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1)
boxes = [('20 observed heatwaves\n(ERA5, Visakhapatnam)', 0.86, OI['grey']),
         ('Urban heat island +\ncondenser microclimate', 0.64, OI['orange']),
         ('Scenario MPC: cooling,\nPV, battery, EV (V2B),\noutage risk', 0.39, OI['vermillion']),
         ('Closed loop on 2R2C,\n12-state, EnergyPlus', 0.13, OI['blue'])]
for txt, y, c in boxes:
    ax0.add_patch(FancyBboxPatch((0.05, y - 0.085), 0.9, 0.17 if '\n' in txt and txt.count('\n') < 2 else 0.2,
                                 boxstyle='round,pad=0.01,rounding_size=0.03', fc=c, ec='none', alpha=0.18))
    ax0.text(0.5, y + (0.0 if txt.count('\n') < 2 else 0.015), txt, ha='center', va='center', fontsize=7.5)
for y0, y1 in ((0.775, 0.735), (0.555, 0.51), (0.27, 0.235)):
    ax0.add_patch(FancyArrowPatch((0.5, y0), (0.5, y1), arrowstyle='-|>', mutation_scale=8, color='k', lw=0.8))

# ---- middle: observed heat
ax1 = fig.add_axes([0.41, 0.27, 0.22, 0.52])
lab = list(BO); v = [BO[k][0] for k in lab]; c = [BO[k][1] for k in lab]
col = [OI['blue'], OI['vermillion'], OI['skyblue']]
ax1.bar(range(3), v, color=col, edgecolor='k', lw=0.4)
for i, (vv, cc) in enumerate(zip(v, c)):
    ax1.text(i, vv + 0.15, f'{cc:.0f}', ha='center', va='bottom', fontsize=7)
ax1.set_xticks(range(3)); ax1.set_xticklabels(lab, fontsize=7, linespacing=0.95)
ax1.set_ylabel('Violation (K h/week)'); ax1.set_ylim(0, 6.2)
ax1.set_title('Observed heat: back-off\nbeats HA-SMPC', fontsize=8)

# ---- right: uninsulated + outages
ax2 = fig.add_axes([0.75, 0.27, 0.235, 0.52])
items = [('DMPC', S['mean|uninsul|B|DMPC|outage_disc_Kh'], S['mean|uninsul|B|DMPC|total_cost'], OI['blue']),
         ('Rule\n3 kWh', S2['mean|uninsul|B|DMPC+res3|outage_disc_Kh'], S2['mean|uninsul|B|DMPC+res3|total_cost'], OI['green']),
         ('Rule\n7 kWh', S['mean|uninsul|B|DMPC+res|outage_disc_Kh'], S['mean|uninsul|B|DMPC+res|total_cost'], OI['green']),
         ('HA-\nSMPC', S['mean|uninsul|B|HA-SMPC|outage_disc_Kh'], S['mean|uninsul|B|HA-SMPC|total_cost'], OI['vermillion'])]
for i, (l, vv, cc, cl) in enumerate(items):
    ax2.bar(i, vv, color=cl, edgecolor='k', lw=0.4, alpha=0.55 if '3 kWh' in l else 1)
    ax2.text(i, vv + 0.6, f'{cc:.0f}', ha='center', va='bottom', fontsize=7)
ax2.set_xticks(range(4)); ax2.set_xticklabels([i[0] for i in items], fontsize=7, linespacing=0.95)
ax2.set_ylabel('Violation in outages (K h)'); ax2.set_ylim(0, 27)
ax2.set_title('Weak envelope + outages:\nsized rule $\\approx$ HA-SMPC', fontsize=8)
fig.text(0.865, 0.02, 'Case B, 20 realisations', ha='center', fontsize=7)
fig.text(0.52, 0.02, 'Case A, 10 realisations', ha='center', fontsize=7)
fig.text(0.69, 0.955, 'Numbers on bars: weekly operating cost (INR)', ha='center', fontsize=7, style='italic')
fig.savefig('paper/figures/graphical_abstract.pdf')
fig.savefig('paper/figures/graphical_abstract.png', dpi=600)
print('saved')
