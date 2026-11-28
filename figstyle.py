"""Shared figure style for all manuscript figures (Elsevier artwork guidance).

* Drawn at the double-column print width (190 mm); smallest text 8.5 pt, i.e. >= 7.2 pt even when the figure
  is shown at the 160 mm manuscript text width.
* Times-like STIX text and mathematics, embedded as TrueType (pdf.fonttype 42, no Type 3).
* One colour-blind-safe palette (Okabe and Ito) with a fixed colour per controller in every figure; line
  styles or hatching carry the same information where series could be confused.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MM = 1 / 25.4
FIGW = 190 * MM                 # double-column width, inches
FS = 8.5                         # smallest text size used anywhere (pt)

# Okabe-Ito palette
OI = dict(black='#000000', orange='#E69F00', skyblue='#56B4E9', green='#009E73', yellow='#F0E442',
          blue='#0072B2', vermillion='#D55E00', purple='#CC79A7', grey='#7F7F7F')
COL = {'RBC': OI['grey'], 'DMPC': OI['blue'], 'DMPC-rural': OI['skyblue'], 'SMPC-rural': OI['orange'],
       'SMPC-noV2B': OI['purple'], 'SMPC-noCVaR': OI['green'], 'HA-SMPC': OI['vermillion'], 'PF-MPC': OI['black']}


def apply():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Liberation Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 9.0, 'axes.labelsize': 9.0, 'axes.titlesize': 9.0,
        'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'figure.titlesize': 9.0,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'axes.grid': True, 'grid.linewidth': 0.3, 'grid.alpha': 0.5,
        'legend.handlelength': 2.2, 'legend.borderaxespad': 0.3, 'legend.columnspacing': 1.2,
        'legend.frameon': True, 'legend.framealpha': 0.9, 'legend.edgecolor': 'none', 'legend.fancybox': False,
        'axes.prop_cycle': plt.cycler(color=[OI[k] for k in ('blue', 'vermillion', 'green', 'orange', 'purple',
                                                             'skyblue', 'black', 'yellow')]),
        'savefig.dpi': 600, 'figure.dpi': 100, 'savefig.pad_inches': 0.02,
    })


def h(height_at_7in):
    """Scale a figure height designed for a 7.0-in width to the 190-mm width, keeping the aspect ratio."""
    return height_at_7in * FIGW / 7.0


def panel(ax, lab, x=0.985, y=0.95, ha='right', va='top'):
    ax.text(x, y, f'({lab})', transform=ax.transAxes, ha=ha, va=va, fontweight='bold', fontsize=9.0)
