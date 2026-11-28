"""Summary of the 20 ERA5 heatwave events used as realisations: paper/tab_era5.tex and paper/figures/fig_era5.pdf."""
import json
import numpy as np
import matplotlib.pyplot as plt
import hwsmpc
from hwsmpc import era5_events, era5_weather, era5_year, SPD, NSIM, NDAYS, HW_DAYS, DT, T_MAX, T_MIN, rural_temperature
from figstyle import FIGW, OI, apply, h, panel

apply()
ev = era5_events()
rows, summ = [], []
for seed in range(1, 21):
    yr = era5_year(seed)
    start, T, G = ev[yr]
    Tr, Gr = era5_weather(seed, (NDAYS + 1) * SPD)
    days = Tr[:NDAYS * SPD].reshape(NDAYS, SPD)
    hw = days[list(HW_DAYS)]
    d0 = np.datetime64(start) + np.timedelta64(2, 'D')
    r = dict(seed=seed, year=yr, hw_start=str(d0), hw_end=str(d0 + np.timedelta64(3, 'D')),
             hw_tmax_mean=float(hw.max(axis=1).mean()), peak=float(Tr[:NSIM].max()),
             hw_tmin_mean=float(hw.min(axis=1).mean()), ghi_kwh=float(DT * Gr[:NSIM].sum() / 1000 / NDAYS))
    summ.append(r)
json.dump(summ, open('results/era5_events.json', 'w'), indent=1)

fmt = lambda d: np.datetime_as_string(np.datetime64(d), unit='D')
lines = []
for r in summ:
    a, b = np.datetime64(r['hw_start']), np.datetime64(r['hw_end'])
    mon = lambda d: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][int(str(d)[5:7]) - 1]
    span = f"{int(str(a)[8:10])}--{int(str(b)[8:10])} {mon(a)}" if mon(a) == mon(b) else \
        f"{int(str(a)[8:10])} {mon(a)}--{int(str(b)[8:10])} {mon(b)}"
    lines.append(f"{r['seed']} & {r['year']} & {span} & {r['hw_tmax_mean']:.1f} & {r['peak']:.1f} & "
                 f"{r['hw_tmin_mean']:.1f} & {r['ghi_kwh']:.1f}\\\\")
open('paper/tab_era5.tex', 'w').write('\n'.join(lines) + '\n')

t = np.arange(NSIM) * DT / 24 + 1  # day axis 1..8 as in the other figures
fig, ax = plt.subplots(1, 2, figsize=(FIGW, h(2.6)), gridspec_kw=dict(width_ratios=(2.2, 1)))
allT = np.array([era5_weather(s, NSIM)[0] for s in range(1, 21)])
for d in HW_DAYS:
    ax[0].axvspan(d + 1, d + 2, color='0.92', lw=0)
for x in allT:
    ax[0].plot(t, x, color=OI['grey'], lw=0.5, alpha=0.6)
ax[0].plot(t, np.median(allT, 0), color=OI['vermillion'], lw=1.6, label='ERA5-Land, median of 20 events')
ax[0].plot(t, np.median(allT, 0) + 3.0, color=OI['black'], lw=1.1, ls='--', label='Median + 3 K (morphed stress case)')
ax[0].plot([], [], color=OI['grey'], lw=0.8, label='ERA5-Land, individual events')
ax[0].set_xlabel('Day'); ax[0].set_ylabel('Regional air temperature (°C)')
ax[0].set_xlim(1, NDAYS + 1); ax[0].set_xticks(np.arange(1, NDAYS + 2))
ax[0].legend(loc='lower center', ncol=1, fontsize=8.5)
ax[0].set_ylim(14, 46)
panel(ax[0], 'a', x=0.015, ha='left')
yrs = [r['year'] for r in summ]
ax[1].plot(range(20), [r['hw_tmax_mean'] for r in summ], 's', color=OI['orange'], ms=4, label='Mean daily maximum')
ax[1].plot(range(20), [r['peak'] for r in summ], 'v', color=OI['vermillion'], ms=4, label='Peak')
ax[1].plot(range(20), [r['hw_tmin_mean'] for r in summ], 'o', color=OI['blue'], ms=3.5, label='Mean daily minimum')
ax[1].set_xticks(range(0, 20, 3)); ax[1].set_xticklabels([str(y) for y in yrs[::3]], rotation=45)
ax[1].set_ylim(16, 46); ax[1].set_ylabel('Heatwave days, air temperature (°C)')
ax[1].legend(loc='lower center', fontsize=8.5)
panel(ax[1], 'b', x=0.03, ha='left')
fig.tight_layout()
fig.savefig('paper/figures/fig_era5.pdf')
print(json.dumps({k: [round(min(r[k] for r in summ), 1), round(float(np.median([r[k] for r in summ])), 1),
                      round(max(r[k] for r in summ), 1)] for k in ('hw_tmax_mean', 'peak', 'hw_tmin_mean', 'ghi_kwh')}))
