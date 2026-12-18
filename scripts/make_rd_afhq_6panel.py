"""Six-panel rate figure for the AFHQ sweep, in the template of Fig. 4.

Layout and styling follow the CelebA-HQ metric panels already in the
manuscript: black axes and black text throughout, the series keeping the
manuscript's colours and markers, and each panel title carrying the metric
name and the direction arrow. The colour grouping that an earlier draft used
(blue/grey/red frames) was dropped: the reference figures use black frames.

Panels: LPIPS, DISTS, DreamSim | CLIP, DINOv2, rFID. PSNR, SSIM and MS-SSIM are
deliberately absent -- fidelity is already the axis on which the receiver loses,
and the panel that made that point in the earlier draft is the text and the
main table, not this figure.

Data: results/rd6_afhq.csv, one row per (system, rate), all six numbers from the
same 500-image AFHQ pass at 10 dB AWGN.

Usage:
    python scripts/make_rd_afhq_6panel.py
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral'],
    'mathtext.fontset': 'stix', 'font.size': 8,
    'axes.labelsize': 8.5, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7.4, 'axes.linewidth': 0.9,
    'lines.linewidth': 1.5, 'lines.markersize': 3.4,
    'grid.linewidth': 0.4, 'grid.linestyle': ':',
})

ROOT = ROOT
SRC = os.path.join(ROOT, 'results', 'rd6_afhq.csv')
OUTS = [os.path.join(ROOT, 'results', 'figures', 'rd'),
        'E:/Desktop/paper/figures']
NAME = 'rd_afhq6.png'

SERIES = [('ours',     'Ours (CRA)', '#D95319', '-o'),
          ('diffjscc', 'DiffJSCC',   '#4DBEEE', '-D'),
          ('swin',     'SwinJSCC',   '#7E2F8E', ':^'),
          ('deepjscc', 'DeepJSCC MSE', '#0072BD', '-s'),
          ('deepjscc_perc', 'DeepJSCC MSE+LPIPS', '#0072BD', '--s'),
          ('cddm',     'CDDM',       '#77AC30', '-.P')]

DENOM = 2 * 256 * 256 * 3

PANELS = [('lpips',    r'LPIPS $\downarrow$'),
          ('dists',    r'DISTS $\downarrow$'),
          ('dreamsim', r'DreamSim $\downarrow$'),
          ('clip',     r'CLIP $\uparrow$'),
          ('dinov2',   r'DINOv2 $\uparrow$'),
          ('rfid',     r'rFID $\downarrow$')]


def main():
    rows = list(csv.DictReader(open(SRC, encoding='utf-8-sig')))
    data, ks = {}, sorted({int(r['K']) for r in rows})
    for r in rows:
        data.setdefault(r['system'], {})[int(r['K'])] = r

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
    for a, (metric, title) in zip(axes.ravel(), PANELS):
        for key, label, colour, fmt in SERIES:
            if key not in data:
                continue
            # A system can be missing a rate (still training, or a failed run);
            # plot the points it does have rather than raising.
            kk = [k for k in ks
                  if k in data[key] and data[key][k].get(metric)]
            if not kk:
                continue
            a.plot([k / DENOM for k in kk],
                   [float(data[key][k][metric]) for k in kk], fmt,
                   color=colour, label=label, markerfacecolor=colour,
                   markeredgewidth=0.8)
        a.set_title(title, fontsize=8.5, color='black', fontweight='bold')
        a.set_xscale('log', base=2)
        a.set_xlabel(r'channel bandwidth ratio $\rho$', fontsize=8)
        a.xaxis.set_major_locator(FixedLocator([k / DENOM for k in ks]))
        a.xaxis.set_major_formatter(
            FixedFormatter([r'1/%d' % (DENOM // k) for k in ks]))
        a.minorticks_off()
        a.grid(True, alpha=0.35)
        for s in a.spines.values():
            s.set_edgecolor('black')
            s.set_linewidth(0.9)

    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=len(h), frameon=False,
               handlelength=2.2, columnspacing=1.8, bbox_to_anchor=(0.5, 0.004))
    fig.tight_layout(pad=0.4, rect=(0, 0.06, 1, 1))

    for out in OUTS:
        os.makedirs(out, exist_ok=True)
        p = os.path.join(out, NAME)
        fig.savefig(p, dpi=300)
        print('saved', p)
    plt.close(fig)


if __name__ == '__main__':
    main()
