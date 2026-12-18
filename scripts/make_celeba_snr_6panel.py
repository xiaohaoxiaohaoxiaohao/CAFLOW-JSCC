"""Fig. 4 as one 2x3 image: CelebA-HQ per-image metrics against SNR.

Replaces the six separate files (celeba_psnr.png ... celeba_miou.png), each of
which carried its own inset legend that overlapped a curve, with the layout of
the rate figure: one raster, black frames, no legend inside the panels, a single
shared legend underneath.

Data: results/celeba_full.csv for the six systems it carries and
results/celeba_extra.csv for DreamSim, which was measured in a second pass;
CDDM is read from its own pipeline's per-SNR rows. Seven systems, seven SNR
points, 200 held-out CelebA-HQ images, K=128.

Usage:
    python scripts/make_celeba_snr_6panel.py
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import collections
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral'],
    'mathtext.fontset': 'stix', 'font.size': 8,
    'axes.labelsize': 8.5, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7.0, 'axes.linewidth': 0.9,
    'lines.linewidth': 1.5, 'lines.markersize': 3.4,
    'grid.linewidth': 0.4, 'grid.linestyle': ':',
})

ROOT = ROOT
SRC = os.path.join(ROOT, 'results', 'celeba_full.csv')
EXTRA = os.path.join(ROOT, 'results', 'celeba_extra.csv')
OUTS = [os.path.join(ROOT, 'results', 'figures', 'celeba'),
        'E:/Desktop/paper/figures/celeba']
NAME = 'celeba_snr6.png'

OURS, DEEP, DIFF, SWIN, CDDM = '#D95319', '#0072BD', '#4DBEEE', '#7E2F8E', '#77AC30'
SERIES = [
    ('ours',          'Ours, CRA (128 sym)',      OURS, '-o'),
    ('diffjscc',      'DiffJSCC (128 sym)',       DIFF, '-D'),
    ('deepjscc_perc', 'DeepJSCC MSE+LPIPS (128)', DEEP, '--s'),
    ('deepjscc_mse',  'DeepJSCC MSE (128)',       DEEP, '-s'),
    ('swin_sa',       'SwinJSCC w/ SA&RA (128)',  SWIN, '-^'),
    ('swin_nosa',     'SwinJSCC w/o SA&RA (128)', SWIN, '--^'),
    ('cddm',          'CDDM (128 sym)',           CDDM, '-.P'),
]

PANELS = [('psnr',  r'PSNR (dB) $\uparrow$'),
          ('lpips', r'LPIPS $\downarrow$'),
          ('dists', r'DISTS $\downarrow$'),
          ('clip',  r'CLIP $\uparrow$'),
          ('dreamsim', r'DreamSim $\downarrow$'),
          ('miou',  r'mIoU $\uparrow$')]


def load():
    data = collections.defaultdict(lambda: collections.defaultdict(dict))
    with open(SRC, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            data[r['system']][float(r['snr_db'])] = {
                k: float(r[k]) for k in ('psnr', 'lpips', 'dists', 'clip', 'miou')
                if r.get(k) not in (None, '')}
    if os.path.exists(EXTRA):
        with open(EXTRA, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                d = data[r['system']].setdefault(float(r['snr_db']), {})
                if r.get('dreamsim') not in (None, ''):
                    d['dreamsim'] = float(r['dreamsim'])
    return data


def load_cddm(data):
    """CDDM was scored by its own pipeline: one six-metric row per SNR plus a
    DreamSim pass, all on the same 200 images. 10 dB is the run behind
    Table II; the other six SNR points are the sweep of _cddm_snr_sweep.sh."""
    run = os.path.join(ROOT, 'baselines', 'cddm', 'run_1_3072')
    pts = [(10.0, os.path.join(run, 'cddm_row.csv'),
            os.path.join(run, 'cddm_dreamsim_snr_10.csv'))]
    for tag, snr in (('m5', -5.0), ('m2p5', -2.5), ('0', 0.0), ('p2p5', 2.5),
                     ('p5', 5.0), ('p7p5', 7.5)):
        pts.append((snr,
                    os.path.join(run, 'cddm_row_snr_%s.csv' % tag),
                    os.path.join(run, 'cddm_dreamsim_snr_%s.csv' % tag)))
    for snr, row_csv, ds_csv in pts:
        if not os.path.exists(row_csv):
            continue
        with open(row_csv, encoding='utf-8-sig') as f:
            r = next(csv.DictReader(f))
        d = {k: float(r[k]) for k in ('psnr', 'lpips', 'dists', 'clip', 'miou')
             if r.get(k) not in (None, '')}
        if os.path.exists(ds_csv):
            with open(ds_csv, encoding='utf-8-sig') as f:
                d['dreamsim'] = float(next(csv.DictReader(f))['dreamsim'])
        data['cddm'][snr] = d


def main():
    data = load()
    load_cddm(data)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9))
    for a, (metric, title) in zip(axes.ravel(), PANELS):
        for key, label, colour, fmt in SERIES:
            if key not in data:
                continue
            pts = [(x, d[metric]) for x, d in sorted(data[key].items())
                   if metric in d]
            if not pts:
                print('  [skip %s in %s]' % (key, metric))
                continue
            a.plot([p[0] for p in pts], [p[1] for p in pts], fmt,
                   color=colour, label=label, markerfacecolor=colour,
                   markeredgewidth=0.9)
        a.set_title(title, fontsize=8.5, color='black', fontweight='bold')
        a.set_xlabel('SNR (dB)', fontsize=8)
        a.set_xticks(sorted({x for k in data for x in data[k]}))
        a.grid(True, alpha=0.35)
        for s in a.spines.values():
            s.set_edgecolor('black')
            s.set_linewidth(0.9)

    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False,
               handlelength=2.2, columnspacing=1.4, bbox_to_anchor=(0.5, 0.004))
    fig.tight_layout(pad=0.4, rect=(0, 0.10, 1, 1))

    for out in OUTS:
        os.makedirs(out, exist_ok=True)
        p = os.path.join(out, NAME)
        fig.savefig(p, dpi=300)
        print('saved', p)
    plt.close(fig)


if __name__ == '__main__':
    main()
