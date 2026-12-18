"""Fill the metrics of the rate figure that the cached passes do not carry.

Per (system, rate) point the cached pass (results/cbr_extra.csv) supplies LPIPS
and DISTS, and reconstruction FID comes from results/fid_cbr/fid_cbr.csv. This
script computes PSNR and CLIP from the same reconstruction PNGs -- no model
runs on the encoder side -- and merges everything into results/rd6_celeba.csv.

Usage:
    python scripts/eval_rd6_metrics.py --num 500
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import argparse, csv, os, re, sys
import numpy as np
import torch
from PIL import Image
from torchvision import datasets

ROOT = ROOT
if not os.environ.get('HF_HOME'):
    os.environ['HF_HOME'] = os.environ.setdefault('HF_HOME', os.path.join(DATA, 'hf_cache'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

CORPORA = {
    'celeba': dict(recon=os.path.join(ROOT, 'results', 'fid_cbr', 'recon'),
                   test=os.path.join(DATA, 'splits/celeba_hq_256/test'),
                   extra=os.path.join(ROOT, 'results', 'cbr_extra.csv'),
                   fid=os.path.join(ROOT, 'results', 'fid_cbr', 'fid_cbr.csv'),
                   out=os.path.join(ROOT, 'results', 'rd6_celeba.csv')),
    'afhq': dict(recon=os.path.join(ROOT, 'results', 'fid_cbr_afhq', 'recon'),
                 test=os.path.join(DATA, 'splits/afhq_256/test'),
                 extra=os.path.join(ROOT, 'results', 'cbr_extra_afhq.csv'),
                 fid=os.path.join(ROOT, 'results', 'fid_cbr_afhq', 'fid_afhq.csv'),
                 out=os.path.join(ROOT, 'results', 'rd6_afhq.csv')),
}
RECON = CORPORA['celeba']['recon']
TEST = CORPORA['celeba']['test']
EXTRA = CORPORA['celeba']['extra']
FID = CORPORA['celeba']['fid']
OUT = CORPORA['celeba']['out']
DIRNAME = re.compile(r'(.+)_k(\d+)$')


def load_png(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=500)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=None,
                    help='default: results/rd6_<corpus>.csv')
    ap.add_argument('--corpus', default='celeba', choices=sorted(CORPORA))
    ap.add_argument('--test-dir', default=None)
    ap.add_argument('--recon-dir', default=None)
    ap.add_argument('--extra', default=None)
    ap.add_argument('--fid', default=None)
    args = ap.parse_args()
    dev = args.device
    c = CORPORA[args.corpus]
    test_dir = args.test_dir or c['test']
    recon_dir = args.recon_dir or c['recon']
    extra_csv = args.extra or c['extra']
    fid_csv = args.fid or c['fid']
    out_csv = args.out or c['out']

    from compute_metrics import get_clip
    clipm = get_clip(dev)

    ds = datasets.ImageFolder(root=test_dir)
    src = [np.asarray(ds[i][0].convert('RGB'), dtype=np.float32) / 255.0
           for i in range(args.num)]

    # CLIP reference encodings of the sources, once
    def to_clip(a):
        x = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(dev) * 2 - 1
        return clipm.encode_for_verification(x)

    src_feat = torch.cat([to_clip(a) for a in src], 0)
    src_feat = src_feat / src_feat.norm(dim=-1, keepdim=True)

    rows = {}
    for d in sorted(os.listdir(recon_dir)):
        m = DIRNAME.match(d)
        if not m:
            continue
        system, K = m.group(1), int(m.group(2))
        files = sorted(os.listdir(os.path.join(recon_dir, d)))[:args.num]
        if len(files) < args.num:
            print('skip %s: %d files' % (d, len(files)))
            continue
        ps, cs = [], []
        with torch.no_grad():
            for f, a in zip(files, src):
                b = load_png(os.path.join(recon_dir, d, f))
                mse = float(((a - b) ** 2).mean())
                ps.append(10 * np.log10(1.0 / max(mse, 1e-12)))
                cs.append(float((to_clip(b)[0] * src_feat[len(ps) - 1]).sum()))
        rows[(system, K)] = dict(psnr=float(np.mean(ps)), clip=float(np.mean(cs)))
        print('%-14s K=%4d  PSNR %6.2f  CLIP %.4f  (n=%d)'
              % (system, K, np.mean(ps), np.mean(cs), len(ps)), flush=True)

    extra = {(r['system'], int(r['K'])): r
             for r in csv.DictReader(open(extra_csv, encoding='utf-8-sig'))}
    fid = {r['method']: float(r['fid'])
           for r in csv.DictReader(open(fid_csv, encoding='utf-8-sig'))}

    out = []
    for (system, K), v in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        key = (system, K)
        e = extra.get(key)
        if e is None:
            print('no cached LPIPS/DISTS for', key)
            continue
        out.append(dict(system=system, K=K, cbr=K / 393216.0, snr_db=10.0,
                        psnr=round(v['psnr'], 3),
                        ssim=float(e['ssim']), msssim=float(e['msssim']),
                        dreamsim=float(e['dreamsim']),
                        lpips=float(e['lpips']),
                        dists=float(e['dists']), clip=round(v['clip'], 4),
                        dinov2=float(e['dinov2']),
                        rfid=fid.get('%s_k%d' % (system, K), '')))

    with open(out_csv, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print('saved', out_csv, len(out), 'rows')


if __name__ == '__main__':
    main()
