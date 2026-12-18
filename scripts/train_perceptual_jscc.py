"""A perception-trained JSCC at 128 symbols: the baseline EIC asked for.

Every other comparator in the paper is trained for MSE, so the paper's
perceptual margin could be a statement about the objective rather than about
the receiver. The fix is a front end trained to optimise perception, at the
same rate, on the same data.

No weights for such a model exist publicly at this rate (the adversarial-JSCC
line reports results without releasing checkpoints), so we fine-tune the
128-symbol DeepJSCC-CNN that the other comparison rows already use, adding a
differentiable LPIPS term. Fine-tuning rather than training from scratch keeps
the comparison conservative: any gain is attributable to the objective, not to
a longer schedule.

The repo's LPIPS wrapper is wrapped in @torch.no_grad(); this script imports
the lpips package directly so the gradient reaches the encoder.

Usage:
    python scripts/train_perceptual_jscc.py --steps 5000 --w-lpips 1.0
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'baselines/DiffJSCC-main'))
from model.deepjscc_cnn import DeepJSCC            # noqa: E402

INIT = os.path.join(ROOT, 'baselines/DiffJSCC-main/logs/jscc256_bw05_split/'
                          'version_0/checkpoints/step=30000.ckpt')
TRAIN = os.path.join(DATA, 'splits/celeba_hq_256/train')
OUT = os.path.join(ROOT, 'checkpoints_deepjscc_perc')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--w-lpips', type=float, default=1.0)
    ap.add_argument('--snr-lo', type=float, default=0.0)
    ap.add_argument('--snr-hi', type=float, default=14.0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--init', default=INIT, help='DeepJSCC checkpoint to start from')
    ap.add_argument('--C', type=int, default=2,
                    help='bottleneck channels; C = K/64, so 2/4/8/16 give '
                         '128/256/512/1024 real symbols')
    ap.add_argument('--train-dir', default=TRAIN)
    ap.add_argument('--out-dir', default=OUT)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    m = DeepJSCC(input_nc=3, ngf=64, max_ngf_E=384, max_ngf_D=384, n_downsample=5,
                 norm='batch', init_type='normal', init_gain=0.02, C_channel=args.C,
                 output_nc=3, n_blocks_E=4, n_blocks_D=4,
                 SNR_low=args.snr_lo, SNR_high=args.snr_hi,
                 loss_type='MSE', channel='AWGN')
    ck = torch.load(args.init, map_location='cpu', weights_only=False)
    m.load_state_dict(ck['state_dict'])
    m.to(args.device)
    print('initialised from the MSE-trained %d-symbol DeepJSCC'
          % (args.C * 64))

    import lpips as _lpips
    lp = _lpips.LPIPS(net='alex').to(args.device).eval()
    for p in lp.parameters():
        p.requires_grad = False

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor()])
    ds = datasets.ImageFolder(root=args.train_dir, transform=t)
    dl = DataLoader(torch.utils.data.Subset(ds, range(3000)), batch_size=args.batch,
                    shuffle=True, num_workers=2, drop_last=True)

    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.99))
    m.train()
    it = iter(dl); run = []
    for step in range(1, args.steps + 1):
        try:
            x, _ = next(it)
        except StopIteration:
            it = iter(dl); x, _ = next(it)
        x = x.to(args.device)
        y, _, _ = m(x)
        y = y.clamp(0, 1)
        mse = F.mse_loss(y, x)
        perc = lp(y * 2 - 1, x * 2 - 1).mean()
        loss = mse + args.w_lpips * perc
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        run.append(float(loss))
        if step % 200 == 0:
            print('  step %5d  mse=%.5f  lpips_loss=%.4f' %
                  (step, float(mse), float(perc)), flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({'state_dict': m.state_dict(), 'steps': args.steps,
                'w_lpips': args.w_lpips, 'snr': (args.snr_lo, args.snr_hi)},
               os.path.join(args.out_dir, 'deepjscc_perc.pt'))
    print('saved ->', os.path.join(args.out_dir, 'deepjscc_perc.pt'))


if __name__ == '__main__':
    main()
